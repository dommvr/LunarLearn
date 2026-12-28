"""Causal windows at arbitrary query offsets, including cached decoding."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.nn.transformer import MultiHeadAttention
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from lunarlearn.nn.transformer.utils import masks
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("mixed", [False, True])
def test_causal_windows(ops_backend, mixed):
    if mixed or ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    ops_backend.set_mixed_precision(mixed)
    xp = ops_backend.xp
    layer = CausalScaledDotProductAttention()
    tol = dict(atol=0.005, rtol=0.01) if mixed else {}
    for t, s, offset in [(4, 4, 0), (3, 6, 0), (5, 2, 0), (2, 5, 3), (2, 7, 2), (3, 4, 5)]:
        length = max(s, t + offset)
        shared = masks.make_causal_mask(length)
        inputs = [Tensor(np.random.randn(2, 2, n, 4), requires_grad=True) for n in (t, s, s)]
        refs = [to_torch(x, requires_grad=True) for x in inputs]
        keep = np.arange(s) != 1
        allowed = torch.from_numpy(np.tri(t, s, k=offset, dtype=bool) & keep)
        expected = F.scaled_dot_product_attention(*refs, attn_mask=allowed)
        with amp.autocast(enabled=mixed):
            out, weights = layer._forward_with_offset(*inputs, Tensor(keep), None, offset)
        assert_close_torch(out, expected, **tol)
        assert_close_torch(weights, F.scaled_dot_product_attention(
            refs[0], refs[1], torch.eye(s, dtype=expected.dtype).expand(2, 2, s, s), attn_mask=allowed), **tol)
        grad = torch.randn_like(expected) / 4
        expected.backward(grad)
        out.backward(xp.asarray(grad.numpy(), dtype=out.dtype))
        for x, ref in zip(inputs, refs, strict=True):
            assert_close_torch(x.grad, ref.grad, **tol)
        assert_close_torch(shared, np.tri(length)[None, None], atol=0, rtol=0)


def test_kernel_reuses_mask(ops_backend):
    x = Tensor(np.random.randn(1, 2, 3, 4))
    masks.make_causal_mask(3)
    hits = masks._causal_mask.cache_info().hits
    CausalScaledDotProductAttention()(x, x, x)
    assert masks._causal_mask.cache_info().hits > hits


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("sizes", [(1, 1, 1, 1, 1, 1), (4, 1, 1), (3, 3), (2, 1, 3), (1, 5)])
def test_cached_steps(ops_backend, sizes, padded):
    """Compare every decoding step after a prefix with torch, including gradients."""
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    xp = ops_backend.xp
    layer = MultiHeadAttention(8, 2, attention=CausalScaledDotProductAttention, pos_mode="none")
    x = Tensor(np.random.randn(2, 6, 8))
    # Padding on the left, inside the sequence and at the current token.
    keep = np.array([[0, 0, 1, 1, 0, 1], [1, 1, 1, 0, 1, 0]], dtype=bool) if padded else np.ones((2, 6), dtype=bool)
    layer(x)
    weights = (layer.Wq, layer.Wk, layer.Wv, layer.Wo)
    refs = [to_torch(p, requires_grad=True) for p in weights]
    past = to_torch(x)
    cache, start = None, 0
    for size in sizes:
        end = start + size
        layer.zero_grad()
        # Cut the graph of the earlier steps: their keys and values are constants.
        if cache is not None:
            cache = tuple(Tensor(a.data) for a in cache)
        chunk = Tensor(x.data[:, start:end], requires_grad=True)
        mask = Tensor(xp.asarray(keep[:, None, None, :end])) if padded else None
        out, probs, cache = layer(chunk, mask=mask, cache=cache, use_cache=True)

        for ref in refs:
            ref.grad = None
        new = to_torch(chunk, requires_grad=True)
        q = new @ refs[0]
        k, v = (torch.cat([past[:, :start] @ w.detach(), new @ w], dim=1) for w in refs[1:3])
        q, k, v = (z.unflatten(-1, (2, 4)).transpose(1, 2) for z in (q, k, v))
        allowed = torch.ones(size, end, dtype=torch.bool).tril(start) & torch.from_numpy(keep[:, None, None, :end])
        scores = (q @ k.mT / 2).masked_fill(~allowed, -torch.inf)
        # A padded query without any visible key attends to nothing.
        attention = scores.softmax(-1).nan_to_num(0) if not allowed.any(-1).all() else scores.softmax(-1)
        expected = (attention @ v).transpose(1, 2).flatten(2) @ refs[3]
        assert_close_torch(probs, attention)
        assert_close_torch(out, expected)
        if allowed.any(-1).all():
            grad = torch.randn_like(expected) / 4
            expected.backward(grad)
            out.backward(xp.asarray(grad.numpy()))
            assert_close_torch(chunk.grad, new.grad)
            for p, ref in zip(weights, refs, strict=True):
                assert_close_torch(p.grad, ref.grad)
        start = end
