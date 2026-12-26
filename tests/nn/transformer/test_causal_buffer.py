"""Causal windows at arbitrary query offsets, including cached decoding."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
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


@pytest.mark.xfail(strict=True, reason="Z-165")
def test_kernel_reuses_mask(ops_backend):
    x = Tensor(np.random.randn(1, 2, 3, 4))
    masks.make_causal_mask(3)
    hits = masks._causal_mask.cache_info().hits
    CausalScaledDotProductAttention()(x, x, x)
    assert masks._causal_mask.cache_info().hits > hits
