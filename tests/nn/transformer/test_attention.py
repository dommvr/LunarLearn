"""Attention kernels against torch SDPA and the linear attention formula."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.transformer.attention import (
    CausalScaledDotProductAttention as Causal,
    FlashAttentionLike,
    LinearAttention,
    LocalAttention,
    ScaledDotProductAttention,
)
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

_KERNELS = [ScaledDotProductAttention, FlashAttentionLike, LocalAttention, Causal]


def _inputs(t, s):
    return [Tensor(np.random.randn(2, 3, length, 4), requires_grad=True) for length in (t, s, s)]


def _check(out, expected, inputs, refs):
    assert_close_torch(out, expected)
    grad = np.random.randn(*expected.shape)
    out.backward(grad)
    expected.backward(torch.from_numpy(grad))
    for x, ref in zip(inputs, refs, strict=True):
        assert_close_torch(x.grad, ref.grad)


def _mask(kind, t, s):
    if kind == "matrix":
        return np.arange(s) != (np.arange(t)[:, None] + 1) % s
    if kind == "padding":
        return np.arange(s) < np.array([s - 1, s])[:, None, None, None]
    if kind in ("heads", "empty"):
        mask = np.ones((2, 3, t, s), dtype=bool)
        mask[0, 1, 2, 1] = False
        if kind == "empty":
            mask[1, 2, 1] = False
        return mask


# K-205 hides K-405 for 4D masks and K-458 for the empty row.
@pytest.mark.parametrize(
    "kernel,kind",
    [
        *((kernel, kind) for kernel in _KERNELS[:2] for kind in (None, "matrix", "padding", "heads")),
        (LocalAttention, None),
        (LocalAttention, "heads"),
        pytest.param(LocalAttention, "matrix"),
        pytest.param(LocalAttention, "padding"),
        *(
            pytest.param(kernel, "empty")
            for kernel in _KERNELS[:3]
        ),
        *(
            pytest.param(Causal, kind)
            for kind in (None, "matrix", "padding", "heads", "empty")
        ),
    ],
)
def test_sdpa(lunar, kernel, kind):
    t, s = 5, 5 if kernel in (Causal, LocalAttention) else 6
    inputs = _inputs(t, s)
    q, k, v = refs = [to_torch(x, requires_grad=True) for x in inputs]
    mask = _mask(kind, t, s)
    allowed = torch.ones(t, s, dtype=torch.bool)
    if kernel is Causal:
        allowed = allowed.tril()
    if kernel is LocalAttention:
        allowed = (torch.arange(t)[:, None] - torch.arange(s)).abs() <= 2
    if mask is not None:
        allowed = allowed & torch.from_numpy(mask)
    layer = kernel(window_size=2) if kernel is LocalAttention else kernel()
    out, weights = layer(*inputs, mask=None if mask is None else Tensor(mask.astype(float)))
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    _check(out, expected, inputs, refs)
    if kernel is not LocalAttention:
        # Identity values expose the probabilities, including zero rows.
        eye = torch.eye(s, dtype=q.dtype).expand(2, 3, s, s)
        assert_close_torch(weights, F.scaled_dot_product_attention(q, k, eye, attn_mask=allowed))
        assert_close_torch(weights.data.sum(-1), allowed.any(-1).expand(2, 3, t).double())


def test_local_cross_attention(lunar):
    inputs = _inputs(5, 6)
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    allowed = (torch.arange(5)[:, None] - torch.arange(6)).abs() <= 2
    expected = F.scaled_dot_product_attention(*refs, attn_mask=allowed)
    out, _ = LocalAttention(window_size=2)(*inputs)
    _check(out, expected, inputs, refs)


def test_causal_prefix(lunar):
    layer = Causal()
    inputs = _inputs(5, 5)
    before, _ = layer(*inputs)
    assert before.shape == (2, 3, 5, 4)
    for x in inputs:
        x.data[:, :, 3] += 10
    after, _ = layer(*inputs)
    np.testing.assert_array_equal(before.data[:, :, :3], after.data[:, :, :3])


@pytest.mark.parametrize(
    "kernel",
    [
        *_KERNELS[:3],
        pytest.param(Causal),
        pytest.param(LinearAttention),
    ],
)
def test_dropout(lunar, kernel):
    layer = kernel(keep_prob=0.5)
    q = Tensor(np.zeros((2, 3, 5, 5)))
    v = Tensor(np.tile(np.eye(5), (2, 3, 1, 1)))
    # Uniform scores and identity V make each dropped weight observable.
    expected = np.ones(v.shape)
    if kernel is Causal:
        expected = np.tril(expected)
    expected /= expected.sum(-1, keepdims=True)
    layer.eval()
    assert_close_torch(layer(q, q, v)[0], expected)
    layer.train()
    out, weights = layer(q, q, v)
    kept = out.data != 0
    assert kept.any() and ((expected > 0) & ~kept).any()
    assert_close_torch(out, 2 * expected * kept)
    if kernel in (ScaledDotProductAttention, FlashAttentionLike, Causal):
        assert_close_torch(weights, out)


@pytest.mark.parametrize("feature", ["elu", "relu", "identity"])
@pytest.mark.parametrize("t,s", [(5, 5), (3, 6)])
def test_linear_attention(lunar, feature, t, s):
    inputs = _inputs(t, s)
    if feature != "elu":
        for x in inputs[:2]:
            x.data[..., 0] = 2
    q, k, v = refs = [to_torch(x, requires_grad=True) for x in inputs]
    phi = {"elu": lambda x: F.elu(x) + 1, "relu": F.relu, "identity": lambda x: x}[feature]
    mask = np.ones((2, s)) if t != s else None
    if mask is not None:
        mask[0, -2:] = 0
        k_features = phi(k) * torch.from_numpy(mask)[:, None, :, None]
    else:
        k_features = phi(k)
    # Katharopoulos et al. Eq. 4, evaluated without reassociation.
    scores = phi(q) @ k_features.transpose(-1, -2)
    expected = (scores @ v) / (scores.sum(-1, keepdim=True) + 1e-6)
    out, weights = LinearAttention(feature)(*inputs, mask=None if mask is None else Tensor(mask))
    assert weights is None
    _check(out, expected, inputs, refs)


@pytest.mark.parametrize("feature,scale,sign", [("relu", 1e-5, 1), ("identity", 1, -1)])
def test_linear_nonzero_denominators(lunar, feature, scale, sign):
    # K-465 zeroes only rows with zero mass. Tiny positive (relu) and negative
    # (identity) denominators keep the +1e-6 formula from F3.10.
    inputs = _inputs(4, 5)
    inputs[0].data[...] *= scale
    inputs[0].data[..., 0] = sign * 2 * scale
    inputs[1].data[..., 0] = 2
    q, k, v = refs = [to_torch(x, requires_grad=True) for x in inputs]
    phi = {"relu": F.relu, "identity": lambda x: x}[feature]
    scores = phi(q) @ phi(k).transpose(-1, -2)
    denominators = scores.sum(-1, keepdim=True)
    if sign > 0:
        assert bool(((denominators > 0) & (denominators < 1e-3)).all())
    else:
        assert bool((denominators < -1).all())
    expected = (scores @ v) / (denominators + 1e-6)
    out, _ = LinearAttention(feature)(*inputs)
    _check(out, expected, inputs, refs)


def test_flash_large_scores(lunar):
    # Logits near 1e3 overflow exp in float64 unless the row maximum is subtracted first.
    inputs = [Tensor(np.random.randn(2, 3, 5, 4) * scale, requires_grad=True) for scale in (40, 40, 1)]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    out, _ = FlashAttentionLike()(*inputs)
    _check(out, F.scaled_dot_product_attention(*refs), inputs, refs)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("feature", ["elu", "relu"])
def test_linear_zero_denominator(ops_backend, monkeypatch, feature):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    ops_backend.set_dtype("float32")
    ops_backend.set_mixed_precision(True)
    xp = ops_backend.xp
    q, k, v = _inputs(4, 5)
    if feature == "elu":
        mask = Tensor(np.array([[0] * 5, [1] * 5]))
        empty = 0
    else:
        mask = None
        empty = np.s_[:, :, ::2]
        q.data[empty] = -1
        q.data[:, :, 1::2, 0] = 1
        k.data[..., 0] = 1
    with amp.autocast():
        out, _ = LinearAttention(feature)(q, k, v, mask=mask)
    assert out.dtype == np.float16
    assert xp.isfinite(out.data).all() and xp.any(out.data != 0)
    assert xp.all(out.data[empty] == 0)
    out.backward(xp.ones_like(out.data))
    for x in (q, k, v):
        assert xp.isfinite(x.grad).all()
    assert xp.all(q.grad[empty] == 0)
    if mask is not None:
        assert xp.all(k.grad[0] == 0) and xp.all(v.grad[0] == 0)
