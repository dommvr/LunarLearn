"""Position-dependent scores and rotations, independently of the projections."""

from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor, ops
from lunarlearn.nn.transformer.attention import (
    CausalScaledDotProductAttention as Causal,
    FlashAttentionLike,
    LocalAttention,
    ScaledDotProductAttention,
)
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention
from lunarlearn.nn.transformer.utils.positional_encoding import (
    apply_rope,
    get_alibi_bias,
    get_relative_position_index,
)
from tests.helpers import assert_close_torch, to_torch

_KERNELS = [ScaledDotProductAttention, FlashAttentionLike, LocalAttention, Causal]


def _alibi(heads, t, s):
    # Press et al. append odd exponents from the next power of two.
    n = 1 << (heads.bit_length() - 1)
    indices = torch.arange(1, n + 1, dtype=torch.double)
    extra = torch.arange(heads - n, dtype=torch.double) + 0.5
    slopes = 2 ** (-8 * torch.cat([indices, extra]) / n)
    distances = (torch.arange(t)[:, None] - torch.arange(s)).abs()
    return -slopes[:, None, None] * distances


@pytest.mark.parametrize("heads,t,s", [(8, 3, 3), (6, 3, 5)])
def test_alibi_slopes(lunar, heads, t, s):
    q, k = [Tensor(np.zeros((2, heads, length, 4))) for length in (t, s)]
    bias = to_torch(get_alibi_bias(q, k))
    assert_close_torch(bias.expand(2, heads, t, s), _alibi(heads, t, s).expand(2, heads, t, s))


@pytest.mark.parametrize("kernel", _KERNELS)
# Causal reaches K-205 after K-406. Local also slices the wrong axes.
def test_alibi_scores(lunar, kernel):
    inputs = [Tensor(np.random.randn(2, 3, 5, 4), requires_grad=True) for _ in range(3)]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    bias = _alibi(3, 5, 5)
    if kernel is Causal:
        bias.masked_fill_(torch.ones(5, 5).triu(1).bool(), -torch.inf)
    if kernel is LocalAttention:
        bias.masked_fill_((torch.arange(5)[:, None] - torch.arange(5)).abs() > 1, -torch.inf)
    layer = kernel(window_size=1) if kernel is LocalAttention else kernel()
    out, _ = layer(*inputs, pos_mode="alibi")
    ref = F.scaled_dot_product_attention(*refs, attn_mask=bias)
    assert_close_torch(out, ref)
    grad = np.random.randn(*out.shape)
    out.backward(grad)
    ref.backward(torch.from_numpy(grad))
    for x, r in zip(inputs, refs, strict=True):
        assert_close_torch(x.grad, r.grad)


@pytest.mark.parametrize("kernel", _KERNELS)
# K-407 precedes K-205 in the causal kernel and K-463 in zero_grad.
def test_relative_log_odds(lunar, kernel):
    layer = kernel()
    q = Tensor(np.zeros((2, 3, 5, 5)))
    v = Tensor(np.tile(np.eye(5), (2, 3, 1, 1)))
    layer(q, q, v, pos_mode="relative")
    bias = layer.rel_bias
    bias.data[...] = np.random.randn(*bias.data.shape)
    out, _ = layer(q, q, v, pos_mode="relative")
    # log(p_ij / p_ii) cancels the row normalizer. Equal offsets must
    # access the same parameters, even when initial values happen to agree.
    differences = []
    for delta in (1, 2):
        odds = ops.log(out[:, :, delta, 0]) - ops.log(out[:, :, delta, delta])
        shifted = ops.log(out[:, :, delta + 1, 1]) - ops.log(out[:, :, delta + 1, delta + 1])
        assert_close_torch(odds, shifted)
        assert np.any(odds.data != 0)
        differences.append(odds.data)
    assert not np.allclose(*differences)
    if kernel is not Causal:
        reverse = ops.log(out[:, :, 0, 2]) - ops.log(out[:, :, 0, 0])
        assert not np.allclose(reverse.data, odds.data)
    odds.backward(np.ones(odds.shape), retain_graph=True)
    grad = bias.grad.copy()
    assert np.any(grad != 0) and np.isfinite(grad).all()
    # Each example contributes +1 at offset 2 and -1 at offset 0.
    target = np.zeros(grad.size)
    target[:3], target[-3:] = -2, 2
    assert_close_torch(np.sort(grad.ravel()), target)
    layer.zero_grad()
    shifted.backward(np.ones(shifted.shape))
    assert_close_torch(bias.grad, grad)


@pytest.mark.parametrize("kernel", _KERNELS)
def test_relative_parameter(lunar, kernel):
    layer = kernel()
    layer.set_param("rel_bias", frozen=True, decay_exempt=True, lr_scale=0.25)
    layer.initialize(3, 5)
    bias = layer.rel_bias
    assert bias.frozen and bias.decay_exempt and bias.lr_scale == 0.25


@pytest.mark.parametrize("kernel", _KERNELS)
def test_relative_trainable(lunar, kernel):
    layer = kernel()
    layer.initialize(3, 5)
    assert any(p is layer.rel_bias for p in layer.parameters())


def _rotate(x, start):
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    positions = torch.arange(start, start + x.size(-2))[:, None]
    angles = positions * 10000 ** (-torch.arange(0, x.size(-1), 2, dtype=x.dtype) / x.size(-1))
    return torch.view_as_real(pairs * torch.exp(1j * angles)).flatten(-2)


@pytest.mark.parametrize("start", [0, 7])
def test_rope_complex(lunar, start):
    inputs = [Tensor(np.random.randn(2, 3, 5, 8), requires_grad=True) for _ in range(2)]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    rotated = apply_rope(*inputs, start_pos=start)
    for x, y, r in zip(inputs, rotated, refs, strict=True):
        expected = _rotate(r, start)
        assert_close_torch(y, expected)
        if start == 0:
            np.testing.assert_array_equal(y.data[:, :, 0], x.data[:, :, 0])
        grad = np.random.randn(*y.shape)
        y.backward(grad)
        expected.backward(torch.from_numpy(grad))
        assert_close_torch(x.grad, r.grad)


# F4.10b: angles kept from an earlier call must never serve another position, shape, dtype or device.
@pytest.mark.parametrize("devices", [
    pytest.param(("cpu",), id="cpu"),
    pytest.param(("cpu", "gpu"), id="cpu-gpu", marks=pytest.mark.gpu),
])
def test_rope_does_not_depend_on_earlier_calls(lunar, devices, request):
    if "gpu" in devices:
        request.getfixturevalue("gpu")
    rng = np.random.default_rng(5)
    cases = list(product((0, 7), (3, 5), (4, 8), ("float32", "float64"), devices))
    # The second pass repeats every case after all the others.
    for start, length, dim, dtype, device in cases + cases:
        values = rng.standard_normal((2, 3, length, dim)).astype(dtype)
        q, k = apply_rope(*(Tensor(v, dtype=dtype, device=device) for v in (values, -values)), start_pos=start)
        expected = _rotate(to_torch(values.astype("float64")), start).numpy().astype(dtype)
        assert q.device == k.device == device
        assert q.dtype == k.dtype == np.dtype(dtype)
        # Float32 angles in a float64 rotation would leave an error of about 1e-8.
        tolerance = dict(rtol=1e-12, atol=1e-12) if dtype == "float64" else {}
        assert_close_torch(q, expected, **tolerance)
        assert_close_torch(k, -expected, **tolerance)


def test_rope_translation(lunar):
    inputs = [Tensor(np.random.randn(2, 3, 5, 8)) for _ in range(2)]
    scores = []
    for start in (0, 11):
        q, k = apply_rope(*inputs, start_pos=start)
        scores.append(q.data @ k.data.swapaxes(-1, -2))
    assert_close_torch(*scores)


def test_window_relative_index(lunar):
    # Enumerate signed offsets in row-major order for a non-square window.
    coords = [(i, j) for i in range(2) for j in range(3)]
    expected = [[(i - u + 1) * 5 + j - v + 2 for u, v in coords] for i, j in coords]
    np.testing.assert_array_equal(get_relative_position_index(2, 3), expected)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("rotary"),
        pytest.param("alibi"),
    ],
)
def test_decoding_positions(lunar, mode):
    layer = MultiHeadAttention(16, 4, pos_mode=mode, keep_prob=0.5)
    layer.eval()
    x = Tensor(np.random.randn(2, 5, 16))
    _, _, cache = layer(x[:, :3], use_cache=True)
    actual, weights, _ = layer(x[:, 3:], cache=cache, mask=Tensor(np.tri(2, 5, k=3)))
    q, k, v = [
        (to_torch(x) @ to_torch(p.data)).reshape(2, 5, 4, 4).transpose(1, 2)
        for p in (layer.Wq, layer.Wk, layer.Wv)
    ]
    scores = torch.zeros(4, 5, 5, dtype=q.dtype)
    if mode == "rotary":
        q, k = _rotate(q, 0), _rotate(k, 0)
    else:
        scores = _alibi(4, 5, 5)
    scores = scores + (q @ k.transpose(-2, -1)) / 2
    scores.masked_fill_(torch.ones(5, 5).triu(1).bool(), -torch.inf)
    probs = scores.softmax(-1)[:, :, 3:]
    expected = (probs @ v).transpose(1, 2).reshape(2, 2, 16) @ to_torch(layer.Wo.data)
    assert_close_torch(weights, probs)
    assert_close_torch(actual, expected)


def test_relative_clipped_distances(lunar):
    layer = ScaledDotProductAttention()
    layer.initialize(3, 3)
    bias = layer.rel_bias
    bias.data[...] = np.random.randn(3, 5)
    q = Tensor(np.zeros((2, 3, 6, 4)))
    v = Tensor(np.tile(np.eye(6), (2, 3, 1, 1)))
    out, _ = layer(q, q, v, pos_mode="relative")

    # Zero dot products and identity values expose the bias softmax directly.
    table = to_torch(bias.data, requires_grad=True)
    i = torch.arange(6)
    indices = 2 + (i[:, None] - i).clamp(-2, 2)
    expected = table[:, indices].softmax(-1).expand(2, -1, -1, -1)
    assert_close_torch(out, expected)
    grad = np.random.randn(*out.shape)
    out.backward(grad)
    expected.backward(torch.from_numpy(grad))
    assert_close_torch(bias.grad, table.grad)
