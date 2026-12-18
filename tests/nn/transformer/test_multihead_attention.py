"""Projection gradients, grouped KV heads, and incremental decoding."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.transformer.attention import (
    CausalScaledDotProductAttention,
    FlashAttentionLike,
    LinearAttention,
    LocalAttention,
)
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

_NAMES = ("Wq", "Wk", "Wv", "Wo")
_MODES = ["none", "sinusoidal", "learnable", "rotary", "alibi", "relative"]


def _projections(layer):
    return [getattr(layer, name) for name in _NAMES]


def _torch_mha(layer, dtype):
    ref = torch.nn.MultiheadAttention(16, 4, bias=False, batch_first=True, dtype=dtype)
    q, k, v, out = [to_torch(p.data).T for p in _projections(layer)]
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([q, k, v]))
        ref.out_proj.weight.copy_(out)
    return ref


def _compare(layer, batch, length, kind, backend=np, mixed=False):
    x = Tensor(np.random.randn(batch, length, 16), requires_grad=True)
    context = Tensor(np.random.randn(batch, 6, 16), requires_grad=True) if kind == "cross" else None
    mask = np.tril(np.ones((length, length))) if kind == "causal" else None
    from lunarlearn.amp import amp

    with amp.autocast() if mixed else nullcontext():
        out, weights, cache = layer(x, context=context, mask=None if mask is None else Tensor(mask))
    assert cache is None
    query = to_torch(x, requires_grad=True)
    key = query if context is None else to_torch(context, requires_grad=True)
    ref = _torch_mha(layer, query.dtype)
    blocked = None if mask is None else torch.from_numpy(mask == 0)
    expected, probs = ref(query, key, key, attn_mask=blocked, average_attn_weights=False)
    tol = dict(rtol=0.01, atol=0.005) if mixed else {}
    assert_close_torch(out, expected, **tol)
    assert_close_torch(weights, probs, **tol)
    grad = torch.randn_like(expected)
    out.backward(backend.asarray(grad.numpy(), dtype=out.dtype))
    expected.backward(grad)
    assert_close_torch(x.grad, query.grad, **tol)
    if context is not None:
        assert_close_torch(context.grad, key.grad, **tol)
    gradients = [*ref.in_proj_weight.grad.chunk(3), ref.out_proj.weight.grad]
    for p, g in zip(_projections(layer), gradients, strict=True):
        assert_close_torch(p.grad, g.T, **tol)
    return out


@pytest.mark.parametrize("kind", ["self", "cross", "causal"])
def test_mha(lunar, kind):
    layer = MultiHeadAttention(16, 4)
    _compare(layer, 2, 5, kind)
    layer.zero_grad()
    _compare(layer, 1, 3, kind)


@pytest.mark.parametrize(
    "heads",
    [
        pytest.param(1),
        pytest.param(2),
        4,
    ],
)
def test_grouped_projections(lunar, heads):
    layer = MultiHeadAttention(16, 4, n_kv_heads=heads, attention=FlashAttentionLike)
    x = Tensor(np.random.randn(2, 5, 16), requires_grad=True)
    out, _, _ = layer(x)
    query = to_torch(x, requires_grad=True)
    params = [to_torch(p.data, requires_grad=True) for p in _projections(layer)]
    q, k, v = [
        (query @ w).reshape(2, 5, h, 4).transpose(1, 2)
        for w, h in zip(params[:3], (4, heads, heads), strict=True)
    ]
    # Ainslie et al. share a KV pair across consecutive query heads.
    groups = torch.arange(4) // (4 // heads)
    result = F.scaled_dot_product_attention(q, k[:, groups], v[:, groups])
    expected = result.transpose(1, 2).reshape(2, 5, 16) @ params[3]
    assert_close_torch(out, expected)
    grad = torch.randn_like(expected)
    out.backward(grad.numpy())
    expected.backward(grad)
    assert_close_torch(x.grad, query.grad)
    for p, w in zip(_projections(layer), params, strict=True):
        assert_close_torch(p.grad, w.grad)


# K-410 blocks the positional paths K-409, K-406 and K-407 for grouped heads.
@pytest.mark.parametrize(
    "mode,heads",
    [
        *(
            pytest.param(mode, heads)
            for mode in _MODES
            for heads in (1, 2)
        ),
        ("none", 4),
        ("sinusoidal", 4),
        ("learnable", 4),
        pytest.param("rotary", 4),
        pytest.param("alibi", 4),
        pytest.param("relative", 4),
    ],
)
def test_cache(lunar, heads, mode):
    layer = MultiHeadAttention(16, 4, n_kv_heads=heads, pos_mode=mode)
    layer.eval()
    x = Tensor(np.random.randn(2, 5, 16))
    mask = Tensor(np.tril(np.ones((5, 5))))
    if mode == "relative":
        layer(x)
        bias = layer.attention.rel_bias
        bias.data[...] = np.random.randn(*bias.data.shape)
    full, _, _ = layer(x, mask=mask)
    cache = None
    for i in range(5):
        step, _, cache = layer(x[:, i : i + 1], cache=cache, use_cache=True)
        for value in cache:
            assert value.shape == (2, heads, i + 1, 4)
        assert_close_torch(step, full[:, i : i + 1])


@pytest.mark.parametrize(
    "mode",
    [
        "sinusoidal",
        pytest.param("relative"),
    ],
)
def test_lazy_state(lunar, mode):
    layer = MultiHeadAttention(16, 4, pos_mode=mode)
    x = Tensor(np.random.randn(2, 5, 16))
    layer(x)
    if mode == "relative":
        bias = layer.attention.rel_bias
        bias.data[...] = np.random.randn(*bias.data.shape)
    expected, weights, _ = layer(x)
    fresh = MultiHeadAttention(16, 4, pos_mode=mode)
    fresh.load_state_dict(layer.state_dict())
    actual, restored, _ = fresh(x)
    assert_close_torch(actual, expected)
    assert_close_torch(restored, weights)


def test_parameter_settings(lunar):
    layer = MultiHeadAttention(16, 4)
    for i, name in enumerate(_NAMES):
        layer.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.1 * (i + 1))
    layer(Tensor(np.ones((1, 3, 16))))
    for i, p in enumerate(_projections(layer)):
        assert p.frozen and p.decay_exempt and p.lr_scale == 0.1 * (i + 1)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("mixed", [False, True])
def test_gpu_mha(ops_backend, mixed, monkeypatch):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    ops_backend.set_dtype("float32")
    ops_backend.set_mixed_precision(mixed)
    layer = MultiHeadAttention(16, 4)
    out = _compare(layer, 2, 5, "self", ops_backend.xp, mixed)
    assert out.device == "gpu"
    if mixed:
        assert out.dtype == np.float16
    for p in _projections(layer):
        for array in (p.data, p.grad):
            assert isinstance(array, ops_backend.xp.ndarray)
            assert array.dtype == np.float32


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_gpu_score_dtype(ops_backend):
    ops_backend.set_dtype("float32")
    layer = MultiHeadAttention(16, 4)
    x = Tensor(np.random.randn(2, 5, 16))
    out, weights, _ = layer(x)
    assert weights.dtype == out.dtype == x.dtype == np.float32


@pytest.mark.parametrize("mode", ["none", "rotary", "alibi", "relative"])
@pytest.mark.parametrize("kernel", [CausalScaledDotProductAttention, LocalAttention, FlashAttentionLike])
def test_cache_chunks(lunar, kernel, mode):
    # Chunks after a prefix shift the causal triangle and the local window by the cache length.
    layer = MultiHeadAttention(16, 4, n_kv_heads=2, attention=kernel, pos_mode=mode)
    if kernel is LocalAttention:
        layer.attention.window_size = 1
    layer.eval()
    x = Tensor(np.random.randn(3, 6, 16))
    if mode == "relative":
        layer(x)
        bias = layer.attention.rel_bias
        bias.data[...] = np.random.randn(*bias.data.shape)
    causal = kernel is CausalScaledDotProductAttention
    full, weights, _ = layer(x, mask=None if causal else Tensor(np.tri(6)))
    cache, start = None, 0
    for size in (2, 1, 3):
        mask = None if causal else Tensor(np.tri(size, start + size, k=start))
        step, step_weights, cache = layer(x[:, start : start + size], mask=mask, cache=cache, use_cache=True)
        assert_close_torch(step, full[:, start : start + size])
        if weights is not None:
            assert_close_torch(step_weights, weights[:, :, start : start + size, : start + size])
        start += size


def test_lazy_state_longer_table(lunar):
    # A table saved after a long sequence must survive a shorter first call.
    layer = MultiHeadAttention(16, 4, pos_mode="relative")
    layer(Tensor(np.random.randn(1, 7, 16)))
    bias = layer.attention.rel_bias
    bias.data[...] = np.random.randn(*bias.data.shape)
    x = Tensor(np.random.randn(2, 4, 16))
    expected, _, _ = layer(x)
    fresh = MultiHeadAttention(16, 4, pos_mode="relative")
    fresh.load_state_dict(layer.state_dict())
    actual, _, _ = fresh(x)
    assert fresh.attention.rel_bias.data.shape == bias.data.shape
    assert_close_torch(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_linear_projection_gradients(ops_backend, monkeypatch):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    ops_backend.set_dtype("float32")
    xp = ops_backend.xp
    layer = MultiHeadAttention(16, 4, attention=LinearAttention)
    x = Tensor(np.random.randn(2, 5, 16))
    mask = Tensor(np.array([[0] * 5, [1] * 5]))
    grad = xp.asarray(np.random.randn(*x.shape))
    for mixed in (False, True):
        layer.zero_grad()
        ops_backend.set_mixed_precision(mixed)
        with amp.autocast(enabled=mixed):
            out, _, _ = layer(x, mask=mask)
        assert out.dtype == (np.float16 if mixed else np.float32)
        out.backward(grad.astype(out.dtype))
        grads = [p.grad.copy() for p in (layer.Wq, layer.Wk, layer.Wv)]
        if not mixed:
            reference = grads
        else:
            for actual, expected in zip(grads, reference, strict=True):
                assert xp.isfinite(actual).all()
                assert_close_torch(actual, expected, rtol=0.01, atol=0.005)


def test_linear_pad_mask(lunar):
    from lunarlearn.nn.transformer.utils.masks import make_pad_mask

    layer = MultiHeadAttention(12, 3, attention=LinearAttention)
    values = np.random.randn(2, 5, 12)
    grad = np.random.randn(*values.shape)
    ids = np.array([[1, 2, 0, 0, 0], [0, 3, 4, 5, 6]])

    def run(mask):
        layer.zero_grad()
        x = Tensor(values, requires_grad=True)
        out, _, _ = layer(x, mask=mask)
        out.backward(grad)
        return [out.data, x.grad, *(p.grad.copy() for p in _projections(layer))]

    expected = run(Tensor(ids != 0))
    actual = run(make_pad_mask(Tensor(ids)))
    for a, b in zip(actual, expected, strict=True):
        assert_close_torch(a, b)


@pytest.mark.parametrize("shape", [(2, 1, 5, 5), (2, 3, 1, 5)])
def test_linear_rejects_non_key_mask(lunar, shape):
    layer = MultiHeadAttention(12, 3, attention=LinearAttention)
    with pytest.raises(ValueError) as error:
        layer(Tensor(np.ones((2, 5, 12))), mask=Tensor(np.ones(shape)))
    assert str(shape) in str(error.value)


def test_relative_max_len(lunar):
    layer = MultiHeadAttention(12, 3, pos_mode="relative", max_len=8)
    x = Tensor(np.random.randn(2, 3, 12))
    layer(x)
    bias = layer.attention.rel_bias
    assert bias.data.shape == (3, 15)
    bias.data[...] = np.random.randn(3, 15)
    expected, weights, _ = layer(x)
    fresh = MultiHeadAttention(12, 3, pos_mode="relative", max_len=8)
    fresh.load_state_dict(layer.state_dict())
    actual, restored, _ = fresh(x)
    assert_close_torch(actual, expected)
    assert_close_torch(restored, weights)


@pytest.mark.xfail(strict=True, reason="K-474")
@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_invalid_relative_max_len(lunar, value):
    with pytest.raises(ValueError) as exc:
        MultiHeadAttention(12, 3, pos_mode="relative", max_len=value)
    assert str(value) in str(exc.value)


@pytest.mark.parametrize("value,width", [(None, 5), (1, 1), (np.int64(6), 11)])
def test_valid_relative_max_len(lunar, value, width):
    layer = MultiHeadAttention(12, 3, pos_mode="relative", max_len=value)
    layer(Tensor(np.random.randn(2, 3, 12)))
    assert layer.attention.rel_bias.shape == (3, width)
