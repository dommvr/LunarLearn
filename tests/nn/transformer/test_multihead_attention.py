"""Projection gradients, grouped KV heads, and incremental decoding."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.transformer.attention import FlashAttentionLike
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
        pytest.param(1, marks=pytest.mark.xfail(strict=True, reason="K-410")),
        pytest.param(2, marks=pytest.mark.xfail(strict=True, reason="K-410")),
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
            pytest.param(mode, heads, marks=pytest.mark.xfail(strict=True, reason="K-410"))
            for mode in _MODES
            for heads in (1, 2)
        ),
        ("none", 4),
        ("sinusoidal", 4),
        ("learnable", 4),
        pytest.param("rotary", 4, marks=pytest.mark.xfail(strict=True, reason="K-409")),
        pytest.param("alibi", 4, marks=pytest.mark.xfail(strict=True, reason="K-406")),
        pytest.param("relative", 4, marks=pytest.mark.xfail(strict=True, reason="K-407")),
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
        pytest.param("relative", marks=pytest.mark.xfail(strict=True, reason="K-407")),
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


@pytest.mark.xfail(strict=True, reason="K-461")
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
@pytest.mark.xfail(strict=True, reason="K-464")
def test_gpu_score_dtype(ops_backend):
    ops_backend.set_dtype("float32")
    layer = MultiHeadAttention(16, 4)
    x = Tensor(np.random.randn(2, 5, 16))
    out, weights, _ = layer(x)
    assert weights.dtype == out.dtype == x.dtype == np.float32
