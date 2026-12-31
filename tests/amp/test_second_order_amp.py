"""Gradient penalties under autocast and loss scaling, against float32 PyTorch."""

import numpy as np
import pytest
import torch

from lunarlearn import amp as amp_api
from lunarlearn.amp import amp
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Sequential
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import SGD
from tests.helpers import assert_close_torch, to_torch

# float16 has a unit roundoff of 2**-11 = 4.9e-4. The values below are of order one, so atol
# allows a few of these errors, from terms that cancel in the sums. The same steps computed
# in float32 have to meet the default tolerance.
_TOLERANCES = {"float16": {"rtol": 4e-3, "atol": 2 ** -9}, "float32": {}}


@pytest.fixture
def state(lunar, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    return amp.STATE


@pytest.fixture
def gpu_amp(gpu, lunar, state):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    return gpu


def _data(shape, seed=42):
    return Tensor(np.random.default_rng(seed).normal(size=shape), dtype="float32")


@pytest.mark.gpu
def test_rules_do_not_cast_under_autocast(gpu_amp):
    x = _data((4, 5)).requires_grad_()
    with amp.autocast():
        half = ops.tanh(x)
        full = ops.exp(half)     # d(exp(h)) = g * exp(h) is a product, half precision under autocast
        out = (full * full).sum()
    assert half.dtype == np.float16 and full.dtype == np.float32

    def derivatives():
        first = autograd.grad(out, (x, half, full), create_graph=True)
        second = autograd.grad(sum((g * g).sum() for g in first), (x, half, full), retain_graph=True)
        return *first, *second

    outside = derivatives()
    with amp.autocast():
        inside = derivatives()
        assert amp.STATE.enabled
    ordinary = autograd.grad(out, (x, half, full), retain_graph=True)
    for value, ref in zip(inside, outside, strict=True):
        assert value.dtype == ref.dtype
        gpu_amp.testing.assert_array_equal(value.data, ref.data)
    for value, ref in zip(inside, ordinary, strict=False):
        assert value.dtype == ref.dtype
        assert_close_torch(value.astype("float32"), ref.astype("float32"), rtol=2e-3, atol=1e-6)


def _penalized_step(scale, compute):
    """Return the unscaled weight gradients of loss + penalty, and the float32 references.

    Both terms have the factor 1/16, so 65536 times a gradient still fits in float16. The
    results are multiplied by 16 again, which is exact.
    """
    amp.STATE._scaler = None
    backend.set_scaling_factor(scale)
    backend.set_seed(3)
    model = Sequential(Dense(6, activation="tanh"), Dense(1))
    x, y = _data((16, 4)), _data((16, 1), 7)
    model(x)
    x.requires_grad_()
    params = list(model.parameters())

    with amp.autocast(dtype=compute):
        out = model(x)
        loss = ops.mean((out - y) ** 2) / 16
    assert out.dtype == compute
    g, = autograd.grad(amp.scale_loss(loss), x, create_graph=True)
    g = amp.unscale(g)
    assert g.dtype == np.float32
    penalty = ops.mean((ops.norm(g * 256, axis=1) - 1) ** 2) / 16
    total = loss + penalty
    amp.scale_loss(total).backward()
    assert amp.unscale_grads(model)
    amp.update_scale()

    refs = [to_torch(p.data, requires_grad=True) for p in params]
    w1, b1, w2, b2 = refs
    tx = to_torch(x, requires_grad=True)
    ref_out = (tx @ w1.T + b1.flatten()).tanh() @ w2.T + b2.flatten()
    ref_loss = (ref_out - to_torch(y)).square().mean() / 16
    ref_g, = torch.autograd.grad(ref_loss, tx, create_graph=True)
    ref_total = ref_loss + ((ref_g * 256).norm(dim=1) - 1).square().mean() / 16
    ref_total.backward()
    assert_close_torch(g * 256, ref_g * 256, **_TOLERANCES[compute])
    assert_close_torch(total * 16, ref_total * 16, **_TOLERANCES[compute])
    return [p.grad * 16 for p in params], [ref.grad * 16 for ref in refs]


@pytest.mark.gpu
@pytest.mark.parametrize("compute", _TOLERANCES)
@pytest.mark.parametrize("scale", [1, 1024, 65536])
def test_penalty_does_not_depend_on_the_loss_scale(gpu_amp, scale, compute):
    grads, refs = _penalized_step(scale, compute)
    for grad, ref in zip(grads, refs, strict=True):
        assert grad.dtype == np.float32
        assert_close_torch(grad, ref, **_TOLERANCES[compute])


@pytest.mark.gpu
def test_overflow_of_the_first_gradient_skips_the_step(gpu_amp, capsys):
    backend.set_scaling_factor(65536)
    model = Dense(1)
    x = _data((2, 3))
    model(x)
    model.W.data[...] = 1
    x.requires_grad_()
    before = [p.data.copy() for p in model.parameters()]
    with amp.autocast():
        loss = model(x).sum()  # d(S * loss)/dx = 65536 exceeds the float16 maximum
    g, = autograd.grad(amp.scale_loss(loss), x, create_graph=True)
    assert not backend.xp.isfinite(g.data).any()
    penalty = (amp.unscale(g) ** 2).mean()
    amp.scale_loss(loss + penalty).backward()
    amp.step_if_ready(SGD(0.1), model)
    amp.update_scale()
    for p, value in zip(model.parameters(), before, strict=True):
        gpu_amp.testing.assert_array_equal(p.data, value)
    assert amp.STATE.scaler.scale == 32768


def test_unscale_without_scaling_returns_the_gradient(lunar, state):
    x = Tensor([2., -3.], requires_grad=True)
    g, = autograd.grad(amp.scale_loss((x ** 3).sum()), x, create_graph=True)
    assert amp_api.unscale(g) is g


@pytest.mark.parametrize("source", ["float16", "float32"])
def test_unscale_divides_in_master_precision(lunar, state, source):
    lunar.set_dtype("float32")
    lunar.set_scaling_factor(65536)
    state.active = True
    amp.scale_loss(Tensor([1.]))
    # 2**-14 / 2**16 rounds to zero in float16, whose smallest number is 2**-24.
    g = Tensor([2. ** -14, 3.], dtype=source, requires_grad=True)
    out = amp_api.unscale(g)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out.data, np.array([2. ** -30, 3 * 2. ** -16], dtype="float32"))
    np.testing.assert_array_equal(g.data, np.array([2. ** -14, 3.], dtype=source))
    # The factor 1/S is a part of the graph.
    np.testing.assert_array_equal(autograd.grad((out * 2.0 ** 16).sum(), g)[0].data, [1., 1.])
