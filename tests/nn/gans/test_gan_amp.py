"""AMP boundaries and live GPU allocations in alternating GAN steps."""

import gc

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.amp.loss_scaler import DynamicLossScaler
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import SGD
from tests.train.models.zoo_checks import assert_same_state

pytestmark = pytest.mark.gpu


@pytest.fixture
def mixed(lunar, gpu, monkeypatch):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    scaler = DynamicLossScaler(init_scale=16, step=1)
    monkeypatch.setattr(amp.STATE, "_scaler", scaler)
    return scaler


def _build(gpu, ema=False):
    gpu.random.seed(18)
    real = Tensor([[0.5, 0.25], [-0.5, -0.75], [1, -1]])
    g, d = Sequential(Dense(2)), Sequential(Dense(1))
    g(real)
    d(real)
    return GAN(g, d, SGD(), SGD(), gamma_gp=0, use_ema=ema, ema_decay=0.5), real


def test_unscaled_losses(mixed, gpu):
    gan, real = _build(gpu)
    ref = gan.step(real, 2, enable_amp=False)
    gan, real = _build(gpu)
    losses = gan.step(real, 2, enable_amp=True)
    assert losses == pytest.approx(ref, rel=2e-3, abs=1e-4)


def test_scale_per_optimizer(mixed, gpu, monkeypatch):
    gan, real = _build(gpu)
    seen = []
    step = amp.step_if_ready

    def observe(optimizer, model):
        seen.append((model, mixed.scale))
        step(optimizer, model)

    monkeypatch.setattr(amp, "step_if_ready", observe)
    gan.step(real, 2, d_steps=3)
    assert seen == [(gan.D, 16), (gan.D, 32), (gan.D, 64), (gan.G, 128)]
    assert mixed.scale == 256


@pytest.mark.parametrize(
    "role",
    ["D", "G"],
)
def test_overflow(mixed, gpu, monkeypatch, role):
    gan, real = _build(gpu, ema=True)
    for _ in range(2):
        gan.step(real, 2, enable_amp=False)
    target = getattr(gan, role)
    weights = [p.data.copy() for p in target.parameters()]
    ema = gan.G_ema.state_dict()
    step = amp.step_if_ready

    def overflow(optimizer, model):
        if model is target:
            list(model.parameters())[0].grad.fill(gpu.inf)
        step(optimizer, model)

    monkeypatch.setattr(amp, "step_if_ready", overflow)
    gan.step(real, 2)
    assert mixed.scale == 16  # One halving and one doubling.
    for p, before in zip(target.parameters(), weights, strict=True):
        gpu.testing.assert_array_equal(p.data, before)
    if role == "G":
        assert_same_state(gan.G_ema.state_dict(), ema)


def test_live_allocations(mixed, gpu):
    gan, real = _build(gpu)
    pool = gpu.get_default_memory_pool()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(4):
            gan.step(real, 2, enable_amp=False)
        sizes = []
        for _ in range(12):
            gan.step(real, 2, enable_amp=False)
            sizes.append(pool.used_bytes())
        assert np.ptp(sizes) == 0
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("enabled", [False, True])
def test_generate_precision(mixed, gpu, monkeypatch, enabled):
    gan, _ = _build(gpu)
    forward, dtypes = gan.G.forward, []

    def observe(z):
        y = forward(z)
        dtypes.append(y.dtype)
        return y

    monkeypatch.setattr(gan.G, "forward", observe)
    gan.generate(3, 2, enable_amp=enabled)
    # Half precision reaches the last layer only under autocast.
    assert dtypes == [np.float16 if enabled else np.float32]
