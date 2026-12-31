"""GAN steps with a gradient penalty: normalization, precision and failures."""

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN, sample_noise, standard_penalty
from lunarlearn.nn.layers import BatchNorm1D, Dense
from lunarlearn.nn.optim.optimizers import SGD
from tests.helpers import assert_close_torch, to_torch
from tests.nn.gans.test_gan import _linear_pair, _sgd
from tests.nn.gans.test_ganloss import _reference
from tests.nn.gans.test_penalties import _torch_penalty


@pytest.mark.parametrize("loss,mixed", [
    ("wasserstein", False),
    pytest.param("vanilla", False, marks=pytest.mark.xfail(strict=True, reason="D-292")),
    pytest.param("lsgan", False, marks=pytest.mark.xfail(strict=True, reason="D-292")),
    pytest.param("hinge", False, marks=pytest.mark.xfail(strict=True, reason="D-292")),
    pytest.param("vanilla", True, marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="D-292")]),
])
def test_r1_steps(lunar, request, monkeypatch, loss, mixed):
    if mixed:
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
        backend.set_mixed_precision(True)
        monkeypatch.setattr(amp, "STATE", amp._AmpState())
        amp.STATE.scaler.scale = 16
        backend.xp.random.seed(7)
    g, gen = _linear_pair(3, 2)
    d, disc = _linear_pair(2, 1)
    gan = GAN(g, d, SGD(0.04), SGD(0.04), loss=loss, mode_gp="r1", gamma_gp=1.5)
    real = Tensor(np.random.randn(5, 2))
    x = to_torch(real).double()
    draws = []

    def noise(*args, **kwargs):
        z = sample_noise(*args, **kwargs)
        draws.append(to_torch(z).double())
        return z

    monkeypatch.setattr("lunarlearn.nn.gans.gan.sample_noise", noise)
    tol = 2**-9 if mixed else 1e-11
    for _ in range(3):
        losses = gan.step(real, 3, enable_amp=mixed)
        zd, zg = draws
        draws.clear()
        dl, _ = _reference(loss, disc(x), disc(gen(zd).detach()))
        dl = dl + _torch_penalty(disc, x, "r1", 1.5)
        _sgd(disc, dl)
        _, gl = _reference(loss, disc(x), disc(gen(zg)))
        _sgd(gen, gl)
        assert losses == pytest.approx({"d_loss": dl.item(), "g_loss": gl.item()}, abs=tol, rel=tol)
        for model, twin in [(g, gen), (d, disc)]:
            for p, q in zip(model.parameters(), twin.parameters(), strict=True):
                assert_close_torch(p, q.reshape(p.shape), atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["standard", "r1"])
@pytest.mark.xfail(strict=True, reason="K-1040")
def test_large_penalty_scale(lunar, gpu, monkeypatch, mode):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    amp.STATE.scaler.scale = 65536
    # Small inputs and no bias keep the main weight gradient below 65504.
    # A linear D has the same input gradient at every interpolation point.
    real = Tensor(np.full((8, 1), 0.125))
    generator, critic = Dense(1, bias=False), Dense(1, bias=False)
    g, d = Sequential(generator), Sequential(critic)
    d(g(real))
    generator.W.data.fill(0)
    critic.W.data.fill(0.25)
    gan = GAN(g, d, SGD(0.0), SGD(0.125), loss="wasserstein", mode_gp=mode, gamma_gp=0.25)
    x = to_torch(real)
    w = to_torch(critic.W, requires_grad=True)

    def disc(points):
        return points @ w.T

    dl = -disc(x).mean() + _torch_penalty(disc, x, mode, 0.25)
    dl.backward()
    grads = []
    step = gan.d_opt.step

    def observe(params):
        grads.append(critic.W.grad.copy())
        step(params)

    monkeypatch.setattr(gan.d_opt, "step", observe)
    losses = gan.step(real, 1, enable_amp=True)
    assert np.isfinite(losses["d_loss"])
    assert losses["d_loss"] == pytest.approx(dl.item())
    grad, = grads
    assert_close_torch(grad, w.grad)


@pytest.mark.parametrize("mode", ["standard", "r1"])
def test_batchnorm_discriminator(lunar, mode):
    # BatchNorm mixes samples, so the penalty depends on the mode of D, and its
    # forward pass is the third one that updates the running statistics.
    g, gen = _linear_pair(3, 2)
    norm = BatchNorm1D()
    d = Sequential(Dense(5), norm, Dense(1))
    real = Tensor(np.random.randn(6, 2))
    with backend.no_grad():
        d.eval()
        d(real)
    disc = torch.nn.Sequential(
        torch.nn.Linear(2, 5), torch.nn.BatchNorm1d(5), torch.nn.Linear(5, 1)
    ).double()
    with torch.no_grad():
        for p, q in zip(d.parameters(), disc.parameters(), strict=True):
            q.copy_(to_torch(p).reshape(q.shape))
    gan = GAN(g, d, SGD(0.04), SGD(0.04), loss="wasserstein", mode_gp=mode, gamma_gp=1.5)
    np.random.seed(7)
    rng = np.random.RandomState(7)
    for _ in range(3):
        losses = gan.step(real, 3, enable_amp=False)
        fake = gen(torch.from_numpy(rng.randn(6, 3))).detach()
        dl = -disc(to_torch(real)).mean() + disc(fake).mean()
        points = to_torch(real)
        if mode == "standard":
            eps = torch.from_numpy(rng.uniform(size=(6, 1)))
            points = eps * points + (1 - eps) * fake
        _sgd(disc, dl + _torch_penalty(disc, points, mode, 1.5))
        _sgd(gen, -disc(gen(torch.from_numpy(rng.randn(6, 3)))).mean())
        assert np.isfinite(losses["d_loss"])
    for p, q in zip(d.parameters(), disc.parameters(), strict=True):
        assert_close_torch(p, q.reshape(p.shape), atol=1e-10, rtol=1e-10)
    for name in ("running_mean", "running_var"):
        actual = np.asarray(getattr(norm, name)).ravel()
        np.testing.assert_allclose(actual, getattr(disc[1], name).numpy(), rtol=1e-10, atol=1e-12)


def test_flat_discriminator(lunar):
    # sqrt has an infinite slope at zero, where a dead D would turn all weights into NaN.
    d = Sequential(Dense(4, "relu"), Dense(1))
    real, fake = (Tensor(np.random.randn(5, 2)) for _ in range(2))
    d(real)
    hidden = next(m for m in d.modules() if isinstance(m, Dense))
    hidden.b.data[...] = -100.0
    loss = standard_penalty(d, real, fake, gamma=3.0, enable_amp=False)
    assert loss.item() == pytest.approx(3.0, rel=1e-5)  # gamma * (0 - 1)**2
    loss.backward()
    for p in d.parameters():
        assert p.grad is None or not p.grad.any()


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("mode", ["standard", "r1"])
def test_step_precision(lunar, gpu, monkeypatch, mode, enabled):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    amp.STATE.scaler.scale = 16
    layer = Dense(1)
    g, d = Sequential(Dense(2)), Sequential(layer)
    real = Tensor(np.random.randn(4, 2))
    d(real)
    # The input gradient of a linear D is W, here of norm sqrt(300**2 + 400**2) = 500.
    before = np.array([300.0, 400.0])
    layer.W.data[...] = gpu.asarray(before).reshape(layer.W.shape)
    forward, dtypes = d.forward, []

    def observe(x):
        y = forward(x)
        dtypes.append(y.dtype)
        return y

    monkeypatch.setattr(d, "forward", observe)
    gan = GAN(g, d, SGD(0.0), SGD(0.1), loss="wasserstein", mode_gp=mode, gamma_gp=1.0)
    losses = gan.step(real, 2, enable_amp=enabled)
    # Two passes for the scores, one for the penalty and one in the update of G.
    assert dtypes == [np.float16 if enabled else np.float32] * 4
    # Both penalties exceed 65504, the largest half precision number. The mean
    # scores add at most a few thousand to the loss and a few units to dL/dW.
    if mode == "standard":
        penalty, slope = (500 - 1) ** 2, 2 * (500 - 1) / 500
    else:
        penalty, slope = 500**2 / 2, 1
    assert losses["d_loss"] == pytest.approx(penalty, rel=0.03)
    after = layer.W.data.get().ravel()
    np.testing.assert_allclose(after, before * (1 - 0.1 * slope), rtol=0.01)


def test_missing_second_derivative(lunar):
    # A silent fallback to a constant penalty would train D without it (K-894).
    d = Sequential(Dense(4, "tanh"), Dense(3))
    d(Tensor(np.ones((2, 2))))
    forward = d.forward
    d.forward = lambda x: ops.norm(forward(x), ord=3, axis=1, keepdims=True)
    gan = GAN(Sequential(Dense(2)), d, SGD(), SGD(), loss="wasserstein", gamma_gp=1.0)
    before = [p.data.copy() for p in d.parameters()]
    with pytest.raises(NotImplementedError, match="norm"):
        gan.step(Tensor(np.random.randn(4, 2)), 3, enable_amp=False)
    for p, saved in zip(d.parameters(), before, strict=True):
        np.testing.assert_array_equal(p.data, saved)
