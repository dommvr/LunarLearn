"""Input gradient penalties for discriminator training and measurement."""

import numpy as np
import pytest
import torch

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.core.tensor import checkpoint
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN, GANLoss, gradient_penalty, r1_penalty, standard_penalty
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.regularizers import Activity
from tests.helpers import assert_close_torch, to_torch
from tests.nn.gans.test_gan import _linear_pair, _sgd


def _gan(**kwargs):
    return GAN(Sequential(Dense(2)), Sequential(Dense(1)), SGD(), SGD(), **kwargs)


def test_default_gamma(lunar):
    assert _gan().gamma_gp == 0.0


@pytest.mark.parametrize("loss", ["vanilla", "hinge", "lsgan"])
@pytest.mark.xfail(strict=True, reason="D-292")
def test_non_wasserstein_penalty(lunar, loss):
    with pytest.raises(ValueError, match="wasserstein") as error:
        _gan(loss=loss, gamma_gp=2, mode_gp="standard")
    assert "standard" in str(error.value) and loss in str(error.value)


def _score(x):
    flat = x.reshape(x.shape[0], -1)
    return 3 * flat[:, :1] - 4 * flat[:, -1:]


def _penalty(mode, dispatch, real, fake, enable_amp=False):
    kwargs = dict(gamma=3.0, enable_amp=enable_amp)
    if dispatch:
        return gradient_penalty(
            _score, real, fake if mode == "standard" else None, mode=mode, **kwargs
        )
    if mode == "standard":
        return standard_penalty(_score, real, fake, **kwargs)
    return r1_penalty(_score, real, **kwargs)


@pytest.mark.parametrize("dispatch", [False, True])
@pytest.mark.parametrize("mode", ["standard", "r1"])
@pytest.mark.parametrize("precision", [
    "cpu", pytest.param("gpu", marks=pytest.mark.gpu), pytest.param("amp", marks=pytest.mark.gpu),
])
def test_weight_gradient(lunar, request, monkeypatch, mode, dispatch, precision):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    mixed = precision == "amp"
    if precision != "cpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
        backend.set_mixed_precision(mixed)
    if mixed:
        amp.STATE.scaler.scale = 16
    xp = backend.xp
    real, fake = (Tensor(np.random.randn(5, 1, 2, 2), requires_grad=True) for _ in range(2))
    hidden, out = Dense(6, "tanh"), Dense(1)
    hidden.activity_regularizer = Activity(0.1, mode="l2")

    def disc(x):
        flat = x.reshape(5, 4)
        h = checkpoint(hidden, flat) if dispatch else hidden(flat)
        return out(h)

    with backend.no_grad():
        disc(real)
    hidden.pop_activity_penalties()
    params = [hidden.W, hidden.b, out.W, out.b]
    w, b, v, c = [to_torch(p, requires_grad=True) for p in params]
    points = to_torch(real)
    if mode == "standard":
        xp.random.seed(42)
        eps = to_torch(xp.random.uniform(0, 1, (5, 1, 1, 1)).astype(backend.DTYPE))
        points = eps * points + (1 - eps) * to_torch(fake)
    ref = _torch_penalty(
        lambda x: torch.tanh(x.flatten(1) @ w.T + b.flatten()) @ v.T + c.flatten(),
        points, mode, 0.75,
    )
    ref.backward()

    xp.random.seed(42)
    if dispatch:
        loss = gradient_penalty(disc, real, fake, gamma=0.75, mode=mode, enable_amp=mixed)
    elif mode == "standard":
        loss = standard_penalty(disc, real, fake, gamma=0.75, enable_amp=mixed)
    else:
        loss = r1_penalty(disc, real, gamma=0.75, enable_amp=mixed)
    assert loss.requires_grad and loss.shape == () and loss.dtype == backend.DTYPE
    assert not hidden.pop_activity_penalties()
    assert all(p.grad is None for p in params)
    # Allow cancellation in half-precision matrix products (unit roundoff 2**-11).
    tol = dict(atol=2**-9, rtol=4e-3) if mixed else {}
    assert_close_torch(loss, ref, **tol)
    loss.backward()
    for p, q in zip(params[:3], (w, b, v), strict=True):
        assert_close_torch(p.grad, q.grad, **tol)
    assert c.grad is None and (out.b.grad is None or not out.b.grad.any())
    assert real.grad is None and fake.grad is None


def _torch_penalty(disc, points, mode, gamma):
    x = points.detach().requires_grad_()
    grad, = torch.autograd.grad(disc(x).sum(), x, create_graph=True)
    norm = grad.flatten(1).norm(dim=1)
    if mode == "standard":
        return gamma * (norm - 1).square().mean()
    return gamma / 2 * norm.square().mean()


@pytest.mark.parametrize("mode", ["standard", "r1"])
def test_penalized_steps(lunar, mode):
    g, gen = _linear_pair(3, 2)
    d = Sequential(Dense(5, "tanh"), Dense(1))
    real = Tensor(np.random.randn(5, 2))
    d(real)
    disc = torch.nn.Sequential(torch.nn.Linear(2, 5), torch.nn.Tanh(), torch.nn.Linear(5, 1)).double()
    with torch.no_grad():
        for p, q in zip(d.parameters(), disc.parameters(), strict=True):
            q.copy_(to_torch(p).reshape(q.shape))
    gan = GAN(g, d, SGD(0.04), SGD(0.04), loss="wasserstein", mode_gp=mode, gamma_gp=1.5)
    np.random.seed(7)
    rng = np.random.RandomState(7)
    for _ in range(4):
        losses = gan.step(real, 3, d_steps=2, enable_amp=False)
        for _ in range(2):
            fake = gen(torch.from_numpy(rng.randn(5, 3))).detach()
            points = to_torch(real)
            if mode == "standard":
                eps = torch.from_numpy(rng.uniform(size=(5, 1)))
                points = eps * points + (1 - eps) * fake
            dl = disc(fake).mean() - disc(to_torch(real)).mean()
            dl = dl + _torch_penalty(disc, points, mode, 1.5)
            _sgd(disc, dl)
        gl = -disc(gen(torch.from_numpy(rng.randn(5, 3)))).mean()
        _sgd(gen, gl)
        assert losses == pytest.approx({"d_loss": dl.item(), "g_loss": gl.item()}, abs=1e-10, rel=1e-10)
        for model, twin in [(g, gen), (d, disc)]:
            for p, q in zip(model.parameters(), twin.parameters(), strict=True):
                assert_close_torch(p, q.reshape(p.shape), atol=1e-10, rtol=1e-10)


def _measure(mode, dispatch, shape, enable_amp):
    xp = backend.xp
    data = xp.arange(np.prod(shape), dtype=backend.DTYPE).reshape(shape)
    real = Tensor(data, requires_grad=dispatch)
    fake = Tensor(-data, requires_grad=not dispatch)
    with backend.no_grad():
        result = _penalty(mode, dispatch, real, fake, enable_amp)
        assert not backend.is_grad_enabled()
    # The per-sample gradient has norm sqrt(3**2 + 4**2) = 5.
    expected = 3 * (5 - 1) ** 2 if mode == "standard" else 3 * 25 / 2
    assert result.shape == () and not result.requires_grad
    assert result.item() == pytest.approx(expected)
    for x, before, flag in [(real, data, dispatch), (fake, -data, not dispatch)]:
        xp.testing.assert_array_equal(x.data, before)
        assert x.requires_grad == flag and x.grad is None


@pytest.mark.parametrize("dispatch", [False, True])
# After fixing the rank of epsilon, K-950 also blocks standard GP in 2D.
@pytest.mark.parametrize(
    "mode,shape",
    [
        ("standard", (3, 2)),
        ("r1", (3, 2)),
        ("standard", (3, 2, 2, 3)),
        ("r1", (3, 2, 2, 3)),
    ],
)
def test_measurement(lunar, mode, dispatch, shape):
    _measure(mode, dispatch, shape, False)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["r1", "standard"])
# K-255 is hidden until input gradients are available under no_grad.
def test_penalty_scale(lunar, gpu, monkeypatch, mode):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    amp.STATE.scaler.scale = 16
    for enabled in (True, False):
        _measure(mode, True, (3, 1, 2, 2), enabled)
        assert not amp.STATE.loss_scaled and amp.STATE.scaler.scale == 16


@pytest.mark.parametrize("mode", ["standard", "r1"])
def test_nonlinear_measurement(lunar, mode):
    # With a curved D the value depends on the points x_i, unlike in _score.
    disc = Sequential(Dense(6, "tanh"), Dense(1))
    real, fake = (Tensor(np.random.randn(8, 3)) for _ in range(2))
    disc(real).mean().backward()
    weights = [torch.from_numpy(p.data.copy()) for p in disc.parameters()]
    grads = [p.grad.copy() for p in disc.parameters()]
    np.random.seed(4)
    with backend.no_grad():
        value = gradient_penalty(disc, real, fake, gamma=3.0, mode=mode).item()
    # A measurement before the optimizer step must not change the update.
    for p, grad in zip(disc.parameters(), grads, strict=True):
        np.testing.assert_array_equal(p.grad, grad)

    points = real.data
    if mode == "standard":
        np.random.seed(4)
        eps = np.random.uniform(0, 1, (8, 1))
        points = eps * real.data + (1 - eps) * fake.data
    x = torch.from_numpy(points.copy()).requires_grad_()
    w1, b1, w2, b2 = weights
    scores = torch.tanh(x @ w1.T + b1.reshape(1, -1)) @ w2.T + b2.reshape(1, -1)
    norm = torch.autograd.grad(scores.sum(), x)[0].norm(dim=1)
    ref = 3 * (norm - 1).square().mean() if mode == "standard" else 1.5 * norm.square().mean()
    assert value == pytest.approx(ref.item(), rel=1e-9)


@pytest.mark.parametrize("mode", ["standard", "r1"])
def test_measurement_with_activity_penalty(lunar, mode):
    hidden = Dense(6, "tanh")
    hidden.activity_regularizer = Activity(0.5, mode="l2")
    disc = Sequential(hidden, Dense(1))
    real, fake = (Tensor(np.random.randn(8, 3)) for _ in range(2))

    def run(measure):
        disc.zero_grad()
        loss = disc(real).mean()
        if measure:
            with backend.no_grad():
                gradient_penalty(disc, real, fake, mode=mode)
        # The measurement is not a part of the loss, so it leaves no penalty.
        (penalty,) = disc.pop_activity_penalties()
        loss = loss + penalty
        loss.backward()
        return [loss.data.copy(), *(p.grad.copy() for p in disc.parameters())]

    for value, expected in zip(run(True), run(False), strict=True):
        np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("dispatch", [False, True])
def test_missing_fake(lunar, dispatch):
    x = Tensor(np.ones((3, 2)))
    with backend.no_grad(), pytest.raises(ValueError, match="fake"):
        _penalty("standard", dispatch, x, None)
    with pytest.raises(ValueError, match="fake"):
        _penalty("standard", dispatch, x, None)


@pytest.mark.parametrize("changed", ["gamma_gp", "mode_gp", "loss"])
@pytest.mark.xfail(strict=True, reason="D-292")
def test_penalty_enabled_later(lunar, changed):
    if changed == "gamma_gp":
        gan = _gan(mode_gp="standard")
        gan.gamma_gp = 10.0
    elif changed == "mode_gp":
        gan = _gan(mode_gp="r1", gamma_gp=10.0)
        gan.mode_gp = "standard"
    else:
        gan = _gan(mode_gp="standard", gamma_gp=10.0, loss="wasserstein")
        gan.loss = GANLoss("vanilla")
    with pytest.raises(ValueError, match="wasserstein") as error:
        gan.step(Tensor(np.ones((4, 2))), 3)
    assert "standard" in str(error.value) and "vanilla" in str(error.value)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"mode_gp": "r2"}, "mode_gp"),
        ({"gamma_gp": -1.0}, "gamma_gp"),
        ({"gamma_gp": float("nan")}, "gamma_gp"),
        ({"ema_decay": 1.0}, "decay"),
    ],
)
def test_bad_options(lunar, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _gan(**kwargs)


def test_unknown_penalty_mode(lunar):
    with backend.no_grad(), pytest.raises(ValueError, match="mode"):
        gradient_penalty(_score, Tensor(np.ones((3, 2))), mode="r2")


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["r1", "standard"])
def test_penalty_precision(lunar, gpu, monkeypatch, mode):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    dtypes = []

    def score(x):
        y = x * 400.0
        dtypes.append(y.dtype)
        return y

    x = Tensor(gpu.ones((3, 1), dtype="float32"))
    expected = 399.0**2 if mode == "standard" else 400.0**2 / 2
    for enabled in (True, False):
        with backend.no_grad():
            value = gradient_penalty(
                score, x, x, gamma=1.0, mode=mode, enable_amp=enabled
            )
        # 400**2 exceeds 65504, the largest half precision number.
        assert value.item() == pytest.approx(expected)
    assert dtypes == [np.float16, np.float32]
