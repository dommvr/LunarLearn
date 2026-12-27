"""Alternating GAN updates, moving averages and sampling."""

import weakref

import numpy as np
import pytest
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import lunarlearn
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN, sample_noise
from lunarlearn.nn.layers import BatchNorm1D, Dense, Dropout, LeakyReLU, Reshape
from lunarlearn.nn.layers.spectralnorm import SpectralNorm
from lunarlearn.nn.optim.optimizers import SGD, Adam
from lunarlearn.train.callbacks.model_ema import ModelEMA
from tests.helpers import assert_close_torch, to_torch
from tests.nn.gans.test_ganloss import _MODES, _reference
from tests.train.models.zoo_checks import assert_same_state


@pytest.mark.parametrize(
    "distribution,truncation",
    [
        ("normal", 0.3),
        ("uniform", 1),
        ("truncated_normal", 0.5),
        ("truncated_normal", 1),
    ],
)
@pytest.mark.parametrize("dtype", [None, np.float32])
def test_noise(lunar, distribution, truncation, dtype):
    rng = np.random.RandomState(12)
    shape = (1, 17)
    ref = (
        rng.uniform(-1, 1, shape)
        if distribution == "uniform"
        else rng.standard_normal(shape)
    )
    ref = ref.astype(dtype or np.float64)
    if distribution == "truncated_normal" and truncation < 1:
        ref = ref.clip(-truncation, truncation) * truncation
    np.random.seed(12)
    z = sample_noise(*shape, truncation, distribution, dtype)
    assert not z.requires_grad and z.dtype == ref.dtype
    np.testing.assert_array_equal(z.data, ref)


def test_unknown_distribution(lunar):
    with pytest.raises(ValueError, match="distribution"):
        sample_noise(1, 2, distribution="laplace")


def _linear_pair(inputs, outputs):
    layer = Dense(outputs)
    model = Sequential(layer)
    model(Tensor(np.zeros((1, inputs))))
    ref = torch.nn.Linear(inputs, outputs).double()
    with torch.no_grad():
        ref.weight.copy_(to_torch(layer.W))
        ref.bias.copy_(to_torch(layer.b).flatten())
    return model, ref


def _sgd(model, loss):
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= 0.04 * p.grad


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("d_steps", [1, 3])
def test_alternating_sgd(lunar, monkeypatch, mode, d_steps):
    g, gen = _linear_pair(3, 2)
    d, disc = _linear_pair(2, 1)
    gan = GAN(g, d, SGD(0.04), SGD(0.04), loss=mode, gamma_gp=0, use_ema=False)
    real = Tensor(np.random.randn(5, 2))
    draws = []

    def noise(batch_size, z_dim, truncation, distribution):
        assert (batch_size, z_dim, truncation, distribution) == (
            5,
            3,
            0.7,
            "truncated_normal",
        )
        z = sample_noise(batch_size, z_dim, truncation, distribution)
        draws.append(to_torch(z))
        return z

    monkeypatch.setattr("lunarlearn.nn.gans.gan.sample_noise", noise)
    step = gan.d_opt.step
    snapshots = []

    def step_d(params):
        assert all(p.grad is None or not p.grad.any() for p in g.parameters())
        step(params)
        snapshots.append([p.data.copy() for p in d.parameters()])

    monkeypatch.setattr(gan.d_opt, "step", step_d)
    for _ in range(5):
        g.zero_grad()
        losses = gan.step(real, 3, d_steps, "truncated_normal", 0.7, enable_amp=False)
        assert len(draws) == d_steps + 1
        for p, saved in zip(d.parameters(), snapshots[-1], strict=True):
            np.testing.assert_array_equal(p.data, saved)
        for z in draws[:-1]:
            dl, _ = _reference(mode, disc(to_torch(real)), disc(gen(z).detach()))
            _sgd(disc, dl)
        _, gl = _reference(mode, disc(to_torch(real)), disc(gen(draws[-1])))
        _sgd(gen, gl)
        draws.clear()
        assert losses == pytest.approx(
            {"d_loss": dl.item(), "g_loss": gl.item()}, abs=1e-11, rel=1e-11
        )
        for model, twin in [(g, gen), (d, disc)]:
            for p, q in zip(model.parameters(), twin.parameters(), strict=True):
                assert_close_torch(p, q.reshape(p.shape), atol=1e-11, rtol=1e-11)


def test_discriminator_samples(lunar, monkeypatch):
    norm = BatchNorm1D()
    g = Sequential(norm, Dense(2))
    gan = GAN(g, Sequential(Dense(1)), SGD(), SGD(), gamma_gp=0, use_ema=False)
    calls = []
    forward = g.forward

    def observe(z):
        y = forward(z)
        calls.append(
            (z.data.copy(), backend.is_grad_enabled(), y.requires_grad, weakref.ref(y))
        )
        return y

    monkeypatch.setattr(g, "forward", observe)
    gan.step(Tensor(np.ones((5, 2))), 3, d_steps=3)
    mean, var = 0, 1
    for z, *_ in calls:
        mean = 0.9 * mean + 0.1 * z.mean(0)
        var = 0.9 * var + 0.1 * z.var(0, ddof=1)
    np.testing.assert_allclose(norm.running_mean.ravel(), mean)
    np.testing.assert_allclose(norm.running_var.ravel(), var)
    assert [(enabled, grad) for _, enabled, grad, _ in calls] == [
        (False, False)
    ] * 3 + [(True, True)]
    assert all(ref() is None for *_, ref in calls)


# K-948 also affects the return to training after averaging.
def test_lazy_ema(lunar, monkeypatch):
    g = Sequential(Dense(2))
    gan = GAN(g, Sequential(Dense(1)), SGD(0.1), SGD(), gamma_gp=0, ema_decay=0.5)
    assert gan.G_ema is None
    ref = torch.nn.Linear(3, 2).double()
    avg = AveragedModel(ref, multi_avg_fn=get_ema_multi_avg_fn(0.5))
    real = Tensor(np.random.randn(5, 2))
    for _ in range(6):
        gan.step(real, 3)
        assert isinstance(gan.G_ema, ModelEMA)
        with torch.no_grad():
            for p, q in zip(g.parameters(), ref.parameters(), strict=True):
                q.copy_(to_torch(p).reshape(q.shape))
        avg.update_parameters(ref)
    z = sample_noise(7, 3)
    monkeypatch.setattr(
        "lunarlearn.nn.gans.gan.sample_noise", lambda *args, **kwargs: z
    )
    assert not torch.allclose(avg(to_torch(z)), ref(to_torch(z)))
    for use_ema, target in [(True, avg), (False, ref)]:
        y = gan.generate(7, 3, use_ema=use_ema)
        assert not y.requires_grad and g.training
        assert_close_torch(y, target(to_torch(z)), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "training",
    [True, False],
)
def test_generate(lunar, training):
    g = Sequential(BatchNorm1D(), Dense(2))
    gan = GAN(g, Sequential(Dense(1)), SGD(), SGD(), use_ema=False, gamma_gp=0)
    g.train() if training else g.eval()
    np.random.seed(81)
    y = gan.generate(use_ema=False)
    assert y.shape == (64, 2) and not y.requires_grad
    assert all(m.training == training for m in g.modules()) and g.training == training
    g.eval()
    np.random.seed(81)
    np.testing.assert_array_equal(y.data, g(sample_noise(64, 128)).data)




_K952 = pytest.mark.xfail(strict=True, reason="K-952")


@pytest.mark.parametrize(
    "truncation,options,drawn",
    [
        (1.0, {}, "normal"),
        pytest.param(0.5, {}, "truncated_normal", marks=_K952),
        pytest.param(0.5, {"distribution": "normal"}, "truncated_normal", marks=_K952),
        pytest.param(
            0.5, {"distribution": "truncated_normal"}, "truncated_normal", marks=_K952
        ),
        pytest.param(0.5, {"distribution": "uniform"}, "uniform", marks=_K952),
    ],
)
def test_generate_noise(lunar, truncation, options, drawn):
    g = Sequential(BatchNorm1D(), Dense(2))
    gan = GAN(g, Sequential(Dense(1)), SGD(), SGD(), use_ema=False)
    g(Tensor(np.random.randn(6, 3)))
    np.random.seed(82)
    y = gan.generate(9, 3, truncation, False, **options)
    g.eval()
    np.random.seed(82)
    np.testing.assert_array_equal(y.data, g(sample_noise(9, 3, truncation, drawn)).data)


@pytest.mark.xfail(strict=True, reason="K-952")
def test_generate_unknown_noise(lunar):
    gan = _mode_dependent()
    gan.step(Tensor(np.random.randn(6, 2)), 3)
    with pytest.raises(ValueError, match="distribution"):
        gan.generate(5, 3, distribution="laplace")
    assert all(m.training for m in gan.G.modules())


def test_image_conversion(lunar):
    layer = Dense(6)
    g = Sequential(layer, Reshape(-1, 2, 1, 3))
    g(Tensor([[1.0]]))
    layer.W.data.fill(0)
    layer.b.data[...] = np.array([-2, -1, 0, 0.5, 1, 2]).reshape(layer.b.shape)
    gan = GAN(g, Sequential(Dense(1)), SGD(), SGD(), use_ema=False, gamma_gp=0)
    img = gan.generate(1, 1, to_img=True)
    assert img.dtype == np.uint8 and not img.requires_grad
    np.testing.assert_array_equal(img.data, [[[[0, 191], [0, 255], [127, 255]]]])


# ------------------------------------------------------------------
# Layers that behave differently in training and evaluation
# ------------------------------------------------------------------


def _mode_dependent():
    """Build networks with BatchNorm, Dropout and SpectralNorm in both roles."""
    g = Sequential(
        Dense(8, bias=False), BatchNorm1D(), Dropout(0.7), SpectralNorm(Dense(2))
    )
    d = Sequential(
        SpectralNorm(Dense(8)),
        BatchNorm1D(),
        LeakyReLU(alpha=0.2),
        Dropout(0.7),
        SpectralNorm(Dense(1)),
    )
    return GAN(g, d, Adam(0.01, beta1=0.5), Adam(0.01, beta1=0.5), ema_decay=0.8)


def test_step_uses_training_mode(lunar, monkeypatch):
    gan = _mode_dependent()
    gan.G.eval()
    gan.D.eval()
    calls = []

    def observe(name, net):
        forward = net.forward

        def wrapped(x):
            calls.append((name, {m.training for m in net.modules()}))
            return forward(x)

        monkeypatch.setattr(net, "forward", wrapped)

    observe("G", gan.G)
    observe("D", gan.D)
    gan.step(Tensor(np.random.randn(6, 2)), 3, d_steps=2)
    assert [name for name, _ in calls] == list("DGDDGDGD")
    assert all(modes == {True} for _, modes in calls)
    assert all(m.training for net in (gan.G, gan.D) for m in net.modules())


@pytest.mark.parametrize("fails", [False, True])
def test_generate_leaves_training_state(lunar, monkeypatch, fails):
    gan = _mode_dependent()
    for _ in range(3):
        gan.step(Tensor(np.random.randn(6, 2)), 3)
    # A frozen BatchNorm in evaluation mode must not return to training.
    norm = next(m for m in gan.G.modules() if isinstance(m, BatchNorm1D))
    norm.eval()
    modes = [m.training for m in gan.G.modules()]
    assert set(modes) == {True, False}
    before = gan.G.state_dict()
    forward = gan.G.forward

    def observe(z):
        assert not any(m.training for m in gan.G.modules())
        y = forward(z)
        if fails:
            raise RuntimeError("generator failed")
        return y

    monkeypatch.setattr(gan.G, "forward", observe)
    if fails:
        with pytest.raises(RuntimeError, match="generator failed"):
            gan.generate(5, 3)
    else:
        gan.generate(5, 3)
    assert [m.training for m in gan.G.modules()] == modes
    assert_same_state(gan.G.state_dict(), before)


def test_options_of_step_and_average(lunar):
    gan = GAN(Sequential(Dense(2)), Sequential(Dense(1)), SGD(), SGD(), use_ema=False)
    real = Tensor(np.ones((4, 2)))
    with pytest.raises(ValueError, match="d_steps"):
        gan.step(real, 3, d_steps=0)
    gan.step(real, 3)
    assert gan.G_ema is None


@pytest.mark.xfail(strict=True, reason="K-954")
def test_step_without_gradients(lunar, monkeypatch):
    gan = _mode_dependent()
    real = Tensor(np.random.randn(6, 2))
    gan.step(real, 3)
    # The rejected call must not even switch the networks to training mode.
    gan.G.eval()
    gan.D.eval()
    parts = (gan.G, gan.D, gan.G_ema)
    before = [part.state_dict() for part in parts]
    calls = []
    for net in (gan.G, gan.D):
        monkeypatch.setattr(net, "forward", calls.append)
    with backend.no_grad(), pytest.raises(RuntimeError, match="no_grad"):
        gan.step(real, 3)
    assert not calls
    assert not any(m.training for net in (gan.G, gan.D) for m in net.modules())
    for part, state in zip(parts, before, strict=True):
        assert_same_state(part.state_dict(), state)


def test_resume(lunar, tmp_path):
    """A run restored from files continues bitwise like an uninterrupted one."""
    data = [Tensor(x) for x in np.random.randn(6, 8, 2)]
    gan = _mode_dependent()
    for real in data[:3]:
        gan.step(real, 3)
    states = {
        "g": gan.G.state_dict(),
        "d": gan.D.state_dict(),
        "g_opt": gan.g_opt.state_dict(gan.G),
        "d_opt": gan.d_opt.state_dict(gan.D),
        "ema": gan.G_ema.state_dict(),
    }
    for name, state in states.items():
        lunarlearn.save(state, tmp_path / name)

    def finish(gan):
        np.random.seed(6)
        losses = [gan.step(real, 3) for real in data[3:]]
        return losses, gan.generate(5, 3).data

    losses, samples = finish(gan)
    twin = _mode_dependent()
    # Optimizer buffers need existing weights, so run lazy networks once.
    twin.D(twin.G(Tensor(np.ones((2, 3)))))
    saved = {name: lunarlearn.load(tmp_path / name) for name in states}
    twin.G.load_state_dict(saved["g"])
    twin.D.load_state_dict(saved["d"])
    twin.g_opt.load_state_dict(saved["g_opt"], twin.G)
    twin.d_opt.load_state_dict(saved["d_opt"], twin.D)
    twin.G_ema = ModelEMA()
    twin.G_ema.load_state_dict(saved["ema"])
    twin_losses, twin_samples = finish(twin)
    assert twin_losses == losses
    np.testing.assert_array_equal(twin_samples, samples)
    for net, other in [(twin.G, gan.G), (twin.D, gan.D), (twin.G_ema, gan.G_ema)]:
        assert_same_state(net.state_dict(), other.state_dict())
