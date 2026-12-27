"""Second derivatives are deferred to F8. Measurements need only first derivatives."""

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN, gradient_penalty, r1_penalty, standard_penalty
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.optim.optimizers import SGD


def _gan(**kwargs):
    return GAN(Sequential(Dense(2)), Sequential(Dense(1)), SGD(), SGD(), **kwargs)


@pytest.mark.xfail(strict=True, reason="K-894")
def test_default_gamma(lunar):
    assert _gan().gamma_gp == 0.0


@pytest.mark.parametrize("loss", ["vanilla", "wasserstein"])
@pytest.mark.parametrize("mode", ["standard", "r1"])
@pytest.mark.xfail(strict=True, reason="K-894")
def test_no_penalty_training(lunar, mode, loss):
    with pytest.raises(NotImplementedError, match=r"(?s)(?=.*SpectralNorm)(?=.*F8)"):
        _gan(loss=loss, gamma_gp=2, mode_gp=mode)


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
@pytest.mark.xfail(strict=True, reason="K-894")
def test_no_silent_penalty(lunar, mode, dispatch):
    x = Tensor(np.ones((3, 1, 2, 2)))
    with pytest.raises(NotImplementedError, match=r"(?s)(?=.*SpectralNorm)(?=.*F8)"):
        _penalty(mode, dispatch, x, -x)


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
        pytest.param(
            "standard", (3, 2), marks=pytest.mark.xfail(strict=True, reason="K-895")
        ),
        pytest.param(
            "r1", (3, 2), marks=pytest.mark.xfail(strict=True, reason="K-950")
        ),
        pytest.param(
            "standard",
            (3, 2, 2, 3),
            marks=pytest.mark.xfail(strict=True, reason="K-950"),
        ),
        pytest.param(
            "r1", (3, 2, 2, 3), marks=pytest.mark.xfail(strict=True, reason="K-950")
        ),
    ],
)
def test_measurement(lunar, mode, dispatch, shape):
    _measure(mode, dispatch, shape, False)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["r1", "standard"])
@pytest.mark.xfail(strict=True, reason="K-950")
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
