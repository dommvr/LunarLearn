"""Independent references for image similarity and generative metrics."""

import numpy as np
import pytest
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
from scipy.special import rel_entr, softmax


@pytest.mark.parametrize("dim", [2, 8, 32])
def test_fid(lunar, dim):
    from lunarlearn.train.metrics import FID

    rng = np.random.default_rng(128)
    x = rng.normal(size=(64, dim))
    y = rng.normal(size=(71, dim)) * np.linspace(0.3, 2, dim) + 0.25
    a, b = np.cov(x.T), np.cov(y.T)
    distance = np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)) ** 2
    expected = distance + np.trace(a + b - 2 * sqrtm(a @ b))
    assert FID()(lunar.Tensor(x), lunar.Tensor(y)) == pytest.approx(expected, rel=1e-10)


def test_fid_constant(lunar):
    from lunarlearn.train.metrics import FID

    # Both covariances vanish. Adding epsilon before sqrt biases even this distance.
    x = np.zeros((3, 2))
    assert FID(eps=1e-8)(lunar.Tensor(x), lunar.Tensor(x + 1)) == pytest.approx(2, abs=1e-10)


def _inception(logits):
    conditional = softmax(logits, axis=1)
    marginal = conditional.mean(axis=0)
    return np.exp(rel_entr(conditional, marginal).sum(axis=1).mean())


@pytest.mark.parametrize("splits", [
    None,
    pytest.param(3),
    pytest.param(10),
])
def test_inception(lunar, splits):
    from lunarlearn.train.metrics import InceptionScore, InceptionScoreSplit

    logits = np.random.default_rng(17).normal(size=(30, 4)) * 3 + 100
    if splits is None:
        assert InceptionScore(eps=1e-14)(lunar.Tensor(logits)) == pytest.approx(_inception(logits), rel=1e-10)
        return
    metric = InceptionScoreSplit(num_splits=splits, eps=1e-14)
    expected = np.array([_inception(chunk) for chunk in np.split(logits, splits)])
    direct = metric(lunar.Tensor(logits))
    assert metric.value()[2].size == 0
    for part in (logits[:7], logits[7:]):
        metric.update(lunar.Tensor(part))
    for mean, std, scores in (direct, metric.value()):
        np.testing.assert_allclose(scores, expected, rtol=1e-6)
        np.testing.assert_allclose([mean, std], [expected.mean(), expected.std()], rtol=1e-6)
    metric.reset()
    assert metric.value()[2].size == 0


def _ssim(x, y, scale, size, sigma):
    # Wang et al. (2004), population moments. Same-size convolution with zero padding.
    def blur(a):
        return gaussian_filter(a, sigma, radius=size // 2, axes=(-2, -1), mode="constant")

    mx, my = blur(x), blur(y)
    cov = blur(x * y) - mx * my
    variance_sum = blur(x**2 + y**2) - mx**2 - my**2
    c1, c2 = (0.01 * scale) ** 2, (0.03 * scale) ** 2
    luminance = (2 * mx * my + c1) / (mx**2 + my**2 + c1)
    return np.mean(luminance * (2 * cov + c2) / (variance_sum + c2))


@pytest.mark.parametrize("channels,scale,size,sigma", [(1, 1, 11, 1.5), (3, 255, 5, 0.8)])
@pytest.mark.parametrize("case", ["same", "noise", "shift"])
def test_ssim(lunar, channels, scale, size, sigma, case):
    from lunarlearn.train.metrics import SSIM

    rng = np.random.default_rng(91)
    x = scale * rng.random((2, channels, 13, 17))
    if case == "noise":
        y = np.clip(x + rng.normal(0, scale / 10, x.shape), 0, scale)
    elif case == "shift":
        y = np.roll(x, 1, axis=-1)
    else:
        y = x.copy()
    expected = 1 if case == "same" else _ssim(x, y, scale, size, sigma)
    metric = SSIM() if channels == 1 else SSIM(data_range=scale, kernel_size=size, sigma=sigma, eps=1e-14)
    assert metric(lunar.Tensor(x), lunar.Tensor(y)) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("name,shape", [("FID", (1, 3)), ("FID", (2, 3, 4)), ("InceptionScoreSplit", (9, 3))])
def test_invalid_activations(lunar, name, shape):
    from lunarlearn.train import metrics

    x = lunar.Tensor(np.ones(shape))
    args = (x, x) if name == "FID" else (x,)
    with pytest.raises(ValueError):
        getattr(metrics, name)()(*args)


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(lunar, request):
    from lunarlearn.core.backend import backend

    if request.param == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    return backend


# Review F4.6N-C: with more features than samples both covariances are singular and
# roundoff leaves eigenvalues just below zero, so the square roots must clip them.
@pytest.mark.parametrize("samples,dim", [(3, 8), (5, 16), (10, 32)])
def test_fid_rank_deficient(lunar, device, samples, dim):
    from lunarlearn.train.metrics import FID

    rng = np.random.default_rng(samples * dim)
    x = rng.normal(size=(samples, dim)).astype(device.DTYPE)
    y = (rng.normal(size=(samples + 2, dim)) * rng.uniform(0.2, 3, dim) + 0.3).astype(device.DTYPE)
    a, b = np.cov(x.T.astype(float)), np.cov(y.T.astype(float))
    distance = np.sum((x.mean(axis=0, dtype=float) - y.mean(axis=0, dtype=float)) ** 2)
    expected = distance + np.trace(a + b) - 2 * np.trace(sqrtm(a @ b)).real
    result = FID()(device.xp.asarray(x), lunar.Tensor(y))
    # Zero eigenvalues of a @ b carry roundoff of about 1e-16, and their square roots
    # about 1e-8. Both scipy and the eigenvalue route agree with a 50-digit mpmath
    # reference to about 1e-8 relative here.
    assert np.isfinite(result)
    assert result == pytest.approx(expected, rel=1e-6)
