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


def _split_logits(splits):
    if splits == 2:
        return np.array([[0, 1], [1, 0]] * 2, dtype=np.float32)
    return (np.random.default_rng(17).normal(size=(30, 4)) * 3 + 100).astype(np.float32)


def _assert_split_result(result, expected):
    mean, std, scores = result
    assert type(mean) is float and type(std) is float
    assert isinstance(scores, np.ndarray)
    assert scores.dtype == np.float32
    assert scores.shape == (len(expected),)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)
    stats = (expected.mean(), expected.std()) if len(expected) else (0.0, 0.0)
    np.testing.assert_allclose([mean, std], stats, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("kind,method", [
    pytest.param("cupy", "compute"),
    pytest.param("numpy", "compute"),
    pytest.param("cpu_tensor", "compute"),
    pytest.param("gpu_tensor", "compute"),
    pytest.param("cupy", "value"),
    pytest.param("numpy", "value"),
    pytest.param("cpu_tensor", "value"),
    pytest.param("gpu_tensor", "value"),
])
@pytest.mark.parametrize("splits", [2, 3, 10])
def test_split_uses_input_device(lunar, gpu, kind, splits, method):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import InceptionScoreSplit

    data = _split_logits(splits)
    expected = np.array([_inception(chunk) for chunk in np.split(data.astype(np.float64), splits)])
    if splits == 2:
        assert expected.mean() == pytest.approx(1.11733234, rel=1e-6)
        assert expected.std() == 0

    backend.set_dtype("float32")
    if kind in ("numpy", "cpu_tensor"):
        backend.use_gpu(warmup=False)
    if kind.endswith("_tensor"):
        logits = lunar.Tensor(data, device=kind.split("_")[0], requires_grad=True)
    else:
        logits = gpu.asarray(data) if kind == "cupy" else data

    metric = InceptionScoreSplit(splits)
    if method == "compute":
        _assert_split_result(metric.compute(logits), expected)
    else:
        cut = 1 if splits == 2 else 7
        metric.update(logits[:cut])
        metric.update(logits[cut:])
        _assert_split_result(metric.value(), expected)
        assert all(isinstance(batch, np.ndarray) for batch in metric._logits_list)


@pytest.mark.parametrize("active", [
    "cpu",
    pytest.param("gpu", marks=[pytest.mark.gpu]),
])
def test_split_result_types(lunar, active, request):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import InceptionScoreSplit

    if active == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    metric = InceptionScoreSplit(2)
    _assert_split_result(metric.value(), [])
    data = _split_logits(2)
    expected = np.array([_inception(chunk) for chunk in np.split(data.astype(np.float64), 2)])
    logits = backend.xp.asarray(data)
    _assert_split_result(metric.compute(logits), expected)
    metric.update(logits)
    _assert_split_result(metric.value(), expected)
    metric.reset()
    _assert_split_result(metric.value(), [])


@pytest.mark.gpu
@pytest.mark.parametrize("active", ["cpu", "gpu"])
def test_split_mixed_batches(lunar, gpu, active):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import InceptionScoreSplit

    if active == "gpu":
        backend.use_gpu(warmup=False)
    data = _split_logits(3)
    metric = InceptionScoreSplit(3)
    metric.update(gpu.asarray(data[:7]))
    metric.update(data[7:])
    expected = np.array([_inception(chunk) for chunk in np.split(data.astype(np.float64), 3)])
    _assert_split_result(metric.value(), expected)
    assert all(isinstance(batch, np.ndarray) for batch in metric._logits_list)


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


@pytest.mark.parametrize("name", ["SSIM", "FID"])
def test_image_batches(lunar, name):
    from lunarlearn.train.metrics import FID, SSIM

    rng = np.random.default_rng(629)
    for i in range(24):
        cuts = [0, 1, 7, 10, 12][:3 + i % 3]
        if name == "FID":
            metric = FID()
            x, y = rng.normal(size=(cuts[-1], 3)), rng.normal(size=(cuts[-1] + 2, 3))
            a, b = np.cov(x.T), np.cov(y.T)
            expected = np.sum((x.mean(0) - y.mean(0))**2) + np.trace(a + b - 2 * sqrtm(a @ b))
        else:
            metric = SSIM(kernel_size=3, sigma=0.8, eps=1e-14)
            x, y = rng.random((2, cuts[-1], 1, 5, 6))
            expected = _ssim(x, y, 1, 3, 0.8)
        parts = list(zip(np.split(x, cuts[1:-1]), np.split(y, cuts[1:-1]), strict=True))
        assert metric.value() == 0.0
        for order in (parts, parts[::-1]):
            for left, right in order:
                metric.update(lunar.Tensor(left), lunar.Tensor(right))
            assert type(metric.value()) is float
            assert metric.value() == pytest.approx(expected, rel=1e-10, abs=1e-10)
            metric.reset()
            assert metric.value() == 0.0
        assert metric(lunar.Tensor(x), lunar.Tensor(y)) == pytest.approx(expected, rel=1e-10, abs=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["cupy", "numpy", "tensor"])
@pytest.mark.parametrize("channels,scale,size,sigma", [(1, 1, 3, 1.5), (1, 1, 11, 1.5), (3, 255, 5, 0.8)])
def test_ssim_uses_input_device(lunar, gpu, kind, channels, scale, size, sigma):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import SSIM

    if size == 3:
        # K-631 recorded only the shape and score. This ramp and its dimmed
        # copy reproduce that score with the independent SciPy formula.
        x = np.linspace(0.25, 1, 108).reshape(3, 1, 6, 6)
        y = x * 0.4801361948516087
    else:
        rng = np.random.default_rng(631 + size)
        height, width = rng.integers(size, size + 6, size=2)
        x, y = (scale * rng.random((2, 3, channels, height, width))).astype(np.float32)
    metric = SSIM(data_range=scale, kernel_size=size, sigma=sigma, eps=1e-14)
    left, right = x.astype(np.float64), y.astype(np.float64)
    reference = _ssim(left, right, scale, size, sigma)
    if size == 3:
        assert reference == pytest.approx(0.6404315356813268, abs=1e-10)
    expected = pytest.approx(reference, rel=1e-10, abs=1e-10)
    assert metric.compute(left, right) == expected

    if kind == "numpy":
        backend.use_gpu(warmup=False)
    elif kind == "cupy":
        x, y = gpu.asarray(x), gpu.asarray(y)
    else:
        x, y = (lunar.Tensor(a, device="gpu", dtype=a.dtype) for a in (x, y))

    assert metric.compute(x, y) == expected
    assert metric.value() == 0.0
    for part in (slice(1), slice(1, None)):
        metric.update(x[part], y[part])
        total, count = metric._state
        assert type(total) is float and type(count) is int
    assert metric.value() == expected


def test_ssim_variable_sizes(lunar):
    from lunarlearn.train.metrics import SSIM

    rng = np.random.default_rng(44)
    metric = SSIM(kernel_size=3, eps=1e-14)
    sums = count = 0
    for width in (4, 9):
        x, y = rng.random((2, 2, 1, 5, width))
        sums += x.size * _ssim(x, y, 1, 3, 1.5)
        count += x.size
        metric.update(lunar.Tensor(x), lunar.Tensor(y))
    assert metric.value() == pytest.approx(sums / count, abs=1e-10)


def test_fid_k629(lunar):
    from lunarlearn.train.metrics import FID

    metric = FID()
    for n, value in [(2, 0.), (3, 2.)]:
        metric.update(np.tile([0., value], (n, 1)), np.zeros((n, 2)))
    # Squared mean plus sample variance of [0, 0, 2, 2, 2].
    assert metric.value() == pytest.approx(1.2**2 + 1.2, rel=1e-10)


def test_fid_singleton(lunar):
    from lunarlearn.train.metrics import FID

    metric = FID()
    metric.update(np.zeros((2, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError):
        metric.value()
    metric.update(np.zeros((1, 3)), np.ones((1, 3)))
    assert metric.value() == pytest.approx(3)


def test_fid_large_mean(lunar):
    from lunarlearn.train.metrics import FID

    rng = np.random.default_rng(81)
    x = 1e5 + rng.normal(size=(35, 4))
    y = 1e5 + rng.normal(size=(35, 4))
    metric = FID()
    for a, b in zip(np.split(x, 5), np.split(y, 5), strict=True):
        metric.update(a, b)
    assert metric.value() == pytest.approx(metric.compute(x, y), rel=1e-8, abs=0)


@pytest.mark.parametrize("tensor", [False, True])
def test_inception_batches(lunar, device, tensor):
    from lunarlearn.train.metrics import InceptionScore

    rng = np.random.default_rng(630)
    metric = InceptionScore()
    assert metric.value() == 0.0
    for i in range(24):
        logits = rng.normal(size=(13, 4)).astype(device.DTYPE)
        p = np.exp(logits.astype(float) - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        expected = np.exp((p * np.log(p / p.mean(0))).sum() / len(p))
        data = lunar.Tensor(logits) if tensor else device.xp.asarray(logits)
        parts = np.split(np.arange(13), [1, 5, 8][:1 + i % 3])
        for order in (parts, parts[::-1]):
            metric.update(data[order[0]], None)
            for part in order[1:]:
                metric.update(data[part])
            tol = 1e-6 if logits.dtype == np.float32 else 1e-10
            assert type(metric.value()) is float
            assert metric.value() == pytest.approx(expected, rel=tol)
            assert metric.compute(data) == pytest.approx(expected, rel=tol)
            metric.reset()
            assert metric.value() == 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.xfail(strict=True, reason="K-769")
def test_fid_zero_covariance_after_nan(lunar, gpu, dtype):
    from lunarlearn.train.metrics import FID
    from lunarlearn.train.metrics.utils import _matrix_sqrt

    # Keep the default backend on CPU. The covariance selects the eigensolver.
    zero = gpu.zeros((3, 3), dtype=dtype)
    for _ in range(4):
        gpu.linalg.eigh(gpu.full_like(zero, gpu.inf))
        root = _matrix_sqrt(zero)
        assert isinstance(root, gpu.ndarray)
        np.testing.assert_array_equal(root.get(), np.zeros((3, 3)))
    x = gpu.zeros((8, 3), dtype=dtype)
    gpu.linalg.eigh(gpu.full_like(zero, gpu.inf))
    assert FID()(x, x + 1) == pytest.approx(3.0)
