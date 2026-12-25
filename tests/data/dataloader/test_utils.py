"""Channel statistics compared with NumPy in float64, and splits of a dataset by lengths."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader import ArrayDataset, DataLoader, random_split
from lunarlearn.data.dataloader.utils import compute_channel_mean_std

EPS = 1e-8


def _reference(samples, channel_dim=0, eps=EPS):
    """Mean and sqrt(variance + eps) of every channel over the pixels of all samples."""
    pixels = [
        np.moveaxis(np.asarray(x, dtype=np.float64), channel_dim, 0) for x in samples
    ]
    pixels = np.concatenate([x.reshape(len(x), -1) for x in pixels], axis=1)
    return pixels.mean(axis=1), np.sqrt(pixels.var(axis=1) + eps)


def _assert_statistics(actual, expected, dtype=np.float64):
    # The statistics are accumulated in float64, so only the result is rounded to float32.
    rtol = 1e-10 if dtype == np.float64 else 2e-7
    for a, b in zip(actual, expected, strict=True):
        assert type(a) is backend.xp.ndarray and a.dtype == dtype
        a = backend.to_device(a, "cpu")
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=rtol, atol=0)


def _shifted(n=3000, shape=(3, 8, 8), dtype=np.float32):
    """Samples from N(1000, 1). A float32 sum of squares loses their variance."""
    return np.random.RandomState(0).normal(1000, 1, size=(n, *shape)).astype(dtype)


def _images(n=20, shape=(3, 5, 4), dtype=np.float32):
    x = np.random.RandomState(1).uniform(0, 255, size=(n, *shape))
    return x.astype(dtype)


# ----------------------------------------------------------------------
# Channel statistics
# ----------------------------------------------------------------------
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_of_shifted_data(lunar, dtype):
    x = _shifted()
    backend.set_dtype(dtype)
    actual = compute_channel_mean_std(x)
    _assert_statistics(actual, _reference(x), np.dtype(dtype))


@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("channel_dim", [0, 1, -1])
@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_dtypes_and_axes(lunar, dtype, channel_dim):
    x = _images(dtype=dtype)
    before = x.copy()
    actual = compute_channel_mean_std(x, channel_dim=channel_dim)
    _assert_statistics(actual, _reference(x, channel_dim))
    np.testing.assert_array_equal(x, before, strict=True)


@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_of_feature_vectors(lunar):
    x = _shifted(50, (4,), np.float64)
    _assert_statistics(compute_channel_mean_std(x), _reference(x))
    # A single vector has one value per channel and no variance.
    _assert_statistics(compute_channel_mean_std(x[:1]), (x[0], np.full(4, np.sqrt(EPS))))


@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_max_samples(lunar):
    x = _images()
    _assert_statistics(compute_channel_mean_std(x, max_samples=7), _reference(x[:7]))
    _assert_statistics(compute_channel_mean_std(x, max_samples=99), _reference(x))


@pytest.mark.parametrize("structure", ["array", "pair", "dict", "get_x", "list"])
@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_sample_structures(lunar, structure):
    x = _images()
    rows = {
        "array": list(x),
        "pair": [(row, 1) for row in x],
        "dict": [{"label": 1, "x": row} for row in x],
        "get_x": [{"label": 1, "image": row} for row in x],
        "list": [{"x": row.tolist()} for row in x],
    }[structure]
    options = {"get_x": lambda row: row["image"]} if structure == "get_x" else {}
    _assert_statistics(compute_channel_mean_std(rows, **options), _reference(x))


@pytest.mark.xfail(strict=True, reason="K-786")
def test_statistics_of_tensor_samples(lunar):
    x = _images()
    dataset = ArrayDataset(x, np.arange(len(x)), to_tensor=True)
    _assert_statistics(compute_channel_mean_std(dataset), _reference(x))


@pytest.mark.parametrize("channel_dim", [0, -1])
@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_weight_every_pixel(lunar, channel_dim):
    """Images of different sizes: a large image counts more than a small one."""
    rng = np.random.RandomState(2)
    samples = []
    for i, (h, w) in enumerate([(1, 1), (6, 2), (3, 9), (12, 10)]):
        shape = (2, h, w) if channel_dim == 0 else (h, w, 2)
        samples.append(rng.normal(10 * i, 1 + i, size=shape))
    actual = compute_channel_mean_std(samples, channel_dim=channel_dim)
    _assert_statistics(actual, _reference(samples, channel_dim))


@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_skip_images_without_pixels(lunar):
    x = _images(4)
    samples = [np.empty((3, 0, 4)), *x]
    _assert_statistics(compute_channel_mean_std(samples), _reference(x))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("shape", [(3, 4, 4), (3,)], ids=["image", "vector"])
@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_reject_nonfinite_values(lunar, value, shape):
    x = _images(5, shape)
    x[3].reshape(-1)[1] = value
    with pytest.raises(ValueError):
        compute_channel_mean_std(x)


@pytest.mark.xfail(strict=True, reason="K-744")
def test_statistics_reject_empty_data(lunar):
    x = _images(3)
    for data, options in ((x[:0], {}), (x, {"max_samples": 0}), ([np.empty((3, 0, 4))], {})):
        with pytest.raises(ValueError):
            compute_channel_mean_std(data, **options)


def test_statistics_reject_wrong_shapes(lunar):
    x = _images(3)
    for channel_dim in (3, -4):
        with pytest.raises(ValueError, match="channel_dim"):
            compute_channel_mean_std(x, channel_dim=channel_dim)
    with pytest.raises(ValueError):
        compute_channel_mean_std([x[0], x[1][:2]])
    with pytest.raises(ValueError):
        compute_channel_mean_std([1.0, 2.0])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "source",
    [
        pytest.param("numpy", marks=pytest.mark.xfail(strict=True, reason="K-744")),
        pytest.param("cupy", marks=pytest.mark.xfail(strict=True, reason="K-744")),
        pytest.param("tensor", marks=pytest.mark.xfail(strict=True, reason="K-786")),
    ],
)
@pytest.mark.parametrize("channel_dim", [0, -1])
def test_gpu_statistics(lunar, gpu, source, channel_dim):
    x = _shifted(300)
    backend.use_gpu()
    backend.set_dtype("float32")
    samples = list(x)
    if source == "cupy":
        samples = [gpu.asarray(row) for row in x]
    elif source == "tensor":
        samples = [Tensor(gpu.asarray(row)) for row in x]
    actual = compute_channel_mean_std(samples, channel_dim=channel_dim)
    _assert_statistics(actual, _reference(x, channel_dim), np.float32)


# ----------------------------------------------------------------------
# Normalization in DataLoader
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "dtype, provided",
    [
        pytest.param("float32", False, marks=pytest.mark.xfail(strict=True, reason="K-744")),
        ("float32", True),
        pytest.param("float64", False, marks=pytest.mark.xfail(strict=True, reason="K-744")),
        pytest.param("float64", True, marks=pytest.mark.xfail(strict=True, reason="K-744")),
    ],
)
def test_loader_normalization_dtype(lunar, dtype, provided):
    x = _shifted(400, (3, 4, 4), np.float64)
    backend.set_dtype(dtype)
    mean, std = _reference(x)
    options = {"mean": mean, "std": std} if provided else {}
    loader = DataLoader(
        ArrayDataset(x, np.arange(len(x))),
        batch_size=100,
        shuffle=False,
        normalize=True,
        to_tensor=False,
        **options,
    )
    batches = [batch for batch, _ in loader]
    assert all(batch.dtype == dtype for batch in batches)
    expected = (x - mean[:, None, None]) / (std[:, None, None] + EPS)
    # In float32 the values near 1000 are rounded by up to 3e-5, one part in 2**25.
    atol = 1e-9 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(np.concatenate(batches), expected, rtol=0, atol=atol)


# ----------------------------------------------------------------------
# random_split
# ----------------------------------------------------------------------
@pytest.mark.parametrize("lengths", [[10], [7, 3], [5, 0, 5], [np.int64(4), 3, 3]], ids=str)
def test_random_split_lengths(lunar, lengths):
    parts = random_split(range(10), lengths, random_state=1)
    assert [len(part) for part in parts] == lengths
    drawn = [part[i] for part in parts for i in range(len(part))]
    assert sorted(drawn) == list(range(10))
    assert drawn != sorted(drawn)


@pytest.mark.parametrize(
    "lengths",
    [
        [7, 2],
        [12],
        [],
        pytest.param([12, -2], marks=pytest.mark.xfail(strict=True, reason="K-785")),
        pytest.param([5.5, 4.5], marks=pytest.mark.xfail(strict=True, reason="K-785")),
    ],
    ids=str,
)
def test_random_split_rejects_lengths(lunar, lengths):
    with pytest.raises(ValueError, match="lengths"):
        random_split(range(10), lengths, random_state=1)


@pytest.mark.xfail(strict=True, reason="K-785")
def test_random_split_accepts_an_iterator(lunar):
    parts = random_split(range(10), iter([6, 4]), random_state=1)
    assert [len(part) for part in parts] == [6, 4]
