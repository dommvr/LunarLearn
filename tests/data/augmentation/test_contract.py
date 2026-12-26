"""One table for the common contract of the transforms of series, table rows, tokens and text."""

import inspect
from typing import NamedTuple

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data import augmentation
from lunarlearn.data.augmentation import tabular_mixup_batch, timeseries_mixup_batch
from tests.data.augmentation.checks import assert_image
from tests.data.dataloader.checks import host, int64

POINTS, FEATURES = 40, 12


# ===========================
# Arrays: series, rows, token numbers
# ===========================
class Case(NamedTuple):
    """Arguments with a visible effect, and the ones that switch the transform off."""

    kind: str
    on: dict
    off: dict = {"p": 0}
    keeps_dtype: bool = False  # only moves values, so it does not convert them


CASES = {
    "Jitter": Case("series", {"std": 0.3, "p": 1}),
    "Scaling": Case("series", {"sigma": 0.3, "p": 1}),
    "TimeShift": Case("series", {"max_shift": 7, "p": 1}, keeps_dtype=True),
    "WindowSlicing": Case("series", {"min_frac": 0.5, "p": 1}),
    "Permutation": Case("series", {"n_segments": 8, "p": 1}, keeps_dtype=True),
    "TimeMask": Case("series", {"max_frac": 0.4, "p": 1}),
    "TimeWarp": Case("series", {"sigma": 0.5, "p": 1}),
    "MagnitudeWarp": Case("series", {"sigma": 0.5, "p": 1}),
    "FrequencyDropout": Case("series", {"drop_frac": 0.2, "p": 1}),
    "GaussianJitter": Case(
        "row",
        {"sigma": 0.5, "feature_std": np.arange(1, FEATURES + 1) / 4, "p": 1},
        {"feature_std": 1.0, "p": 0},
    ),
    "FeatureScalingJitter": Case("row", {"sigma": 0.5, "p": 1}),
    "QuantizationNoise": Case("row", {"step": 0.3, "p": 1}, {"step": 0.3, "p": 0}),
    "FeatureDropout": Case("row", {"p_feat": 0.5, "p": 1}),
    "RandomImputationNoise": Case(
        "row",
        {"impute_values": np.arange(FEATURES), "noise_sigma": 0.5, "p": 1},
        {"impute_values": 0.0, "p": 0},
    ),
    "TokenDropoutIds": Case("ids", {"p": 0.4, "keep_ids": [1, 2]}),
    "SpanMaskingIds": Case("ids", {"p": 0.4, "keep_ids": [1, 2]}),
}
SERIES = [name for name, case in CASES.items() if case.kind == "series"]
WITH_P = [name for name, case in CASES.items() if case.kind != "ids"]
FIXED = {"QuantizationNoise"}  # nothing to draw

# The other public names have their own tests, in the table of texts or in the file of the family.
TEXT_CASES = {
    "SynonymReplacement": ({"n": 2}, {"n": 0}),
    "RandomDeletion": ({"p": 0.5}, {"p": 0}),
    "WordDropout": ({"p": 0.5}, {"p": 0}),
    "RandomSwap": ({"n": 2}, {"n": 0}),
    "RandomInsertion": ({"n": 2}, {"n": 0}),
    "CharTypos": ({"p_char": 0.3}, {"p_char": 0}),
    "RandomCharDeleteInsert": ({"p_delete": 0.2, "p_insert": 0.2}, {"p_delete": 0, "p_insert": 0}),
    "RandomCasing": ({"p": 0.3}, {"p": 0}),
    "PunctWhitespaceNoise": ({"p_space": 0.4, "p_punct": 0.2}, {"p_space": 0, "p_punct": 0}),
}
OTHERS = {
    "timeseries_mixup_batch", "tabular_mixup_batch", "bootstrap_resample", "smote_resample",
    "borderline_smote_resample", "adasyn_resample", "CategorySwapWithinClass",
    "rare_category_sample_weights", "rare_category_resample", "BackTranslation", "Paraphrase",
    "TextAugmentViaTokenizer",
}


def _samples(kind, dtype):
    """Return the inputs of a kind. A row has the missing value 0 in two features."""
    rng = np.random.default_rng(1)
    if kind == "ids":
        return [rng.integers(1, 30, 50).astype(dtype)]
    shapes = [(POINTS,), (3, POINTS)] if kind == "series" else [(FEATURES,)]
    arrays = [rng.normal(0, 4, shape) for shape in shapes]
    arrays = [np.round(a) if np.issubdtype(dtype, np.integer) else a for a in arrays]
    if kind == "row":
        arrays[0][[2, 5]] = 0
    return [a.astype(dtype) for a in arrays]


def _make(name, on=True, **options):
    case = CASES[name]
    return getattr(augmentation, name)(**{**(case.on if on else case.off), **options})


def _run(name, x, *, on=True, seed=3):
    transform = _make(name, on)
    backend.set_seed(seed)
    return transform(x)


def _dtype(name, dtype):
    """Return the dtype of the result for an input of the given dtype."""
    case = CASES[name]
    if case.kind == "ids":
        return np.dtype(np.int64)
    return np.dtype(dtype if case.keeps_dtype else backend.DTYPE)


DTYPES = [
    pytest.param(name, dtype, id=f"{name}-{np.dtype(dtype).name}")
    for name, case in CASES.items()
    for dtype in ((np.int64, np.int32) if case.kind == "ids" else (np.float32, np.float64, np.int64))
]


def test_tables_have_every_public_name():
    public = {
        name for name in augmentation.__all__
        if inspect.getmodule(getattr(augmentation, name)).__name__.rsplit(".", 1)[1]
        in ("time", "tabular", "text")
    }
    assert public == set(CASES) | set(TEXT_CASES) | OTHERS


@pytest.mark.parametrize(("name", "dtype"), DTYPES)
def test_result_and_input(device, name, dtype):
    """Every dtype gives the result of the same values in the dtype of the result."""
    for original in _samples(CASES[name].kind, dtype):
        x = backend.xp.asarray(original)
        out = _run(name, x)
        np.testing.assert_array_equal(host(x), original)
        assert x.dtype == dtype
        assert backend.device_of(out) == device
        assert out.shape == original.shape
        assert out.dtype == _dtype(name, dtype)
        expected = _run(name, backend.xp.asarray(original, dtype=_dtype(name, dtype)))
        np.testing.assert_allclose(host(out), host(expected), rtol=0, atol=2e-5)


@pytest.mark.parametrize(("name", "dtype"), DTYPES)
def test_undrawn_transform_only_converts(device, name, dtype):
    """The dtype does not depend on the draw, so all samples of a batch have the same one."""
    for original in _samples(CASES[name].kind, dtype):
        out = _run(name, backend.xp.asarray(original), on=False)
        assert backend.device_of(out) == device
        assert out.dtype == _dtype(name, dtype)
        np.testing.assert_allclose(host(out), original, rtol=1e-6)


@pytest.mark.parametrize("name", [n for n in WITH_P if not CASES[n].keeps_dtype
                                  and n != "FrequencyDropout"])
def test_dtype_argument(lunar, name):
    for original in _samples(CASES[name].kind, np.float64):
        for on in (True, False):
            assert _make(name, on, dtype=np.float32)(original).dtype == np.float32


@pytest.mark.parametrize("name", CASES)
def test_p_0_never_changes_the_sample(lunar, draws, name):
    """Also not for the smallest number that rand() can return, which is 0."""
    draws(0)
    for x in _samples(CASES[name].kind, np.int64 if CASES[name].kind == "ids" else np.float64):
        np.testing.assert_array_equal(_make(name, p=0)(x), x)


@pytest.mark.parametrize("name", WITH_P)
def test_p_is_the_probability_of_the_change(lunar, draws, name):
    """With 0.25 drawn, p = 0.2 must leave the sample and p = 0.3 must change it."""
    draws(0.25)
    for x in _samples(CASES[name].kind, np.float64):
        np.testing.assert_array_equal(_make(name, p=0.2)(x), x)
        assert not np.allclose(_make(name, p=0.3)(x), x, atol=1e-3)


@pytest.mark.parametrize("name", CASES)
def test_set_seed_repeats_the_result(device, name):
    for original in _samples(CASES[name].kind, np.int64 if CASES[name].kind == "ids" else np.float32):
        x = backend.xp.asarray(original)
        first = host(_run(name, x))
        np.testing.assert_array_equal(first, host(_run(name, x)))
        others = [host(_run(name, x, seed=seed)) for seed in range(4, 8)]
        assert any(not np.array_equal(first, other) for other in others) == (name not in FIXED)


@pytest.mark.gpu
@pytest.mark.parametrize("name", CASES)
def test_same_values_on_both_devices(lunar, gpu, name):
    """The random numbers are drawn on the host, so a seed gives one result on CPU and GPU."""
    backend.set_dtype("float32")
    for x in _samples(CASES[name].kind, np.int64 if CASES[name].kind == "ids" else np.float32):
        for seed in range(3):
            backend.use_cpu()
            expected = _run(name, x, seed=seed)
            backend.use_gpu(warmup=False)
            actual = _run(name, gpu.asarray(x), seed=seed)
            assert backend.device_of(actual) == "gpu" and actual.dtype == expected.dtype
            np.testing.assert_allclose(host(actual), expected, rtol=0, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("active", ["cpu", "gpu"])
@pytest.mark.parametrize("name", CASES)
def test_result_stays_on_the_device_of_the_input(lunar, gpu, name, active):
    """
    The active device is the other one, and it was active also when the transform was made.

    The transform is then used with the first device active, so its statistics must not
    depend on the place where it was made either.
    """
    backend.set_dtype("float32")
    place, module = ("cpu", np) if active == "gpu" else ("gpu", gpu)
    dtype = np.int64 if CASES[name].kind == "ids" else np.float32
    for original in _samples(CASES[name].kind, dtype):
        backend.use_cpu()
        expected = [_run(name, original, on=on) for on in (True, False)]
        if active == "gpu":
            backend.use_gpu(warmup=False)
        transforms = [_make(name, on) for on in (True, False)]
        x = module.asarray(original)
        for _ in range(2):
            for transform, reference in zip(transforms, expected, strict=True):
                backend.set_seed(3)
                out = transform(x)
                assert backend.device_of(out) == place and out.dtype == dtype
                np.testing.assert_allclose(host(out), reference, rtol=0, atol=1e-4)
            backend.use_gpu(warmup=False) if place == "gpu" else backend.use_cpu()


@pytest.mark.parametrize("name", [
    "Jitter", "Scaling", "MagnitudeWarp", "GaussianJitter", "FeatureScalingJitter",
    "QuantizationNoise", "RandomImputationNoise",
])
def test_nan_stays_in_its_place(lunar, name):
    for x in _samples(CASES[name].kind, np.float64):
        x[..., 7] = np.nan
        np.testing.assert_array_equal(np.isnan(_run(name, x)), np.isnan(x))


@pytest.mark.parametrize("name", SERIES)
def test_nan_does_not_reach_other_channels(device, name):
    x = _samples("series", np.float32)[1]
    x[1, 7] = np.nan
    for seed in range(3):
        out = host(_run(name, backend.xp.asarray(x), seed=seed))
        assert np.isfinite(out[[0, 2]]).all()
        if name in ("TimeShift", "Permutation"):
            assert np.isnan(out[1]).sum() == 1


@pytest.mark.parametrize("name", SERIES)
def test_short_series(device, name):
    for points in (1, 2, 3, 4):
        for shape in ((points,), (2, points)):
            x = np.random.default_rng(2).normal(size=shape).astype(np.float32)
            out = host(_run(name, backend.xp.asarray(x)))
            assert out.shape == shape and np.isfinite(out).all()


@pytest.mark.parametrize("name", CASES)
def test_other_shapes_are_rejected(lunar, name):
    """The transforms take one sample. A batch would get one draw, or lose whole samples."""
    ids = CASES[name].kind == "ids"
    shape = (2, 3, 8) if CASES[name].kind == "series" else (4, FEATURES)
    transform = _make(name, **({"keep_ids": None} if ids else {}))
    with pytest.raises(ValueError, match="shape"):
        transform(np.ones(shape, dtype=np.int64 if ids else np.float64))


# ===========================
# Text
# ===========================
TEXTS = [
    "It isn't a bad day: the small, fast (really) dog paid $3.14 for \"state-of-the-art\" toys.",
    "Good  idea?\n\n\tHelp  me , please ;-) ...\n",
    "  leading and trailing  ",
    "one", "", " ", "\n", "?!",
]


@pytest.mark.parametrize("name", TEXT_CASES)
def test_text_transform_without_a_change(lunar, name):
    transform = getattr(augmentation, name)(**TEXT_CASES[name][1])
    for text in TEXTS:
        assert transform(text) == text


@pytest.mark.parametrize("name", TEXT_CASES)
def test_text_transform_follows_set_seed(lunar, name):
    transform = getattr(augmentation, name)(**TEXT_CASES[name][0])

    def run(seed):
        backend.set_seed(seed)
        return transform(TEXTS[0])

    results = [run(seed) for seed in range(6)]
    assert all(isinstance(text, str) for text in results)
    assert results == [run(seed) for seed in range(6)]
    assert len(set(results)) > 1 and any(text != TEXTS[0] for text in results)


@pytest.mark.gpu
@pytest.mark.parametrize("name", TEXT_CASES)
def test_text_transform_on_both_devices(lunar, gpu, name):
    transform, results = getattr(augmentation, name)(**TEXT_CASES[name][0]), []
    for activate in (backend.use_cpu, backend.use_gpu):
        activate()
        backend.set_seed(11)
        results.append([transform(TEXTS[0]) for _ in range(5)])
    assert results[0] == results[1]


@pytest.mark.parametrize("name", TEXT_CASES)
def test_text_transform_of_short_texts(lunar, name):
    transform = getattr(augmentation, name)(**TEXT_CASES[name][0])
    for text in TEXTS[1:]:
        for _ in range(5):
            assert isinstance(transform(text), str)


# ===========================
# Mixup of series and of table rows
# ===========================
MIXES = {"timeseries": timeseries_mixup_batch, "tabular": tabular_mixup_batch}
N, K = 6, 4
CLASSES = int64([0, 3, 1, 3, 2, 0])
SOFT = np.random.default_rng(5).dirichlet(np.ones(K), N)


def _marked():
    """Feature or point i of sample i is 1, so row i of a mix shows the shares of its sources."""
    return np.eye(N)


def _check_weights(weights):
    """Return lambda after checking W = lambda * I + (1 - lambda) * P for a permutation P."""
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-5)
    own = np.diag(weights)
    lam = own.min()  # a sample mixed with itself has 1 on the diagonal
    assert np.all(np.isclose(own, lam, atol=1e-5) | np.isclose(own, 1, atol=1e-5))
    others = weights - np.diag(own)
    assert np.all((np.abs(others) < 1e-5).sum(axis=1) >= N - 1)
    return lam


@pytest.mark.parametrize("labels", ["one_hot", "soft"])
@pytest.mark.parametrize("name", MIXES)
def test_mixup_of_data_and_labels(device, name, labels):
    x, y = _marked(), np.eye(K)[CLASSES] if labels == "one_hot" else SOFT
    lams = []
    for seed in range(12):
        backend.set_seed(seed)
        active = [backend.xp.asarray(a, dtype=backend.DTYPE) for a in (x, y)]
        x2, y2 = MIXES[name](*active, alpha=1.0)
        weights = host(x2)
        lams.append(_check_weights(weights))
        assert_image(x2, weights, device=device)
        assert_image(y2, weights @ y, device=device, atol=1e-5)
        for a, original in zip(active, (x, y), strict=True):
            np.testing.assert_array_equal(host(a), original.astype(backend.DTYPE))
    assert np.std(lams) > 0.1


def test_mixup_of_series_with_channels(lunar):
    x = np.random.default_rng(6).random((N, 3, 8))
    backend.set_seed(1)
    weights = timeseries_mixup_batch(_marked(), SOFT, alpha=1.0)[0]
    backend.set_seed(1)
    assert_image(timeseries_mixup_batch(x, SOFT, alpha=1.0)[0], np.einsum("ij,jct->ict", weights, x))


@pytest.mark.parametrize("name", MIXES)
def test_mixup_lambda_has_the_beta_distribution(lunar, name):
    alpha, lams = 0.4, []
    for _ in range(500):
        own = np.diag(MIXES[name](_marked(), SOFT, alpha=alpha)[0])
        # All samples have the same lambda. Without a moved sample it cannot be read.
        moved = own[own < 1]
        lams += [moved[0]] if moved.size else []
    # Beta(a, a) has the mean 1/2 and the variance 1 / (4 (2a + 1)).
    std = 0.5 / np.sqrt(2 * alpha + 1)
    assert abs(np.mean(lams) - 0.5) <= 5 * std / np.sqrt(len(lams))
    assert abs(np.std(lams) - std) <= 0.05


@pytest.mark.parametrize("dtype", [np.int64, np.uint8])
@pytest.mark.parametrize("name", MIXES)
def test_mixup_with_class_numbers(device, name, dtype):
    """Classes 0 and 3 must not become a number near 1 or 2."""
    x = backend.xp.asarray(_marked(), dtype=backend.DTYPE)
    for labels in (CLASSES, np.eye(K)[CLASSES]):
        y = backend.xp.asarray(labels, dtype=dtype)
        with pytest.raises(ValueError, match="num_classes"):
            MIXES[name](x, y, alpha=1.0)
        backend.set_seed(2)
        x2, y2 = MIXES[name](x, y, alpha=1.0, num_classes=K)
        assert_image(y2, host(x2) @ np.eye(K)[CLASSES], device=device, atol=1e-5)
        np.testing.assert_allclose(host(y2).sum(axis=1), 1, atol=1e-6)


@pytest.mark.parametrize("name", MIXES)
def test_mixup_rejects_wrong_labels(lunar, name):
    for label in (-1, K):
        y = CLASSES.copy()
        y[2] = label
        with pytest.raises(ValueError, match=f"got {label}"):
            MIXES[name](_marked(), y, num_classes=K)
    for y in (SOFT, np.linspace(0, 1, N)):
        with pytest.raises(ValueError, match="num_classes=5"):
            MIXES[name](_marked(), y, num_classes=K + 1)


@pytest.mark.parametrize("name", MIXES)
def test_mixup_of_regression_targets(device, name):
    """Floating-point targets have a meaningful mean, so they need no classes."""
    x = backend.xp.asarray(_marked(), dtype=backend.DTYPE)
    for y in (np.linspace(-3, 4, N), np.linspace(-3, 4, N)[:, None]):
        x2, y2 = MIXES[name](x, backend.xp.asarray(y, dtype=backend.DTYPE), alpha=1.0)
        assert_image(y2, host(x2) @ y, device=device, atol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint8])
@pytest.mark.parametrize("name", MIXES)
def test_mixup_gives_the_backend_dtype(device, name, dtype):
    """Integers are values like any other: only images divide uint8 by 255."""
    x = np.random.default_rng(6).integers(0, 9, (N, 5)).astype(dtype)
    for alpha in (1.0, 0):
        backend.set_seed(4)
        x2, y2 = MIXES[name](backend.xp.asarray(x), backend.xp.asarray(SOFT), alpha=alpha)
        backend.set_seed(4)
        marks = backend.xp.asarray(_marked(), dtype=backend.DTYPE)
        weights = host(MIXES[name](marks, marks, alpha=alpha)[0])
        assert_image(x2, weights @ x, device=device, atol=1e-5)
        assert_image(y2, weights @ SOFT, device=device, atol=1e-5)


@pytest.mark.parametrize("name", MIXES)
def test_mixup_alpha(lunar, name):
    x = _marked()
    x[2, 4] = np.nan
    for _ in range(5):  # one permutation could leave the sample in its place
        x2, y2 = MIXES[name](x, SOFT, alpha=0)
        np.testing.assert_array_equal(x2, x)
        np.testing.assert_array_equal(y2, SOFT)
    with pytest.raises(ValueError, match="alpha"):
        MIXES[name](_marked(), SOFT, alpha=-0.5)
    with pytest.raises(ValueError, match="num_classes"):
        MIXES[name](_marked(), CLASSES, alpha=0)


@pytest.mark.parametrize("name", MIXES)
def test_mixup_keeps_tensors_and_arrays(device, name):
    arrays = [backend.xp.asarray(a, dtype=backend.DTYPE) for a in (_marked(), SOFT)]
    for tensor_x, tensor_y in ((True, True), (True, False), (False, True)):
        x, y = arrays
        x = Tensor(x, requires_grad=False) if tensor_x else x
        y = Tensor(y, requires_grad=False) if tensor_y else y
        backend.set_seed(1)
        x2, y2 = MIXES[name](x, y)
        for out, tensor in ((x2, tensor_x), (y2, tensor_y)):
            assert isinstance(out, Tensor) == tensor
            assert not tensor or (out.device == device and not out.requires_grad)
        backend.set_seed(1)
        for out, expected in zip((x2, y2), MIXES[name](*arrays), strict=True):
            np.testing.assert_array_equal(host(out), host(expected))


@pytest.mark.gpu
@pytest.mark.parametrize("name", MIXES)
def test_mixup_has_the_same_values_on_both_devices(lunar, gpu, name):
    backend.set_dtype("float32")
    x, y = _marked().astype(np.float32), SOFT.astype(np.float32)
    backend.set_seed(9)
    expected = MIXES[name](x, y, alpha=1.0)
    # The device of the inputs decides, not the active one.
    for active, module, place in (
        (backend.use_gpu, gpu, "gpu"), (backend.use_gpu, np, "cpu"), (backend.use_cpu, gpu, "gpu"),
    ):
        active()
        backend.set_seed(9)
        actual = MIXES[name](module.asarray(x), module.asarray(y), alpha=1.0)
        for a, b in zip(actual, expected, strict=True):
            assert_image(a, b, device=place)
