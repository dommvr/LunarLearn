"""Transforms of table rows, resampling and synthetic samples of rare classes."""

from collections import Counter

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation import (
    CategorySwapWithinClass,
    FeatureDropout,
    FeatureScalingJitter,
    GaussianJitter,
    QuantizationNoise,
    RandomImputationNoise,
    adasyn_resample,
    bootstrap_resample,
    borderline_smote_resample,
    rare_category_resample,
    rare_category_sample_weights,
    smote_resample,
    tabular_mixup_batch,
)
from tests.data.augmentation.checks import assert_image
from tests.data.dataloader.checks import host, int64


# ===========================
# Rows: noise, rounding, missing values
# ===========================
STD = np.array([0.0, 0.5, 2.0, 10.0])
REPEATS = 2000  # features with the same deviation in one row


def _wide_row(seed=0):
    """Return a row of 4 * REPEATS features, and noise can be measured in each quarter."""
    return np.random.default_rng(seed).normal(0, 5, 4 * REPEATS)


def test_gaussian_jitter(lunar):
    x, sigma = _wide_row(), 0.1
    noise = GaussianJitter(sigma, np.repeat(STD, REPEATS), p=1)(x) - x
    noise = noise.reshape(4, REPEATS)
    # Five standard errors: std / sqrt(n) for the mean and std / sqrt(2n) for the deviation.
    assert np.all(np.abs(noise.mean(axis=1)) <= 5 * sigma * STD / np.sqrt(REPEATS) + 1e-8)
    np.testing.assert_allclose(
        noise.std(axis=1), sigma * STD, rtol=5 / np.sqrt(2 * REPEATS), atol=1e-8
    )
    # One number is the deviation of every feature.
    noise = GaussianJitter(sigma, 2.0, p=1)(x) - x
    assert abs(noise.std() - 0.2) <= 5 * 0.2 / np.sqrt(2 * x.size)


@pytest.mark.parametrize("cls", [GaussianJitter, QuantizationNoise])
def test_statistics_are_required(lunar, cls):
    """One row has no deviation. Computed from it, it is 0, and the transform does nothing."""
    with pytest.raises(ValueError, match="feature_std"):
        cls()


@pytest.mark.parametrize("make", [
    lambda values: GaussianJitter(feature_std=values, p=1),
    lambda values: QuantizationNoise(feature_std=values, p=1),
    lambda values: QuantizationNoise(step=values, p=1),
    lambda values: RandomImputationNoise(values, p=1),
], ids=["GaussianJitter", "Quantization-std", "Quantization-step", "Imputation"])
def test_statistics_of_other_features(lunar, make):
    """Three deviations must not turn a row with one feature into three features."""
    for features in (1, 4):
        with pytest.raises(ValueError, match="(?i)feature"):
            make([1.0, 2.0, 3.0])(np.zeros(features))


def test_feature_scaling(lunar):
    x, sigma = _wide_row(), 0.2
    factors = FeatureScalingJitter(sigma, p=1)(x) / x
    assert abs(factors.mean() - 1) <= 5 * sigma / np.sqrt(x.size)
    assert abs(factors.std() - sigma) <= 5 * sigma / np.sqrt(2 * x.size)


@pytest.mark.parametrize(("options", "step"), [
    ({"step": 0.25}, 0.25),
    ({"step": [0.1, 1, 3]}, [0.1, 1, 3]),
    ({"q": 0.5, "feature_std": [0.2, 2, 6]}, [0.1, 1, 3]),
    ({"q": 0.5, "feature_std": 3.0}, 1.5),
    ({"step": [0.1, 1, 3], "feature_std": [9, 9, 9]}, [0.1, 1, 3]),
], ids=["step", "steps", "std", "one_std", "step_wins"])
def test_quantization(device, options, step):
    """Each value moves to the closest multiple of the step of its feature."""
    transform = QuantizationNoise(**options, p=1)
    for x in np.random.default_rng(0).normal(0, 9, (20, 3)):
        out = transform(backend.xp.asarray(x, dtype=backend.DTYPE))
        candidates = np.floor(x / step)[:, None] * np.reshape(step, (-1, 1))
        candidates = candidates + [0, 1] * np.reshape(step, (-1, 1))  # (3, 2)
        closest = np.abs(candidates - x[:, None]).argmin(axis=1)
        assert_image(out, candidates[range(3), closest], device=device)


def test_quantization_of_a_constant_feature(lunar):
    """The deviation 0 gives no grid, so the value stays."""
    out = QuantizationNoise(feature_std=[0, 1], q=1, p=1)(np.array([0.3, 0.7]))
    np.testing.assert_allclose(out, [0.3, 1], atol=1e-7)


@pytest.mark.parametrize("value", [0.0, -1.5, np.nan])
def test_feature_dropout(lunar, value):
    x, share = _wide_row(), 0.3
    out = FeatureDropout(share, value, p=1)(x)
    changed = out != x
    np.testing.assert_array_equal(out[changed], value)
    # Five standard deviations of a share p of n features.
    assert abs(changed.mean() - share) <= 5 * np.sqrt(share * (1 - share) / x.size)


@pytest.mark.parametrize("missing", [0.0, -999.0, np.nan])
def test_imputation_noise(lunar, missing):
    """Missing values become the imputed value of their feature with noise, others stay."""
    x, impute, sigma = _wide_row(), _wide_row(1), 0.3
    chosen = np.random.default_rng(2).random(x.size) < 0.5
    x[chosen] = missing
    out = RandomImputationNoise(impute, sigma, missing, p=1)(x)
    np.testing.assert_array_equal(out[~chosen], x[~chosen])
    noise = (out - impute)[chosen]
    assert abs(noise.mean()) <= 5 * sigma / np.sqrt(noise.size)
    assert abs(noise.std() - sigma) <= 5 * sigma / np.sqrt(2 * noise.size)
    constant = RandomImputationNoise(7.0, 0, missing, p=1)(x)
    np.testing.assert_array_equal(constant, np.where(chosen, 7, x))
    complete = np.arange(1.0, 5.0)
    np.testing.assert_array_equal(RandomImputationNoise(7.0, p=1)(complete), complete)


# ===========================
# Bootstrap and rare categories
# ===========================
def _numbered_rows(n=200):
    """Return rows that contain their own number, and labels computed from it."""
    x = np.stack([np.arange(n), 0.5 * np.arange(n)], axis=1)
    return x, 3 * np.arange(n)


def test_bootstrap(device):
    x, y = _numbered_rows()
    active = backend.xp.asarray(x, dtype=np.float32), backend.xp.asarray(y)
    x2, y2 = bootstrap_resample(*active)
    assert backend.device_of(x2) == backend.device_of(y2) == device
    assert (x2.dtype, y2.dtype) == (np.float32, y.dtype)
    x2, y2 = host(x2), host(y2)
    assert x2.shape == x.shape and y2.shape == y.shape
    np.testing.assert_array_equal(y2, 3 * x2[:, 0])
    np.testing.assert_array_equal(x2, x[x2[:, 0].astype(int)])
    # Drawn with replacement, about 1 - 1/e = 63% of the rows appear.
    assert 0.5 < len(np.unique(y2)) / 200 < 0.76
    assert bootstrap_resample(active[0], n_samples=7).shape == (7, 2)
    assert [len(a) for a in bootstrap_resample(*active, n_samples=300)] == [300, 300]


def test_bootstrap_takes_every_row_equally_often(lunar):
    x, y = _numbered_rows(5)
    counts = np.bincount(bootstrap_resample(x, y, n_samples=5000)[1] // 3)
    assert len(counts) == 5
    assert np.all(np.abs(counts / 5000 - 0.2) <= 5 * np.sqrt(0.2 * 0.8 / 5000))


CATEGORIES = np.array([
    [0, 7, 2], [0, 7, 1], [0, 3, 1], [1, 7, 1], [0, 7, 1], [-4, 3, 1], [1, 7, 1], [0, 7, 1],
])


def _expected_weights(columns, power):
    counts = {c: Counter(CATEGORIES[:, c].tolist()) for c in columns}
    return np.array([
        np.mean([1 / counts[c][int(row[c])] ** power for c in columns]) for row in CATEGORIES
    ])


@pytest.mark.parametrize("power", [1.0, 0.5, 2.0, 0.0])
@pytest.mark.parametrize("columns", [[0], [1, 2], [0, 1, 2]], ids=str)
def test_rare_category_weights(device, columns, power):
    """The weight of a row is the mean of 1 / count^power of its categories."""
    weights = rare_category_sample_weights(backend.xp.asarray(CATEGORIES), columns, power=power)
    assert_image(weights, _expected_weights(columns, power), device=device, atol=1e-5)
    np.testing.assert_array_equal(
        host(rare_category_sample_weights(backend.xp.asarray(CATEGORIES), [])), np.ones(8)
    )


def test_rare_category_resample(device):
    y, n = np.arange(8), 4000
    x, active_y = backend.xp.asarray(CATEGORIES), backend.xp.asarray(y)
    x2, y2 = rare_category_resample(x, active_y, cat_idx=[0, 1], n_samples=n, power=1.5)
    assert backend.device_of(x2) == backend.device_of(y2) == device
    assert x2.dtype == CATEGORIES.dtype and x2.shape == (n, 3)
    x2, y2 = host(x2), host(y2)
    np.testing.assert_array_equal(x2, CATEGORIES[y2])
    expected = _expected_weights([0, 1], 1.5)
    expected /= expected.sum()
    shares = np.bincount(y2, minlength=8) / n
    assert np.all(np.abs(shares - expected) <= 5 * np.sqrt(expected * (1 - expected) / n))
    # Without columns every row has the same chance.
    y2 = host(rare_category_resample(x, active_y, n_samples=n)[1])
    assert np.all(np.abs(np.bincount(y2) / n - 1 / 8) <= 5 * np.sqrt(7 / 64 / n))
    assert rare_category_resample(x, cat_idx=[0]).shape == CATEGORIES.shape


# ===========================
# Categories swapped within a class
# ===========================
REFERENCE = np.stack([np.arange(9.0), 10 + np.arange(9.0), 20 + np.arange(9.0)], axis=1)
REFERENCE_Y = int64([0, 1, 0, 1, 0, 1, 0, 1, 5])


def _swap(p_row=1, p_cat=1, columns=(0, 2)):
    return CategorySwapWithinClass(REFERENCE, REFERENCE_Y, columns, p_row=p_row, p_cat=p_cat)


def test_category_swap(device):
    transform = CategorySwapWithinClass(
        backend.xp.asarray(REFERENCE), backend.xp.asarray(REFERENCE_Y), [0, 2], p_row=1, p_cat=1
    )
    x = backend.xp.asarray([-1, -2, -3], dtype=np.float32)
    donors = set()
    for _ in range(80):
        out, y = transform((x, 1))
        assert backend.device_of(out) == device and out.dtype == np.float32 and y == 1
        out = host(out)
        # Both categories come from one row of the class 1, and the other column stays.
        assert out[1] == -2 and out[2] == 20 + out[0]
        donors.add(int(out[0]))
    assert donors == {1, 3, 5, 7}
    np.testing.assert_array_equal(host(x), [-1, -2, -3])


def test_category_swap_probabilities(lunar):
    x, n = np.array([-1.0, -2, -3]), 2000
    changed = np.array([_swap(p_cat=0.3)((x, 0))[0] != x for _ in range(n)])
    assert not changed[:, 1].any()
    limit = 5 * np.sqrt(0.3 * 0.7 / n)
    assert np.all(np.abs(changed[:, [0, 2]].mean(axis=0) - 0.3) <= limit)
    assert abs(changed[:, [0, 2]].all(axis=1).mean() - 0.09) <= limit
    changed = [bool((_swap(p_row=0.3)((x, 0))[0] != x).any()) for _ in range(n)]
    assert abs(np.mean(changed) - 0.3) <= limit


def test_category_swap_without_a_donor(lunar):
    """The class 5 has one row, and no row has the class 9."""
    x = np.array([-1.0, -2, -3])
    for label in (5, 9):
        np.testing.assert_array_equal(_swap()((x, label))[0], x)


def test_category_swap_samples(lunar):
    x = np.array([-1.0, -2, -3])
    out = _swap()((x, np.int64(1), "name", 4))
    assert len(out) == 4 and out[2:] == ("name", 4) and out[0][0] > 0
    for sample in ((x,), 3):
        with pytest.raises(TypeError, match="CategorySwap"):
            _swap()(sample)
    with pytest.raises(KeyError):
        _swap()({"x": x, "id": 1})


@pytest.mark.parametrize(("x_key", "y_key"), [("x", "y"), ("X", "y"), ("x", "label"),
                                              ("X", "label")])
def test_category_swap_in_a_dict(lunar, x_key, y_key):
    """The new row replaces the old one under its own key, and no other key appears."""
    x = np.array([-1.0, -2, -3])
    sample = {"id": 3, x_key: x, y_key: 1}
    out = _swap()(sample)
    assert list(out) == ["id", x_key, y_key]
    assert out["id"] == 3 and out[y_key] == 1
    assert out[x_key][0] in (1, 3, 5, 7)
    assert sample[x_key] is x and x[0] == -1


# ===========================
# SMOTE, Borderline-SMOTE, ADASYN
# ===========================
RESAMPLERS = {
    "smote": smote_resample,
    "borderline": borderline_smote_resample,
    "adasyn": adasyn_resample,
}


def _clouds(seed=12, majority=60, minority=16):
    """
    Return two overlapping classes, 0 and 1, in random order.

    The rare class has points between points of its own class, near the border and inside
    the other class.
    """
    rng = np.random.default_rng(seed)
    x = np.concatenate([
        rng.normal(0, 1, (majority, 3)),
        rng.normal(3, 0.7, (minority - 6, 3)),
        rng.normal(1.5, 0.5, (4, 3)),
        [[-0.9, 0, 0], [0, -0.9, 0]],
    ])
    y = int64([0] * majority + [1] * minority)
    order = rng.permutation(len(y))
    return x[order], y[order]


def _neighbors(x, k):
    """Return the k nearest other rows of each row (scikit-learn)."""
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False)


def _segments(points, minority, neighbors):
    """
    Find on which segments between a sample and one of its neighbours the points lie.

    Returns a list of (sample, neighbour, lambda) for each point.
    """
    start = minority[:, None]  # (M, 1, F)
    direction = minority[neighbors] - start  # (M, k, F)
    offset = points[:, None, None] - start  # (P, M, 1, F)
    lam = (offset * direction).sum(axis=-1) / (direction**2).sum(axis=-1)  # (P, M, k)
    distance = np.abs(offset - lam[..., None] * direction).max(axis=-1)
    matches = (distance < 1e-9) & (lam >= -1e-9) & (lam <= 1 + 1e-9)
    found = [[] for _ in points]
    for point, a, position in zip(*np.nonzero(matches), strict=True):
        found[point].append((a, int(neighbors[a, position]), lam[point, a, position]))
    return found


def _opponents(x, y, m, label=1):
    """Return for each row of a class how many of its m nearest neighbours have another class."""
    return (y[_neighbors(x, m)[y == label]] != label).sum(axis=1)


@pytest.fixture
def bases(monkeypatch):
    """
    Return a function that lists which samples of a class the synthetic points start from.

    With lambda = 0 a point x + lambda (neighbour - x) is the sample x itself.
    """

    def run(resample, x, y, label=1, **options):
        with monkeypatch.context() as patch:
            zeros = lambda *shape: np.zeros(shape) if shape else 0.0  # noqa: E731
            patch.setattr(np.random, "rand", zeros)
            for name in ("random", "random_sample"):
                patch.setattr(np.random, name, lambda size=None: 0.0 if size is None else np.zeros(size))
            patch.setattr(np.random, "uniform",
                          lambda low=0, high=1, size=None: low if size is None else np.full(size, low))
            new = resample(x, y, minority_class=label, **options)[0][len(x):]
        same = (new[:, None] == x[y == label][None]).all(axis=2)  # (points, samples)
        assert np.all(same.any(axis=1))
        return np.bincount(same.argmax(axis=1), minlength=same.shape[1])

    return run


@pytest.mark.parametrize("name", RESAMPLERS)
def test_original_rows_and_counts(device, name):
    x, y = _clouds()
    x = x.astype(np.float32)
    active = backend.xp.asarray(x), backend.xp.asarray(y, dtype=np.int32)
    for n_samples, expected in ((None, 60 - 16), (7, 7), (150, 150), (0, 0)):
        x2, y2 = RESAMPLERS[name](*active, n_samples=n_samples)
        assert backend.device_of(x2) == backend.device_of(y2) == device
        assert x2.dtype == np.dtype(backend.DTYPE) and y2.dtype == np.int64
        x2, y2 = host(x2), host(y2)
        assert x2.shape == (76 + expected, 3) and y2.shape == (76 + expected,)
        np.testing.assert_array_equal(x2[:76], x)
        np.testing.assert_array_equal(y2, np.append(y, [1] * expected))
    np.testing.assert_array_equal(host(active[0]), x)


@pytest.mark.parametrize(("name", "k"), [
    ("smote", 1), ("smote", 3), ("smote", 5), ("borderline", 3), ("borderline", 5), ("adasyn", 5),
])
def test_new_points_lie_between_neighbours(lunar, name, k):
    x, y = _clouds()
    options = {"k": k} if name != "adasyn" else {}  # ADASYN always uses 5
    minority, n = x[y == 1], 400
    neighbors = _neighbors(minority, k)
    found = _segments(RESAMPLERS[name](x, y, n_samples=n, **options)[0][len(x):], minority, neighbors)
    assert all(found)
    # Two samples that are neighbours of each other share a segment, so skip these.
    single = [matches[0] for matches in found if len(matches) == 1]
    lams = np.array([lam for _, _, lam in single])
    # Uniform from [0, 1): the mean 1/2 and the deviation 1 / sqrt(12).
    assert abs(lams.mean() - 0.5) <= 5 / np.sqrt(12 * len(lams))
    assert abs(lams.std() - 1 / np.sqrt(12)) <= 0.05
    # Every neighbour of a sample is used, not only the closest one.
    position = {list(neighbors[a]).index(b) for a, b, _ in single}
    # The closest ones are often neighbours of each other, and Borderline-SMOTE starts from few
    # samples, so not every position has to be left.
    assert position >= ({k - 1} if name == "borderline" else set(range(1, k)))


def test_smote_starts_from_every_sample_equally_often(lunar, bases):
    x, y = _clouds()
    counts, n = bases(smote_resample, x, y, n_samples=3200), 3200
    assert np.all(np.abs(counts / n - 1 / 16) <= 5 * np.sqrt(15 / 256 / n))


@pytest.mark.parametrize("m", [4, 5, 9, 10])
def test_borderline_starts_from_samples_in_danger(lunar, bases, m):
    """
    Han et al. (2005): a sample is in danger if m/2 <= m' < m of its m neighbours are others.

    With m' = m it is noise, and with m' < m/2 it is safe. Both give no new points.
    """
    x, y = _clouds()
    opponents = _opponents(x, y, m)
    danger = (2 * opponents >= m) & (opponents < m)
    assert danger.any() and (opponents == m).any() and (2 * opponents < m).any()
    assert m % 2 == 0 or (opponents == m // 2).any()  # just below the half
    counts = bases(borderline_smote_resample, x, y, m=m, n_samples=400)
    np.testing.assert_array_equal(counts > 0, danger)


@pytest.mark.parametrize("label", [0, 1])
def test_borderline_without_samples_in_danger_is_smote(lunar, bases, label):
    """Two separate clouds have no border."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (20, 2)), rng.normal(50, 1, (12, 2))])
    y = int64([0] * 20 + [1] * 12)
    assert np.all(bases(borderline_smote_resample, x, y, label, n_samples=400) > 0)


@pytest.mark.parametrize("m", [5, 10])
@pytest.mark.parametrize("n_samples", [10, 44, 500])
def test_adasyn_weights(lunar, bases, m, n_samples):
    """
    He et al. (2008): sample i starts r_i / sum(r) * G points, with r_i = opponents / m.

    Whole numbers with the sum G differ from it by at most 1.
    """
    x, y = _clouds()
    ratio = _opponents(x, y, m) / m
    assert (ratio == 0).any() and (ratio == 1).any()
    counts = bases(adasyn_resample, x, y, m=m, n_samples=n_samples)
    assert counts.sum() == n_samples
    assert np.all(np.abs(counts - n_samples * ratio / ratio.sum()) < 1 + 1e-9)
    assert np.all(counts[ratio == 0] == 0)


def test_adasyn_weights_in_a_large_table(lunar, bases):
    """The distances are computed for a few rows at a time, and every row must be counted."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (900, 20)), rng.normal(0.8, 1, (60, 20))])
    y = int64([0] * 900 + [1] * 60)
    ratio = _opponents(x, y, 10) / 10
    counts = bases(adasyn_resample, x, y, n_samples=6000)
    assert np.all(np.abs(counts - 6000 * ratio / ratio.sum()) < 1 + 1e-9)


def test_adasyn_without_opponents_is_smote(lunar, bases):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (20, 2)), rng.normal(50, 1, (12, 2))])
    y = int64([0] * 20 + [1] * 12)
    assert np.all(bases(adasyn_resample, x, y, m=5, n_samples=400) > 0)


@pytest.mark.parametrize("name", ["borderline", "adasyn"])
def test_neighbours_of_samples_with_a_twin_in_the_other_class(lunar, bases, name):
    """
    A row at the same place in the other class is a neighbour like any other.

    Both have the distance 0, so the sample itself must be skipped by its number and not as
    the first row of the sorted distances.
    """
    # Six groups far from each other: a sample, a second one close to it, and the twin of the
    # first one. The two neighbours of both samples are then the other sample and the twin.
    first = np.random.default_rng(3).permutation(6)[:, None] * [10.0, 20.0]
    x = np.concatenate([first, first, first + 0.1, first[:3] + 500])
    y = int64([0] * 6 + [1] * 12 + [0] * 3)
    counts = bases(RESAMPLERS[name], x, y, m=2, n_samples=600)
    if name == "adasyn":
        np.testing.assert_array_equal(counts, 50)
    else:
        assert np.all(counts > 0)


@pytest.mark.parametrize("name", RESAMPLERS)
def test_choice_of_the_class(lunar, name):
    """The rarest class by default, also among several classes and negative labels."""
    x, y = _clouds(majority=60, minority=30)
    y = np.where(y == 1, -3, 2)
    y[np.flatnonzero(y == 2)[:8]] = 7
    for label, options in ((7, {}), (-3, {"minority_class": -3}), (2, {"minority_class": 2})):
        x2, y2 = RESAMPLERS[name](x, y, n_samples=20, **options)
        np.testing.assert_array_equal(y2, np.append(y, [label] * 20))
        low, high = x[y == label].min(axis=0), x[y == label].max(axis=0)
        assert np.all(x2[90:] >= low - 1e-12) and np.all(x2[90:] <= high + 1e-12)
        balanced = RESAMPLERS[name](x, y, **options)[1]
        assert (balanced == label).sum() == max(52, (y == label).sum())


@pytest.mark.parametrize("name", RESAMPLERS)
def test_small_classes(lunar, name):
    """k and m can be larger than the data. One sample has no neighbour, so nothing is added."""
    x, y = _clouds(majority=5, minority=8)
    y[np.flatnonzero(y == 1)[3:]] = 0
    options = {"smote": {"k": 50}, "borderline": {"k": 50, "m": 50}, "adasyn": {"m": 50}}[name]
    x2, y2 = RESAMPLERS[name](x, y, n_samples=30, **options)
    assert len(x2) == 13 + 30 and np.all(y2[13:] == 1)
    assert all(_segments(x2[13:], x[y == 1], _neighbors(x[y == 1], 2)))
    y[np.flatnonzero(y == 1)[1:]] = 0
    x2, y2 = RESAMPLERS[name](x, y, n_samples=30, **options)
    np.testing.assert_array_equal(x2, x)
    np.testing.assert_array_equal(y2, y)


FUNCTIONS = {
    **RESAMPLERS,
    "bootstrap": bootstrap_resample,
    "rare": lambda x, y: rare_category_resample(x, y, cat_idx=[0]),
}


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", RESAMPLERS)
def test_values_that_are_not_finite(device, name, value):
    """They have no distance to other rows. The place of the value does not matter."""
    x, y = _clouds()
    for label in (0, 1):
        broken = x.copy()
        broken[np.flatnonzero(y == label)[2], 1] = value
        with pytest.raises(ValueError, match="(?i)nan"):
            RESAMPLERS[name](backend.xp.asarray(broken), backend.xp.asarray(y))


@pytest.mark.parametrize("name", [*FUNCTIONS, "mixup"])
def test_one_feature_must_be_a_column(lunar, name):
    """(N,) could be one row or one feature. Read as one row, only the first label was used."""
    x, y = np.arange(10.0), int64([0] * 7 + [1] * 3)
    function = FUNCTIONS.get(name, lambda x, y: tabular_mixup_batch(x, y, num_classes=2))
    with pytest.raises(ValueError, match=r"\(10,\)"):
        function(x, y)
    function(x[:, None], y)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_labels_of_other_rows(lunar, name):
    x, y = _clouds()
    wrong = [y[:-1], np.append(y, 1)]
    if name in RESAMPLERS:
        wrong.append(np.stack([y, y], axis=1))
    for labels in wrong:
        with pytest.raises(ValueError, match="y must"):
            FUNCTIONS[name](x, labels)


@pytest.mark.parametrize("name", RESAMPLERS)
def test_class_without_samples(lunar, name):
    with pytest.raises(ValueError, match="minority_class.*7"):
        RESAMPLERS[name](*_clouds(), minority_class=7)


@pytest.mark.parametrize(("name", "option"), [
    ("smote", "k"), ("borderline", "k"), ("borderline", "m"), ("adasyn", "m"),
])
def test_number_of_neighbours(lunar, name, option):
    for value in (0, -2):
        with pytest.raises(ValueError, match=f"{option} must.*{value}"):
            RESAMPLERS[name](*_clouds(), **{option: value})


@pytest.mark.gpu
@pytest.mark.parametrize("name", FUNCTIONS)
def test_same_samples_on_both_devices(lunar, gpu, name):
    """The device of the inputs decides where the result is, and not the active one."""
    backend.set_dtype("float32")
    x, y = _clouds()
    x = np.round(x, 1).astype(np.float32)  # with equal distances and equal rows
    backend.set_seed(9)
    expected = FUNCTIONS[name](x, y)
    for active, module, place in (
        (backend.use_gpu, gpu, "gpu"), (backend.use_gpu, np, "cpu"), (backend.use_cpu, gpu, "gpu"),
    ):
        active()
        backend.set_seed(9)
        actual = FUNCTIONS[name](module.asarray(x), module.asarray(y))
        assert_image(actual[0], expected[0], device=place, atol=1e-5)
        assert backend.device_of(actual[1]) == place
        np.testing.assert_array_equal(host(actual[1]), expected[1])


@pytest.mark.gpu
def test_category_swap_on_both_devices(lunar, gpu):
    """The reference rows may come from another device than the sample."""
    x = np.array([-1.0, -2, -3], dtype=np.float32)
    backend.use_gpu(warmup=False)
    transforms = [_swap(p_cat=0.5), CategorySwapWithinClass(
        gpu.asarray(REFERENCE), gpu.asarray(REFERENCE_Y), (0, 2), p_row=1, p_cat=0.5
    )]
    results = []
    for activate in (backend.use_cpu, backend.use_gpu):
        activate()
        for transform in transforms:
            for module, place in ((np, "cpu"), (gpu, "gpu")):
                backend.set_seed(4)
                out = [transform((module.asarray(x), module.asarray(1)))[0] for _ in range(6)]
                assert all(backend.device_of(row) == place for row in out)
                results.append([host(row).tolist() for row in out])
    assert all(result == results[0] for result in results)


@pytest.mark.gpu
def test_rare_category_weights_stay_on_the_device_of_the_input(lunar, gpu):
    backend.set_dtype("float32")
    expected = _expected_weights([0, 1], 1.0)
    for activate, module, place in (
        (backend.use_gpu, np, "cpu"), (backend.use_cpu, gpu, "gpu"),
    ):
        activate()
        weights = rare_category_sample_weights(module.asarray(CATEGORIES), [0, 1])
        assert_image(weights, expected, device=place, atol=1e-5)
