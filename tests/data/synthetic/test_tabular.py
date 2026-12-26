"""Generators of tables: the documented rule of every label and target, and scikit-learn.

The tolerances of statistics are at least 5 standard errors: std / sqrt(n) for a mean and
std / sqrt(2n) for a standard deviation.
"""

import numpy as np
import pytest
from sklearn import datasets as reference
from sklearn.linear_model import LogisticRegression

from lunarlearn.core.backend import backend
from lunarlearn.data import synthetic
from lunarlearn.data.synthetic import (
    make_checkerboard,
    make_classification,
    make_gaussian_quantiles,
    make_imbalanced_classification,
    make_low_rank_subspace,
    make_outliers,
    make_regression,
    make_sparse_classification,
    make_sparse_regression,
    make_spirals,
    make_synthetic_ratings,
    make_varying_density_blobs,
    make_xor,
)
from lunarlearn.data.synthetic.train_test_split_interactions import train_test_split_interactions
from tests.data.dataloader.checks import host, int64

pytestmark = pytest.mark.usefixtures("lunar")


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("name", ["n_features", "n_informative", "n_redundant", "n_repeated"])
@pytest.mark.parametrize("value", [-1, 0.5])
@pytest.mark.xfail(strict=True, reason="K-870")
def test_invalid_feature_count(name, value, shuffle):
    options = dict(n_features=3, n_informative=2, n_redundant=0, n_repeated=0)
    options[name] = value
    with pytest.raises(ValueError, match=rf"{name}.*{value}"):
        make_classification(6, shuffle=shuffle, **options)


def test_zero_feature_counts():
    for informative in (0, 2):
        X, y = make_classification(6, 2, n_informative=informative, n_redundant=0, n_repeated=0)
        assert X.shape == (6, 2) and y.shape == (6,)
        assert np.isfinite(X).all() and X.std() > 0


@pytest.mark.xfail(strict=True, reason="K-870")
def test_no_features():
    with pytest.raises(ValueError, match="n_features"):
        make_classification(6, 0, n_informative=0, n_redundant=0)


@pytest.mark.xfail(strict=True, reason="K-870")
def test_imbalanced_negative_redundant():
    with pytest.raises(ValueError, match="n_redundant"):
        make_imbalanced_classification(6, 1, n_redundant=-1, shuffle=False)


def _accuracy(X, y):
    return LogisticRegression(max_iter=1000).fit(X, y).score(X, y)


# ===========================
# Regression
# ===========================
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("n_targets", [1, 3])
def test_regression_follows_the_coefficients(n_targets, shuffle):
    X, y, w = make_regression(
        60, 8, 5, n_targets=n_targets, bias=1.5, correlation=0.4, shuffle=shuffle, coef=True,
        random_state=1,
    )
    np.testing.assert_allclose(y.reshape(60, n_targets), X @ w + 1.5, rtol=0, atol=1e-10)
    assert (np.count_nonzero(w, axis=0) == 5).all()
    # The columns are mixed only with shuffle=True.
    assert (np.count_nonzero(w[:5]) == 5 * n_targets) is not shuffle


def test_regression_noise():
    X, y, w = make_regression(20_000, 3, 3, noise=3.0, bias=-2.0, coef=True, random_state=2)
    error = y - (X @ w)[:, 0]
    assert error.mean() == pytest.approx(-2, abs=5 * 3 / 20_000**0.5)
    assert error.std() == pytest.approx(3, rel=5 / 40_000**0.5)


def test_regression_noise_grows_with_the_signal():
    """The deviation of the noise is noise * (1 + heteroscedastic * |signal|)."""
    X, y, w = make_regression(
        20_000, 3, 3, noise=0.5, heteroscedastic=2.0, bias=1.0, coef=True, random_state=2
    )
    signal = (X @ w)[:, 0] + 1
    z = (y - signal) / (0.5 * (1 + 2 * np.abs(signal)))
    assert z.std() == pytest.approx(1, rel=5 / 40_000**0.5)
    assert abs(np.corrcoef(z**2, np.abs(signal))[0, 1]) < 5 / 20_000**0.5 * 2


def test_regression_features_against_sklearn():
    ours, _ = make_regression(20_000, 4, 2, random_state=0)
    theirs, _ = reference.make_regression(20_000, 4, n_informative=2, random_state=0)
    for X in (ours, theirs):
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=5 / 20_000**0.5)
        np.testing.assert_allclose(np.cov(X.T), np.eye(4), atol=0.05)


def test_regression_correlation():
    """The covariance of the features i and j is correlation^|i - j|."""
    X, _ = make_regression(20_000, 4, 2, correlation=0.6, shuffle=False, random_state=0)
    distance = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    np.testing.assert_allclose(np.cov(X.T), 0.6**distance, atol=0.05)


@pytest.mark.parametrize("options", [{}, {"tfidf_like": True}, {"shuffle": False}])
def test_sparse_regression_follows_the_coefficients(options):
    X, y, w, informative = make_sparse_regression(
        50, 200, n_informative=20, density=0.1, bias=0.5, coef=True, random_state=1, **options
    )
    np.testing.assert_allclose(y, X @ w + 0.5, rtol=0, atol=1e-10)
    assert len(np.unique(informative)) == 20
    np.testing.assert_array_equal(np.flatnonzero(w), np.sort(informative))
    if options.get("tfidf_like"):
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1, atol=1e-9)


def test_sparse_regression_noise():
    X, y, w, _ = make_sparse_regression(
        4000, 10, n_informative=3, density=0.3, noise=3.0, coef=True, random_state=1
    )
    assert (y - X @ w).std() == pytest.approx(3, rel=5 / 8000**0.5)


@pytest.mark.parametrize(
    ("distribution", "mean", "std"),
    [
        ("exponential", 1, 1),
        ("normal", 0, 1),
        ("lognormal", np.exp(0.5), ((np.e - 1) * np.e) ** 0.5),
        ("poisson", 1 / (1 - np.exp(-1)), None),
    ],
)
def test_sparse_values(distribution, mean, std):
    """Each row has Poisson(density * n_features) entries drawn from the distribution."""
    X, _, _ = make_sparse_regression(
        500, 1000, n_informative=5, density=0.02, distribution=distribution, random_state=1
    )
    values = X[X != 0]
    # The zeros of the Poisson distribution cannot be seen in X, so its mean is taken over the rest.
    share = 1 - np.exp(-1) if distribution == "poisson" else 1
    # The mean of 500 rows with the expectation and variance 20.
    assert (X != 0).sum(axis=1).mean() == pytest.approx(20 * share, abs=5 * (20 / 500) ** 0.5)
    assert values.mean() == pytest.approx(mean, abs=0.12)
    if std is not None:
        assert values.std() == pytest.approx(std, rel=0.25)
    if distribution == "poisson":
        np.testing.assert_array_equal(values, np.round(values))


def test_sparse_regression_nonnegative():
    options = {"n_informative": 5, "density": 0.2, "distribution": "normal", "random_state": 1}
    assert make_sparse_regression(20, 50, **options)[0].min() < 0
    assert make_sparse_regression(20, 50, nonnegative=True, **options)[0].min() == 0


# ===========================
# Classification
# ===========================
def test_classification_counts_against_sklearn():
    weights = [0.5, 0.3, 0.2]
    _, ours = make_classification(200, n_classes=3, class_weights=weights, flip_y=0, random_state=0)
    _, theirs = reference.make_classification(
        200, n_classes=3, n_informative=4, weights=weights, flip_y=0, random_state=0
    )
    np.testing.assert_array_equal(np.bincount(ours), np.bincount(theirs))
    assert (np.diff(ours) != 0).sum() > 10  # shuffled


def test_classification_remainder_goes_to_the_largest_fractions():
    """7 * (0.5, 0.3, 0.2) = (3.5, 2.1, 1.4): the missing sample goes to the class 0."""
    _, y = make_classification(7, n_classes=3, class_weights=[5, 3, 2], flip_y=0, random_state=0)
    np.testing.assert_array_equal(np.bincount(y), [4, 2, 1])


def test_imbalanced_classification_counts():
    _, y = make_imbalanced_classification(200, imbalance_ratio=0.15, flip_y=0, random_state=0)
    np.testing.assert_array_equal(np.bincount(y), [170, 30])
    _, y = make_imbalanced_classification(
        200, n_classes=3, class_weights=[0.7, 0.2, 0.1], flip_y=0, random_state=0
    )
    np.testing.assert_array_equal(np.bincount(y), [140, 40, 20])


def test_classification_columns():
    """Informative, redundant, repeated and noise columns, in this order without shuffling."""
    X, _ = make_classification(
        80, 10, n_informative=3, n_redundant=2, n_repeated=2, shuffle=False, random_state=0
    )
    informative, redundant, repeated, noise = np.split(X, [3, 5, 7], axis=1)
    coefficients = np.linalg.lstsq(informative, redundant, rcond=None)[0]
    np.testing.assert_allclose(informative @ coefficients, redundant, atol=1e-10)
    for column in repeated.T:
        assert (X[:, :5] == column[:, None]).all(axis=0).any()
    assert np.linalg.matrix_rank(X) == 3 + noise.shape[1]


def test_classification_clusters():
    """Every cluster has a unit covariance, and the clusters of a class differ in the mean."""
    X, y = make_classification(
        4000, 3, n_informative=3, n_redundant=0, n_clusters_per_class=2, class_sep=5.0, flip_y=0,
        shuffle=False, random_state=0,
    )
    np.testing.assert_array_equal(y, np.repeat([0, 1], 2000))
    clusters = X.reshape(4, 1000, 3)
    for cluster in clusters:
        np.testing.assert_allclose(np.cov(cluster.T), np.eye(3), atol=0.25)
    means = clusters.mean(axis=1)
    distances = np.linalg.norm(means[:, None] - means[None], axis=-1)
    assert distances[~np.eye(4, dtype=bool)].min() > 0.5


@pytest.mark.parametrize(
    "make",
    [
        lambda sep: make_classification(
            300, 12, n_informative=8, n_classes=3, class_sep=sep, flip_y=0, random_state=0
        ),
        lambda sep: make_imbalanced_classification(
            300, 12, n_informative=8, class_sep=sep, flip_y=0, imbalance_ratio=0.4, random_state=0
        ),
    ],
    ids=["balanced", "imbalanced"],
)
def test_class_sep_separates_the_classes(make):
    assert _accuracy(*make(5.0)) > 0.98
    X, y = make(0.0)
    # Without a separation the best guess is near the share of the largest class.
    assert _accuracy(X, y) < np.bincount(y).max() / len(y) + 0.15


def _sorted_labels(n, n_classes):
    return np.repeat(np.arange(n_classes), n // n_classes)


@pytest.mark.parametrize(
    "make",
    [
        lambda **options: make_classification(300, n_classes=3, **options),
        pytest.param(
            lambda **options: make_sparse_classification(
                300, 50, n_informative=5, n_classes=3, density=0.1, **options
            )[:2],
        ),
    ],
    ids=["classification", "sparse_classification"],
)
def test_flip_y_changes_the_given_share_of_labels(make):
    """Without shuffling the labels before the change are sorted. A changed label differs."""
    _, y = make(flip_y=0.2, shuffle=False, random_state=0)
    assert (y != _sorted_labels(300, 3)).sum() == 60
    assert set(np.unique(y)) == {0, 1, 2}
    _, y = make(flip_y=0.0, shuffle=False, random_state=0)
    np.testing.assert_array_equal(y, _sorted_labels(300, 3))


def test_gaussian_quantiles_labels():
    """The label is the shell of ||x||^2, and the shells have the same number of points."""
    X, y = make_gaussian_quantiles(302, 3, n_classes=4, random_state=0)
    radius = (X**2).sum(axis=1)
    np.testing.assert_array_equal(y[np.argsort(radius)], np.sort(y))
    counts = np.bincount(y)
    assert len(counts) == 4 and np.ptp(counts) <= 1
    assert (np.diff(y) != 0).sum() > 100  # shuffled


def test_gaussian_quantiles_against_sklearn():
    ours = make_gaussian_quantiles(9000, 2, n_classes=3, random_state=0)
    theirs = reference.make_gaussian_quantiles(
        n_samples=9000, n_features=2, n_classes=3, random_state=0
    )
    np.testing.assert_array_equal(np.bincount(ours[1]), np.bincount(theirs[1]))
    for label in range(3):
        a, b = (np.sum(X[y == label] ** 2, axis=1) for X, y in (ours, theirs))
        assert a.mean() == pytest.approx(b.mean(), rel=0.08)
        assert a.std() == pytest.approx(b.std(), rel=0.12)


@pytest.mark.parametrize("options", [{"noise": 2.0}, {"elliptical": True}])
def test_gaussian_quantiles_options(options):
    X, y = make_gaussian_quantiles(9000, 2, random_state=0, **options)
    np.testing.assert_array_equal(y[np.argsort((X**2).sum(axis=1))], np.sort(y))
    covariance = np.cov(X.T)
    if "noise" in options:  # 1 + 2^2
        np.testing.assert_allclose(covariance, 5 * np.eye(2), atol=0.5)
    else:
        values = np.linalg.eigvalsh(covariance)
        assert values[1] / values[0] > 1.5


def test_sparse_classification():
    X, y, informative = make_sparse_classification(
        600, 100, n_informative=30, n_classes=3, density=0.3, class_weights=[0.5, 0.3, 0.2],
        boost=8.0, random_state=0,
    )
    np.testing.assert_array_equal(np.bincount(y), [300, 180, 120])
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1, atol=1e-9)
    assert X.min() == 0
    assert (X != 0).mean() == pytest.approx(0.3, abs=0.02)
    assert len(np.unique(informative)) == 30
    # Each informative feature is larger in one class, and each class has 10 of them.
    means = np.stack([X[y == c][:, informative].mean(axis=0) for c in range(3)])
    ordered = np.sort(means, axis=0)
    assert (ordered[2] > 1.5 * ordered[1]).all()
    np.testing.assert_array_equal(np.bincount(means.argmax(axis=0)), [10, 10, 10])
    assert _accuracy(X, y) > 0.8  # half of the samples are in the largest class
    others = np.setdiff1d(np.arange(100), informative)
    rest = np.stack([X[y == c][:, others].mean() for c in range(3)])
    assert np.ptp(rest) < 0.1 * rest.mean()


def test_sparse_classification_without_boost_or_tfidf():
    X, y, informative = make_sparse_classification(
        900, 30, n_informative=30, density=0.5, boost=1.0, tfidf_like=False,
        distribution="exponential", random_state=0,
    )
    assert X[X != 0].mean() == pytest.approx(1, abs=5 / (900 * 15) ** 0.5)
    a, b = (X[y == c].mean() for c in range(2))
    assert a == pytest.approx(b, rel=0.1)


# ===========================
# Labels from the position
# ===========================
@pytest.mark.parametrize("shuffle", [True, False])
def test_xor(shuffle):
    X, y = make_xor(500, low=-2, high=1, shuffle=shuffle, random_state=0)
    np.testing.assert_array_equal(y, (X[:, 0] * X[:, 1] < 0).astype(int))
    assert -2 <= X.min() < -1.9 and 0.95 < X.max() <= 1
    X, y = make_xor(500, feature_noise=0.5, shuffle=shuffle, random_state=0)
    np.testing.assert_array_equal(y, (X[:, 0] * X[:, 1] < 0).astype(int))
    assert np.abs(X).max() > 1


def test_checkerboard():
    X, y = make_checkerboard(1000, n_squares=5, low=-1, high=4, random_state=0)
    np.testing.assert_array_equal(y, np.floor(X + 1).sum(axis=1).astype(int) % 2)
    assert -1 <= X.min() < -0.9 and 3.9 < X.max() <= 4
    # A point pushed out of the board belongs to the nearest square.
    X, y = make_checkerboard(1000, n_squares=5, low=-1, high=4, feature_noise=0.5, random_state=0)
    np.testing.assert_array_equal(
        y, np.clip(np.floor(X + 1), 0, 4).sum(axis=1).astype(int) % 2
    )
    assert X.min() < -1


@pytest.mark.parametrize(
    ("make", "scale"), [(make_xor, 1 / 3**0.5), (make_checkerboard, 1 / 12**0.5)]
)
def test_feature_noise_is_a_deviation(make, scale):
    """The variance of the uniform points and the variance of the noise add up."""
    X, _ = make(20_000, feature_noise=3.0, random_state=0)
    assert X.std() == pytest.approx((9 + scale**2) ** 0.5, rel=5 / 80_000**0.5)


@pytest.mark.parametrize("make", [make_xor, make_checkerboard])
def test_flip_y_against_the_rule(make):
    X, y = make(500, flip_y=0.1, random_state=0)
    inside = X if make is make_xor else np.floor(X * 4)
    clean = (X[:, 0] * X[:, 1] < 0) if make is make_xor else inside.sum(axis=1) % 2
    assert (y != clean).sum() == 50


@pytest.mark.parametrize("n_classes", [2, 3])
def test_spirals(n_classes):
    """At the radius r the arm c is at the angle 2 pi (turns r / radius_scale + c / n_classes)."""
    X, y = make_spirals(200, n_classes, turns=2.5, noise=0, radius_scale=3.0, random_state=0)
    counts = np.bincount(y)
    assert len(counts) == n_classes and np.ptp(counts) <= 1
    radius = np.hypot(*X.T)
    assert radius.max() <= 3
    angle = 2 * np.pi * (2.5 * radius / 3 + y / n_classes)
    expected = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    np.testing.assert_allclose(X, expected, atol=1e-10)
    # Uniform along the arm: the mean of r is radius_scale / 2.
    assert radius.mean() == pytest.approx(1.5, abs=5 * 3 / 12**0.5 / 200**0.5)


def test_spirals_noise():
    X, _ = make_spirals(20_000, noise=3.0, random_state=0)
    # E|x|^2 = 2 noise^2 + E r^2, and E r^2 = 1 / 3 for r uniform in [0, 1].
    assert (X**2).sum(axis=1).mean() == pytest.approx(18 + 1 / 3, rel=0.05)


# ===========================
# Subspace, outliers, clusters
# ===========================
@pytest.mark.parametrize("orthonormal", [True, False])
@pytest.mark.parametrize("center", [True, False])
def test_low_rank_subspace(center, orthonormal):
    X, W, Z = make_low_rank_subspace(
        60, 12, rank=3, noise=0, center=center, orthonormal=orthonormal, random_state=0,
        return_components=True,
    )
    assert np.linalg.matrix_rank(X) == 3
    expected = Z @ W.T
    if center:
        expected = expected - expected.mean(axis=0)
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(X, expected, atol=1e-10)
    assert np.allclose(W.T @ W, np.eye(3)) is orthonormal


def test_low_rank_subspace_noise():
    X, W, Z = make_low_rank_subspace(
        5000, 10, rank=2, noise=3.0, center=False, random_state=0, return_components=True
    )
    assert (X - Z @ W.T).std() == pytest.approx(3, rel=5 / 100_000**0.5)
    assert Z.std() == pytest.approx(1, rel=5 / 20_000**0.5)


def test_uniform_outliers():
    X, y = make_outliers(
        20_000, 2, outlier_ratio=0.25, inlier_std=0.5, box_scale=6.0, random_state=0
    )
    np.testing.assert_array_equal(np.bincount(y), [15_000, 5000])
    inliers, outliers = X[y == 0], X[y == 1]
    np.testing.assert_allclose(inliers.mean(axis=0), 0, atol=5 * 0.5 / 15_000**0.5)
    np.testing.assert_allclose(inliers.std(axis=0), 0.5, rtol=5 / 30_000**0.5)
    assert np.abs(outliers).max() <= 6
    np.testing.assert_allclose(outliers.std(axis=0), 6 / 3**0.5, rtol=0.05)


def test_far_gaussian_outliers():
    X, y = make_outliers(
        20_000, 2, outlier_ratio=0.5, outlier_mode="far_gaussian", outlier_std=3.0,
        far_center_scale=100.0, random_state=0,
    )
    outliers = X[y == 1]
    assert len(outliers) == 10_000
    np.testing.assert_allclose(outliers.std(axis=0), 3, rtol=5 / 20_000**0.5)
    assert np.linalg.norm(outliers.mean(axis=0)) > 20


def test_outliers_can_be_absent():
    X, y = make_outliers(50, outlier_ratio=0, random_state=0)
    assert X.shape == (50, 2) and not y.any()


def test_blobs_against_sklearn():
    centers = [[-9.0, 0.0, 1.0], [0.0, 9.0, 2.0]]
    ours = make_varying_density_blobs(
        10_000, centers=centers, cluster_stds=(0.5, 3.0), random_state=0
    )
    theirs = reference.make_blobs(
        10_000, centers=np.array(centers), cluster_std=[0.5, 3.0], random_state=0
    )
    np.testing.assert_array_equal(np.bincount(ours[1]), np.bincount(theirs[1]))
    for X, y in (ours, theirs):
        for k, std in enumerate((0.5, 3.0)):
            cluster = X[y == k]
            np.testing.assert_allclose(cluster.mean(axis=0), centers[k], atol=5 * std / 5000**0.5)
            np.testing.assert_allclose(cluster.std(axis=0), std, rtol=5 / 10_000**0.5)


def test_blobs_weights_and_noise_points():
    X, y = make_varying_density_blobs(100, weights=[5, 3, 2], noise_ratio=0.5, random_state=0)
    np.testing.assert_array_equal(np.bincount(y + 1), [50, 50, 30, 20])
    # The default box reaches 3 beyond the centers (-2, 0), (2, 0), (0, 2.5).
    noise = X[y == -1]
    assert (noise >= [-5, -3]).all() and (noise <= [5, 5.5]).all()
    assert np.ptp(noise, axis=0).min() > 5


@pytest.mark.parametrize("box", [(10, 20), ([10, 10], [20, 20])])
def test_blobs_noise_box(box):
    X, y = make_varying_density_blobs(200, noise_ratio=0.5, noise_box=box, random_state=0)
    noise = X[y == -1]
    assert 10 <= noise.min() < 11 and 19 < noise.max() <= 20


# ===========================
# Ratings
# ===========================
def _ratings(**options):
    return make_synthetic_ratings(
        **{"n_users": 60, "n_items": 50, "rank": 2, "sparsity": 0.5, "random_state": 0, **options}
    )


@pytest.mark.parametrize("biased", [True, False])
def test_ratings_follow_the_factors(biased):
    """rating = min + (max - min) (tanh(u v + mu + b_u + b_i) + 1) / 2"""
    scale = (-1.0, 3.0)
    users, items, ratings, U, V, mu, bu, bi = _ratings(
        noise_std=0, biased=biased, rating_scale=scale, return_factors=True
    )
    score = (U[users] * V[items]).sum(axis=1) + mu + bu[users] + bi[items]
    np.testing.assert_allclose(ratings, -1 + 2 * (np.tanh(score) + 1), atol=1e-12)
    assert np.any(bu) == np.any(bi) == bool(mu) == biased
    assert len(set(zip(users.tolist(), items.tolist(), strict=True))) == len(users)
    # 3000 pairs, each one observed with the probability 0.5.
    assert len(users) == pytest.approx(1500, abs=5 * (3000 * 0.25) ** 0.5)


def test_ratings_noise():
    users, items, ratings, U, V, *_ = _ratings(
        noise_std=0.3, biased=False, sparsity=0.0, return_factors=True
    )
    score = (U[users] * V[items]).sum(axis=1)
    middle = np.abs(score) < 2  # tanh is flat further away and hides the noise
    noise = np.arctanh((ratings - 3) / 2) - score
    assert noise[middle].std() == pytest.approx(0.3, rel=5 / (2 * middle.sum()) ** 0.5)


def test_implicit_ratings():
    users, items, ratings = _ratings()
    same_users, same_items, labels = _ratings(implicit=True)
    np.testing.assert_array_equal(users, same_users)
    np.testing.assert_array_equal(items, same_items)
    np.testing.assert_array_equal(labels, ratings >= 3)


def test_ratings_popularity():
    """Without clipping the pair (u, i) is seen with p ~ (u + 1)^-act_alpha (i + 1)^-pop_alpha."""
    options = {"n_users": 300, "n_items": 200, "sparsity": 0.98, "missingness": "popularity"}
    users, items, _ = _ratings(**options, pop_alpha=1.0, act_alpha=0.5)
    assert len(users) == pytest.approx(1200, abs=5 * 1200**0.5)
    for index, n, alpha in ((users, 300, 0.5), (items, 200, 1.0)):
        share = np.arange(1, n + 1.0) ** -alpha
        expected = 1200 * share[: n // 10].sum() / share.sum()
        assert (index < n // 10).sum() == pytest.approx(expected, abs=5 * expected**0.5)


def test_ratings_propensity_clip():
    users, items, _ = _ratings(
        n_users=2000, n_items=20, sparsity=0.5, missingness="popularity", act_alpha=0.0,
        pop_alpha=3.0, propensity_clip=0.7,
    )
    assert (items == 0).mean() * len(items) == pytest.approx(1400, abs=5 * (2000 * 0.21) ** 0.5)


def test_ratings_timestamps():
    *_, timestamps = _ratings(seed_timestamp=True)
    assert len(np.unique(timestamps)) == len(timestamps)
    assert timestamps.min() >= 0 and (np.diff(timestamps) < 0).any()


# ===========================
# Split of interactions
# ===========================
def _interactions(n=23):
    rng = np.random.RandomState(5)
    return rng.randint(0, 9, n), rng.randint(0, 9, n), np.arange(n) / 2


def _triplets(part):
    return list(zip(*(np.asarray(host(column)).tolist() for column in part), strict=True))


def test_split_interactions_is_exported():
    assert "train_test_split_interactions" in synthetic.__all__
    assert synthetic.train_test_split_interactions is train_test_split_interactions


@pytest.mark.parametrize("options", [{}, {"shuffle": False}, {"timestamps": np.arange(23)}])
def test_split_interactions_keeps_every_triplet(options):
    data = _interactions()
    train, test = train_test_split_interactions(*data, 0.3, random_state=0, **options)
    assert not set(_triplets(train)) & set(_triplets(test))
    assert sorted(_triplets(train) + _triplets(test)) == sorted(_triplets(data))
    assert [column.dtype for column in train] == [column.dtype for column in data]


def test_split_interactions_takes_the_newest():
    data = _interactions()
    timestamps = np.random.RandomState(1).permutation(23) * 10
    before = timestamps.copy()
    train, test = train_test_split_interactions(*data, 0.3, timestamps=timestamps)
    when = dict(zip(data[2].tolist(), timestamps.tolist(), strict=True))  # the values are unique
    assert max(when[v] for v in train[2].tolist()) < min(when[v] for v in test[2].tolist())
    np.testing.assert_array_equal(timestamps, before)


def test_split_interactions_without_shuffling_tests_the_end():
    data = _interactions(20)
    _, test = train_test_split_interactions(*data, 0.25, shuffle=False)
    assert _triplets(test) == _triplets(data)[-5:]


def test_split_interactions_random_state():
    data = _interactions()

    def draw(seed):
        return _triplets(train_test_split_interactions(*data, 0.3, random_state=seed)[1])

    state = np.random.get_state()[1].copy()
    assert draw(1) == draw(1) != draw(2)
    assert draw(None) == draw(backend.SEED)
    np.testing.assert_array_equal(np.random.get_state()[1], state)
    assert draw(1) != _triplets(data)[-7:]


@pytest.mark.parametrize(
    ("n", "size", "expected"),
    [
        (20, 0.25, 5),
        (21, 0.1, 3),
        pytest.param(23, 0.3, 7),  # 6.9, also rounded to the nearest
        (23, 6, 6),
    ],
)
def test_split_interactions_size(n, size, expected):
    """A fraction is rounded up and an integer is the number of tests, as in the other splits."""
    train, test = train_test_split_interactions(*_interactions(n), size)
    assert (len(train[0]), len(test[0])) == (n - expected, expected)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"item_idx": int64([1, 2, 3, 4])}, id="longer item_idx"),
        pytest.param({"values": np.ones(4)}, id="longer values"),
        pytest.param({"timestamps": np.arange(2)}, id="shorter timestamps"),
        pytest.param({"test_size": 0.0}, id="empty test"),
        pytest.param({"test_size": 1.5}, id="fraction above 1"),
        pytest.param({"test_size": 3}, id="empty train"),
        pytest.param(
            {k: np.ones(1, dtype=int) for k in ("user_idx", "item_idx", "values")}, id="one sample"
        ),
    ],
)
def test_split_interactions_wrong_arguments(change):
    arguments = {"user_idx": int64([1, 2, 3]), "item_idx": int64([1, 2, 3]), "values": np.ones(3)}
    with pytest.raises(ValueError):
        train_test_split_interactions(**{**arguments, **change})


@pytest.mark.parametrize("by_time", [True, False], ids=["time", "random"])
@pytest.mark.gpu
def test_split_interactions_on_gpu(gpu, by_time):
    """The parts stay on the device of the input and are the same as on the CPU."""
    data = _interactions()
    timestamps = np.random.RandomState(1).permutation(23) if by_time else None
    expected = train_test_split_interactions(*data, 0.3, random_state=0, timestamps=timestamps)
    backend.use_gpu()
    if by_time:
        timestamps = gpu.asarray(timestamps)
    parts = train_test_split_interactions(
        *(gpu.asarray(column) for column in data), 0.3, random_state=0, timestamps=timestamps
    )
    for part, reference_part in zip(parts, expected, strict=True):
        assert all(isinstance(column, gpu.ndarray) for column in part)
        assert _triplets(part) == _triplets(reference_part)
