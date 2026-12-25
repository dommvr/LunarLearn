"""KMeans and MiniBatchKMeans against scikit-learn.

Both start from random centers, so the tests compare the inertia, i.e. the sum of the squared
distances of all samples to the centers of their clusters, and not the centers themselves.
"""

import numpy as np
import pytest
from sklearn import cluster as sk
from sklearn import datasets

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor

NAMES = ("KMeans", "MiniBatchKMeans")
INITS = ("k-means++", "random")


def _build(name, n_clusters, **kwargs):
    from lunarlearn.ml import cluster

    return getattr(cluster, name)(n_clusters=n_clusters, **kwargs)


def _fit(name, X, n_clusters, seed=0, **kwargs):
    import lunarlearn.core as core

    core.set_seed(seed)
    return _build(name, n_clusters, **kwargs).fit(tensor(X))


def _fit_best(name, X, n_clusters, tries=5, **kwargs):
    """Return the best of several fits. MiniBatchKMeans has no n_init that would do this."""
    if name == "KMeans":
        return _fit(name, X, n_clusters, n_init=tries, **kwargs)
    models = [_fit(name, X, n_clusters, seed=seed, **kwargs) for seed in range(tries)]
    return min(models, key=lambda model: model.inertia_)


def _centers(model):
    return np.asarray(_as_numpy(model.cluster_centers_), dtype=np.float64)


def _squared_distances(X, centers):
    """Subtract the rows directly, which is accurate for every offset. Result (n, k)."""
    return ((X[:, None] - centers[None]) ** 2).sum(axis=2)


def _assert_consistent(model, X, *, rtol=1e-9, atol=1e-9):
    """The inertia belongs to the labels and centers, and every label is the nearest center."""
    distances = _squared_distances(X, _centers(model))
    labels = _as_numpy(model.labels_)
    assert labels.shape == (len(X),)
    assert labels.dtype.kind == "i"
    assigned = distances[np.arange(len(X)), labels].sum()
    assert type(model.inertia_) is float
    np.testing.assert_allclose(model.inertia_, assigned, rtol=rtol, atol=atol)
    # The sum, because two centers can be equally near to a sample.
    np.testing.assert_allclose(assigned, distances.min(axis=1).sum(), rtol=rtol, atol=atol)
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), labels)


# ======================================================
# Data
# ======================================================
_BLOB_CENTERS = np.array([[0.0, 0.0, 5.0], [9.0, 1.0, 0.0], [-3.0, 8.0, -2.0], [4.0, -7.0, 1.0]])


def _blobs(samples=200, spread=1.0):
    """Return X (samples, 3) and the number of the blob of every sample."""
    rng = np.random.default_rng(3)
    blob = np.arange(samples) % len(_BLOB_CENTERS)
    return _BLOB_CENTERS[blob] + spread * rng.normal(size=(samples, 3)), blob


def _load(name):
    """Return X and the number of clusters."""
    if name == "iris":
        return datasets.load_iris().data, 3
    return _blobs()[0], 4


def _best_inertia(X, n_clusters):
    return sk.KMeans(n_clusters, n_init=10, random_state=0).fit(X).inertia_


# KMeans ends in a local minimum, and the best of five is the global one on this data. Centers of
# MiniBatchKMeans are means of random samples and not of whole clusters, which costs a few percent.
# A single run from random samples is more than 8 % worse on iris for about every fourth seed, in
# scikit-learn too, so all five runs are that bad only for about one in a thousand sets of seeds.
_QUALITY = {
    ("KMeans", "k-means++"): 1.001,
    ("KMeans", "random"): 1.001,
    ("MiniBatchKMeans", "k-means++"): 1.03,
    ("MiniBatchKMeans", "random"): 1.08,
}


# ======================================================
# Quality
# ======================================================
@pytest.mark.parametrize("init", INITS)
@pytest.mark.parametrize("data", ["iris", "blobs"])
@pytest.mark.parametrize("name", NAMES)
def test_inertia_is_as_good_as_in_sklearn(lunar, name, data, init):
    X, n_clusters = _load(data)
    model = _fit_best(name, X, n_clusters, init=init)
    assert model.cluster_centers_.shape == (n_clusters, X.shape[1])
    _assert_consistent(model, X)
    assert model.inertia_ <= _QUALITY[name, init] * _best_inertia(X, n_clusters)


@pytest.mark.parametrize("name", NAMES)
def test_predict_finds_the_nearest_center(lunar, name):
    X, n_clusters = _load("iris")
    model = _fit(name, X, n_clusters)
    points = X + np.random.default_rng(1).normal(size=X.shape)
    expected = _squared_distances(points, _centers(model)).argmin(axis=1)
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(points))), expected)


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("name", NAMES)
def test_labels_belong_to_the_last_centers(lunar, name, steps):
    # Stopped by max_iter, the last step still moves the centers and changes the nearest one.
    X, n_clusters = _load("iris")
    for seed in range(5):
        model = _fit(name, X, n_clusters, seed=seed, init="random", max_iter=steps)
        _assert_consistent(model, X)


@pytest.mark.parametrize("init", INITS)
def test_n_init_keeps_the_best_run(lunar, init):
    # Runs in one fit draw the same random numbers as fits one after another without a new seed.
    X = np.random.default_rng(0).uniform(size=(80, 2))  # no clusters, so many local minima
    for seed in range(20):
        first = _fit("KMeans", X, 8, seed=seed, n_init=1, init=init)
        others = [_build("KMeans", 8, n_init=1, init=init).fit(tensor(X)) for _ in range(5)]
        runs = [first.inertia_, *(model.inertia_ for model in others)]
        # Only a best run that is neither the first nor the last one shows the choice.
        if min(runs) < 0.99 * min(runs[0], runs[-1]):
            break
    else:
        pytest.fail("No seed gives runs that show the choice")
    model = _fit("KMeans", X, 8, seed=seed, n_init=6, init=init)
    assert model.inertia_ == pytest.approx(min(runs), rel=1e-9)
    _assert_consistent(model, X)


@pytest.mark.parametrize(
    ("init", "expected"),
    [
        # The first center is uniform and the second one has a probability proportional to the
        # squared distance: P(0, 1) = 1/3 * 1 / (1 + 16) + 1/3 * 1 / (1 + 9) = 0.053.
        # Distances without squares would give 0.15.
        ("k-means++", (1 / 17 + 1 / 10) / 3),
        ("random", 1 / 3),
    ],
)
def test_probabilities_of_the_first_centers(lunar, init, expected):
    # One step from the centers 0 and 1 gives 0 and 2.5. Both other pairs give 0.5 and 4.
    X = np.array([[0.0], [1.0], [4.0]])
    lunar.set_seed(0)
    fits, count = 600, 0
    for _ in range(fits):
        model = _build("KMeans", 2, init=init, n_init=1, max_iter=1).fit(tensor(X))
        centers = np.sort(_centers(model).ravel())
        is_first_pair = np.allclose(centers, [0, 2.5])
        assert is_first_pair or np.allclose(centers, [0.5, 4])
        count += is_first_pair
    # Four standard deviations of the binomial distribution.
    margin = 4 * np.sqrt(expected * (1 - expected) / fits)
    assert abs(count / fits - expected) < margin


def test_every_sample_can_be_the_first_center(lunar):
    # Only the samples 1 and 2 as first centers give 0 and 1 + 4 in one cluster (P = 0.053, see
    # above). If the sample 0 were always the first center, this pair would never occur.
    X = np.array([[4.0], [0.0], [1.0]])
    lunar.set_seed(0)
    models = (_build("KMeans", 2, n_init=1, max_iter=1).fit(tensor(X)) for _ in range(300))
    assert any(np.allclose(np.sort(_centers(model).ravel()), [0, 2.5]) for model in models)


@pytest.mark.parametrize("name", NAMES)
def test_training_stops_at_the_first_small_shift(lunar, name):
    # tol = 0 and max_iter = 1, 2, ... show the centers after every step, because the same seed
    # gives the same random numbers. Training must end after the first step that moves no center
    # farther than tol * sqrt(mean variance of the features).
    X = 0.01 * np.random.default_rng(0).uniform(size=(300, 2))  # no clusters, so many steps
    options = {"init": "random", **({"n_init": 1} if name == "KMeans" else {"batch_size": 50})}
    centers = np.stack(
        [_centers(_fit(name, X, 6, tol=0.0, max_iter=steps, **options)) for steps in range(1, 31)]
    )
    shifts = np.sqrt((np.diff(centers, axis=0) ** 2).sum(axis=2)).max(axis=1)
    tol = 0.05
    is_small = shifts <= tol * np.sqrt(X.var(axis=0).mean())
    last = int(is_small.argmax()) + 1  # shifts[i] belongs to the step from centers[i]
    assert 3 < last < len(centers) - 1 and shifts[last] > 0, "The data must stop in between"
    model = _fit(name, X, 6, tol=tol, max_iter=100, **options)
    np.testing.assert_allclose(_centers(model), centers[last], rtol=0, atol=1e-12)


def test_tol_does_not_depend_on_units(lunar):
    # tol is relative, so meters and kilometers give the same clusters. A power of 2 changes no
    # digits. An absolute tol of 1e-4 stops after the first step for centers of the size 1e-5.
    X, n_clusters = _load("iris")
    scale = 2.0**-17
    expected = _fit("KMeans", X, n_clusters, n_init=1, init="random")
    model = _fit("KMeans", X * scale, n_clusters, n_init=1, init="random")
    assert model.inertia_ / scale**2 == pytest.approx(expected.inertia_, rel=1e-9)
    np.testing.assert_array_equal(_as_numpy(model.labels_), _as_numpy(expected.labels_))


# ======================================================
# Number of clusters and empty clusters
# ======================================================
@pytest.mark.parametrize("init", INITS)
def test_one_cluster_is_the_mean(lunar, init):
    X, _ = _load("iris")
    model = _fit("KMeans", X, 1, init=init)
    np.testing.assert_allclose(_centers(model), X.mean(axis=0)[None], rtol=1e-12)
    assert model.inertia_ == pytest.approx(((X - X.mean(axis=0)) ** 2).sum(), rel=1e-12)
    np.testing.assert_array_equal(_as_numpy(model.labels_), np.zeros(len(X)))


@pytest.mark.parametrize("init", INITS)
@pytest.mark.parametrize("name", NAMES)
def test_every_sample_is_a_cluster(lunar, name, init):
    X = _blobs(12)[0]
    model = _fit(name, X, len(X), init=init)
    np.testing.assert_array_equal(np.sort(_as_numpy(model.labels_)), np.arange(len(X)))
    np.testing.assert_allclose(_centers(model)[_as_numpy(model.labels_)], X, rtol=1e-12)
    _assert_consistent(model, X)


@pytest.mark.parametrize("init", INITS)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "n_clusters", [13, 0, -1]
)
def test_wrong_n_clusters(lunar, n_clusters, name, init):
    X = _blobs(12)[0]
    assert_rejects(lambda: _fit(name, X, n_clusters, init=init))
    with pytest.raises(ValueError, match="n_clusters"):
        _fit(name, X, n_clusters, init=init)


@pytest.mark.parametrize("name", NAMES)
def test_unknown_init(lunar, name):
    with pytest.raises(ValueError, match="init.*middle"):
        _fit(name, _blobs(12)[0], 2, init="middle")


def _cases(offsets):
    """Return device, offset and init."""
    cases = []
    for device in ("cpu", "gpu"):
        marks = [pytest.mark.gpu] if device == "gpu" else []
        for offset in offsets:
            for init in INITS:
                cases.append(pytest.param(device, offset, init, marks=marks))
    return cases


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("device", "offset", "init"), _cases([0.0]))
def test_two_empty_clusters(lunar, device, name, offset, init):
    # Two distinct points can fill at most two of the four clusters, so in every step at least
    # two clusters are empty. Their mean would be 0 / 0.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    points = np.array([[5.0, -2.0], [9.0, 4.0]]) + offset
    X = np.repeat(points, [9, 3], axis=0)
    for seed in range(5):
        model = _fit(name, X, 4, seed=seed, init=init)
        _assert_consistent(model, X)
        centers = _centers(model)
        assert (centers >= points.min(axis=0) - 1e-6).all()
        assert (centers <= points.max(axis=0) + 1e-6).all()
        if name == "KMeans":
            assert model.inertia_ == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_centers_of_empty_clusters_are_samples(lunar, name):
    # The mean of X is 0 and all numbers are small integers, so equal centers are an exact tie. The
    # lowest one gets the samples, and the others stay empty.
    points = np.array([[-2.0, 4.0], [2.0, -4.0]])
    X = np.repeat(points, 5, axis=0)
    empty = []
    for seed in range(10):
        model = _fit(name, X, 4, seed=seed, max_iter=3)
        is_equal = _squared_distances(X, _centers(model)) == 0
        np.testing.assert_array_equal(_as_numpy(model.labels_), is_equal.argmax(axis=1))
        assert _squared_distances(_centers(model), points).min(axis=1).max() == 0
        empty.append(np.delete(_centers(model), _as_numpy(model.labels_), axis=0))
    # An empty cluster moves to a random sample, not always to the same one.
    assert len(np.unique(np.concatenate(empty), axis=0)) == 2


# ======================================================
# Steps of MiniBatchKMeans
# ======================================================
def test_cluster_without_samples_in_the_batch_keeps_its_center(lunar):
    # The first centers are the means of the four distant blobs. A batch of one sample moves one
    # of them to this sample.
    X, blob = _blobs(40, spread=0.01)
    means = np.stack([X[blob == j].mean(axis=0) for j in range(4)])
    moved = set()
    for seed in range(6):
        centers = _centers(_fit("MiniBatchKMeans", X, 4, seed=seed, batch_size=1, max_iter=1))
        nearest = _squared_distances(centers, means).argmin(axis=1)
        np.testing.assert_array_equal(np.sort(nearest), np.arange(4))
        changed = np.abs(centers - means[nearest]).max(axis=1) > 1e-9
        assert changed.sum() == 1
        assert _squared_distances(centers[changed], X).min() < 1e-20
        moved.add(int(nearest[changed][0]))
    assert len(moved) > 1


def test_center_is_the_mean_of_all_batches(lunar):
    # With one cluster the center is the mean of all n = 50 * 20 drawn samples, and its standard
    # deviation is std / sqrt(n). The mean of the last batch alone would be sqrt(50) times worse.
    X = np.random.default_rng(0).normal(size=(200, 3))
    errors = []
    for seed in range(20):
        model = _fit("MiniBatchKMeans", X, 1, seed=seed, batch_size=20, max_iter=50, tol=0.0)
        errors.append((_centers(model)[0] - X.mean(axis=0)) / X.std(axis=0))
    # The mean of 60 squares has a relative standard deviation of sqrt(2 / 60) = 0.18.
    ratio = 1000 * np.mean(np.square(errors))
    assert 0.4 < ratio < 1.8


# ======================================================
# Float32 and GPU
# ======================================================
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("device", "offset", "init"), _cases([0.0, 1e3, 1e4]))
def test_float32_inertia_with_offset(lunar, device, name, offset, init):
    # |x|^2 + |c|^2 - 2 x c subtracts numbers near 4e8 at the offset 1e4, where neighboring
    # float32 numbers differ by 32. The mean squared distance in iris is 0.5.
    X, n_clusters = _load("iris")
    X = single_precision(X + offset)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # Short fits of MiniBatchKMeans are enough here and save time on the GPU.
    options = {} if name == "KMeans" else {"max_iter": 50}
    model = _fit_best(name, X, n_clusters, init=init, **options)
    assert model.cluster_centers_.dtype == np.float32
    assert model.predict(tensor(X)).device == device
    # The stored centers are rounded to half a unit in the last place, 5e-4 at 1e4. This changes
    # a squared distance near 0.5 by less than 2 * sqrt(0.5) * 5e-4 * sqrt(4 features) = 1.4e-3.
    _assert_consistent(model, X, rtol=2e-3)
    assert model.inertia_ <= _QUALITY[name, init] * _best_inertia(X, n_clusters)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("name", NAMES)
def test_float32_labels_belong_to_the_stored_centers(lunar, name, device):
    # Adding the mean rounds the centers to multiples of 2**-7 at 1e5. Without clusters many samples
    # lie between two centers, and this rounding changes the nearest one.
    X = single_precision(4 * np.random.default_rng(0).uniform(size=(5000, 2)) + 1e5)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit(name, X, 8, max_iter=5)
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), _as_numpy(model.labels_))
    assigned = _squared_distances(X, _centers(model))[np.arange(len(X)), _as_numpy(model.labels_)]
    assert model.inertia_ == pytest.approx(assigned.sum(), rel=1e-5)


_OFFSET = 1e4
_ULP = float(np.spacing(np.float32(_OFFSET)))  # 2**-10
_MANY = 80_000


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)],
)
def test_float32_centers_of_many_samples(lunar, device):
    # The error of a float32 sum along axis 0 grows with the number of samples, see _column_mean.
    X, blob = _blobs(_MANY)
    X = single_precision(X + _OFFSET)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit("KMeans", X, 4, n_init=3, max_iter=20)
    labels, centers = _as_numpy(model.labels_), _centers(model)
    expected = np.stack([X[labels == j].mean(axis=0) for j in range(4)])
    np.testing.assert_allclose(centers, expected, rtol=0, atol=_ULP)
    # The blobs are far from each other, so these are the right clusters.
    assert model.inertia_ <= 1.001 * _squared_distances(X, expected).min(axis=1).sum()
    assert all(np.mean(labels[blob == j] == labels[j]) > 0.999 for j in range(4))
    _assert_consistent(model, X, rtol=1e-3)


def test_float32_mini_batches_match_float64(lunar):
    # The same seed gives the same batches, so only rounding differs.
    X = single_precision(_blobs(4000)[0] + _OFFSET)
    options = {"batch_size": 1000, "max_iter": 40, "tol": 0.0}
    expected = _fit("MiniBatchKMeans", X, 4, **options)
    lunar.set_dtype("float32")
    model = _fit("MiniBatchKMeans", X, 4, **options)
    np.testing.assert_allclose(_centers(model), _centers(expected), rtol=0, atol=_ULP)
    assert np.mean(_as_numpy(model.labels_) == _as_numpy(expected.labels_)) > 0.999
    assert model.inertia_ == pytest.approx(expected.inertia_, rel=1e-3)
