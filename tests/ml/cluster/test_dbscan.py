"""DBSCAN against scikit-learn: the labels are the same, including the numbers of the clusters."""

import numpy as np
import pytest
from sklearn import cluster as sk
from sklearn import datasets

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _build(**kwargs):
    from lunarlearn.ml.cluster import DBSCAN

    return DBSCAN(**kwargs)


def _fit(X, **kwargs):
    from lunarlearn.core import Tensor

    return _build(**kwargs).fit(Tensor(X))


def _use(lunar, request, device, dtype="float32"):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)


def _check(lunar, X, reference_X=None, **kwargs):
    """Compare all attributes with scikit-learn, which gets float64 data."""
    from lunarlearn.core.backend import backend

    model = _fit(X, **kwargs)
    expected = sk.DBSCAN(**kwargs).fit(X if reference_X is None else reference_X)
    for name in ("labels_", "core_sample_indices_", "components_"):
        assert isinstance(getattr(model, name), backend.xp.ndarray), name
    assert model.labels_.dtype == model.core_sample_indices_.dtype == np.int64
    np.testing.assert_array_equal(_as_numpy(model.labels_), expected.labels_)
    np.testing.assert_array_equal(_as_numpy(model.core_sample_indices_), expected.core_sample_indices_)
    assert model.components_.dtype == backend.DTYPE
    np.testing.assert_array_equal(
        _as_numpy(model.components_),
        np.asarray(X, dtype=np.dtype(backend.DTYPE))[expected.core_sample_indices_],
    )
    return expected.labels_


def _noisy(name, n=300):
    X = {
        "moons": lambda: datasets.make_moons(n, noise=0.08, random_state=0)[0],
        "circles": lambda: datasets.make_circles(n, noise=0.05, factor=0.5, random_state=0)[0],
        "blobs": lambda: datasets.make_blobs(n, centers=5, cluster_std=0.6, random_state=0)[0] / 5,
        "blobs-6d": lambda: datasets.make_blobs(n, 6, centers=4, cluster_std=0.5, random_state=1)[0] / 5,
    }[name]()
    noise = np.random.default_rng(0).uniform(X.min(axis=0), X.max(axis=0), size=(n // 10, X.shape[1]))
    return np.random.default_rng(1).permutation(np.concatenate([X, noise]))


# ======================================================
# Clusters
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["moons", "circles", "blobs", "blobs-6d"])
def test_matches_sklearn(lunar, request, name, device):
    _use(lunar, request, device, "float32" if device == "gpu" else "float64")
    X = _noisy(name)
    found = set()
    for eps in (0.08, 0.15, 0.3):
        for min_samples in (1, 5, 12):
            labels = _check(lunar, X, eps=eps, min_samples=min_samples)
            found.add((labels.max() + 1, (labels == -1).any()))
    assert len(found) > 4  # the parameters give really different clusters


def test_default_parameters(lunar):
    model, expected = _build(), sk.DBSCAN()
    assert (model.eps, model.min_samples) == (expected.eps, expected.min_samples) == (0.5, 5)
    assert model.labels_ is None and model.core_sample_indices_ is None and model.components_ is None
    _check(lunar, 5 * _noisy("blobs"))


@pytest.mark.parametrize("device", _DEVICES)
def test_long_chain_in_random_order(lunar, request, device):
    # Every point has only two neighbors, so the ends are 400 steps apart. Clusters are numbered
    # by their lowest index, which belongs to a random place of the chain.
    _use(lunar, request, device)
    X = np.concatenate([np.arange(400.0), 1000 + np.arange(300.0), [5000.0]])
    X = np.random.default_rng(5).permutation(X)[:, None]
    labels = _check(lunar, X, eps=1.0, min_samples=2)
    assert labels.max() == 1 and (labels == -1).sum() == 1


def _between_two_clusters(border_first=False):
    # Both groups have four points within 0.2. The point 0 has one neighbor in each of them.
    left, right = [-1.0, -1.1, -1.2, -1.15], [1.0, 1.1, 1.2, 1.15]
    X = [0.0, *right, *left] if border_first else [*right, *left, 0.0]
    return np.array(X)[:, None]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("border_first", [False, True])
def test_border_point_between_two_clusters(lunar, request, border_first, device):
    # It has 3 neighbors with itself, too few to join the clusters. It gets the lower number.
    _use(lunar, request, device)
    X = _between_two_clusters(border_first)
    labels = _check(lunar, X, eps=1.05, min_samples=4)
    assert labels.max() == 1
    assert labels[0 if border_first else -1] == 0


def test_border_points_do_not_extend_a_cluster(lunar):
    # 0.0 and 0.1 are core points. 1.0 reaches 0.1, and 1.9 reaches only 1.0, so it is noise.
    X = np.array([0.0, 0.05, 0.1, -0.1, 1.0, 1.9])[:, None]
    labels = _check(lunar, X, eps=0.92, min_samples=4)
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, -1])


def test_min_samples_counts_the_point_itself(lunar):
    X = np.array([0.0, 1.0, 2.0, 10.0, 11.0])[:, None]
    np.testing.assert_array_equal(_check(lunar, X, eps=1.0, min_samples=3), [0, 0, 0, -1, -1])
    np.testing.assert_array_equal(_check(lunar, X, eps=1.0, min_samples=2), [0, 0, 0, 1, 1])


@pytest.mark.parametrize("device", _DEVICES)
def test_only_noise_and_one_cluster(lunar, request, device):
    _use(lunar, request, device)
    X = _noisy("moons", 50)
    noise = _fit(X, eps=1e-3, min_samples=2)
    np.testing.assert_array_equal(_as_numpy(noise.labels_), np.full(len(X), -1))
    assert noise.core_sample_indices_.shape == (0,) and noise.components_.shape == (0, 2)
    for eps in (10.0, 1e30):
        np.testing.assert_array_equal(_as_numpy(_fit(X, eps=eps).labels_), np.zeros(len(X)))
    # Every point is its own neighbor, so with min_samples=1 it is a cluster.
    np.testing.assert_array_equal(
        _as_numpy(_fit(X, eps=1e-30, min_samples=1).labels_), np.arange(len(X))
    )
    np.testing.assert_array_equal(_as_numpy(_fit(X[:1], min_samples=1).labels_), [0])


@pytest.mark.parametrize("device", _DEVICES)
def test_duplicates(lunar, request, device):
    _use(lunar, request, device)
    X = np.repeat([[0.3, 7.1], [2.7, -1.9], [5.5, 0.1]], [6, 3, 5], axis=0)
    labels = _check(lunar, X, eps=0.1, min_samples=5)
    np.testing.assert_array_equal(np.unique(labels), [-1, 0, 1])
    np.testing.assert_array_equal(_as_numpy(_fit(np.full((7, 2), 0.1)).labels_), np.zeros(7))


# ======================================================
# Accuracy
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("offset", [0.0, 0.25, 1e4])
def test_points_exactly_at_eps(lunar, request, offset, dtype, device):
    # Distances 0.5, 1 and 5 (a 3-4-5 triangle) are exact. The mean of the points is not, so
    # subtracting it would round the distances to both sides of eps.
    _use(lunar, request, device, dtype)
    rng = np.random.default_rng(2)
    grid = np.array(list(np.ndindex(9, 9)), dtype=np.float64)[rng.permutation(81)[:47]]
    for eps, scale in ((0.5, 0.5), (1.0, 1.0)):
        for min_samples in (2, 3, 4):
            labels = _check(lunar, offset + scale * grid, eps=eps, min_samples=min_samples)
            assert len(np.unique(labels)) > 1
    triangle = offset + np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [9.0, 12.25]])
    np.testing.assert_array_equal(_check(lunar, triangle, eps=5.0, min_samples=2), [0, 0, 0, -1])


@pytest.mark.parametrize("device", _DEVICES)
def test_float32_with_offset(lunar, request, device):
    # Multiples of 1/64 stay exact in float32 after adding 1e4.
    _use(lunar, request, device)
    X = np.round(64 * _noisy("moons")) / 64
    expected = sk.DBSCAN(eps=0.15).fit(X).labels_
    assert expected.max() > 0
    np.testing.assert_array_equal(_as_numpy(_fit(X + 1e4, eps=0.15).labels_), expected)


@pytest.mark.parametrize("scale", [2.0**-90, 2.0**90])
def test_unit_of_float32_data(lunar, scale):
    # The squares of these numbers are 0 or infinity in float32.
    lunar.set_dtype("float32")
    X = _noisy("moons")
    expected = sk.DBSCAN(eps=0.15).fit(X).labels_
    np.testing.assert_array_equal(_fit(scale * X, eps=scale * 0.15).labels_, expected)


@pytest.mark.parametrize("step", [1, -1])
def test_neighbors_seen_from_one_side_only(lunar, monkeypatch, step):
    # The distances (i, j) and (j, i) can come from different blocks and round to different sides
    # of eps. The two points are still connected, and the search for components must end.
    from lunarlearn.ml.cluster import dbscan

    calls = []

    def one_sided(A, B):
        calls.append(1)
        assert len(calls) < 20, "the search for components does not end"
        difference = B[:, 0] - A[:, 0][:, None]
        same_chain = (A[:, 0][:, None] < 4) == (B[:, 0] < 4)
        return np.where((difference == 0) | (difference == step) & same_chain, 0.0, 2.0)

    monkeypatch.setattr(dbscan, "_squared_distances", one_sided)
    components = dbscan._connected_components(np.arange(7.0)[:, None], 1.0)
    np.testing.assert_array_equal(components, [0, 0, 0, 0, 1, 1, 1])


# ======================================================
# Blocks
# ======================================================
@pytest.mark.parametrize("name", ["moons", "blobs"])
def test_block_size_does_not_change_the_result(lunar, monkeypatch, name):
    from lunarlearn.ml.cluster import dbscan

    X, original, sizes = _noisy(name, 100), dbscan._squared_distances, []

    def recorded(A, B):
        sizes.append(len(A) * len(B))
        return original(A, B)

    monkeypatch.setattr(dbscan, "_squared_distances", recorded)
    results = []
    for block_size in (1, 1000, 2**22):
        monkeypatch.setattr(dbscan, "_CPU_BLOCK_SIZE", block_size)
        sizes.clear()
        results.append(_fit(X, eps=0.2, min_samples=4))
        # Never the whole matrix, but at least one row.
        assert max(sizes) <= max(block_size, len(X))
    for model in results[1:]:
        np.testing.assert_array_equal(model.labels_, results[0].labels_)
        np.testing.assert_array_equal(model.core_sample_indices_, results[0].core_sample_indices_)


# ======================================================
# Interface
# ======================================================
def test_fit_predict_returns_the_labels(lunar):
    X = _noisy("moons", 60)
    for y in (None, np.zeros(3)):
        model = _build(eps=0.3)
        result = model.fit_predict(X, y)
        assert isinstance(result, lunar.Tensor) and result.dtype == np.int64
        np.testing.assert_array_equal(result.numpy(), sk.DBSCAN(eps=0.3).fit_predict(X))
        result.data[:] = 7  # the model keeps its own labels
        assert (model.labels_ != 7).all()


def test_predict_explains_the_alternative(lunar):
    X = _noisy("moons", 60)
    for model in (_build(), _fit(X)):
        with pytest.raises(NotImplementedError, match="fit_predict"):
            model.predict(X)


@pytest.mark.parametrize("kwargs", [
    {"eps": 0}, {"eps": -0.5}, {"eps": float("nan")}, {"eps": float("inf")},
    {"min_samples": 0}, {"min_samples": -3}, {"min_samples": 2.5},
], ids=str)
def test_wrong_parameters(lunar, kwargs):
    assert_rejects(_build(**kwargs).fit, np.eye(3))


def test_failed_fit_keeps_the_model(lunar):
    model = _fit(_noisy("moons", 60), eps=0.3)
    labels = model.labels_.copy()
    assert_rejects(model.fit, np.array([[1.0], [np.nan]]))
    np.testing.assert_array_equal(model.labels_, labels)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", ["rounded", "outlier", "tiny", "grid"])
@pytest.mark.xfail(strict=True, reason="K-1000")
def test_extreme_coordinates(lunar, request, device, case):
    _use(lunar, request, device)
    values, eps = {
        "rounded": ([0, 0.1e38, 2.9e38, 3e38], 2e37),
        "outlier": ([-2e38] + [2e38, 2.1e38] * 5, 2e37),
        "tiny": ([0, 1e-30, 8e-30, 9e-30], 2e-30),
        "grid": (np.array([-15, -14, 12, 13, 14]) * 2.0**124, 2.0**124),
    }[case]
    X = np.column_stack((np.full(len(values), 3e38), values)).astype(np.float32)
    # Drop the constant coordinate for the oracle to avoid cancellation in its dot products.
    labels = _check(lunar, X, X[:, 1:].astype(np.float64), eps=eps, min_samples=2)
    assert np.unique(labels).size == 2
