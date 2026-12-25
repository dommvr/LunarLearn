"""Nearest neighbors against scikit-learn.

The neighbors are visible without private methods: if every training sample has its own class,
predict_proba is 1/k for the neighbors and 0 for the other samples.
"""

import numpy as np
import pytest
from sklearn import neighbors as sk

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import single_precision, tensor

CLASSIFIER, REGRESSOR = "KNNClassifier", "KNNRegressor"
_N = 40
_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _fit(name, X, y, n_neighbors):
    from lunarlearn.ml import neighbors

    return getattr(neighbors, name)(n_neighbors=n_neighbors).fit(tensor(X), tensor(y))


def _output(model, X, method="predict"):
    return np.array(_as_numpy(getattr(model, method)(tensor(X))))


def _data(offset=0.0):
    """Return training points (40, 3), queries (30, 3) and labels, exact in float32."""
    rng = np.random.default_rng(0)
    X, points = rng.normal(size=(_N, 3)), rng.normal(size=(30, 3))
    y = np.array([-4, 1, 9])[np.digitize(X[:, 0] + 0.5 * rng.normal(size=_N), [-0.5, 0.6])]
    return single_precision(X + offset), single_precision(points + offset), y


def _neighbors(X, points, k):
    """Return True for the k neighbors (n_query, n_train), and require distances without ties."""
    distances = np.sqrt(((points[:, None] - X[None]) ** 2).sum(axis=2))
    if k < len(X):
        ordered = np.sort(distances, axis=1)
        assert (ordered[:, k] - ordered[:, k - 1]).min() > 1e-4, "The reference has a near tie"
    index = sk.NearestNeighbors(n_neighbors=k).fit(X).kneighbors(points, return_distance=False)
    return (index[:, :, None] == np.arange(len(X))).any(axis=1)


@pytest.mark.parametrize("k", [1, 5, _N])
def test_neighbors_match_sklearn(lunar, k):
    X, points, _ = _data()
    actual = _output(_fit(CLASSIFIER, X, np.arange(_N), k), points, "predict_proba")
    np.testing.assert_allclose(actual, _neighbors(X, points, k) / k, rtol=1e-12)


@pytest.mark.parametrize("k", [1, 5, _N])
def test_classifier_matches_sklearn(lunar, k):
    X, points, y = _data()
    expected = sk.KNeighborsClassifier(n_neighbors=k).fit(X, y)
    model = _fit(CLASSIFIER, X, y, k)
    np.testing.assert_array_equal(_as_numpy(model.classes_), expected.classes_)
    for values in (points, X):
        np.testing.assert_allclose(
            _output(model, values, "predict_proba"), expected.predict_proba(values), rtol=1e-12
        )
        np.testing.assert_array_equal(_output(model, values), expected.predict(values))


@pytest.mark.parametrize("k", [1, 5, _N])
def test_regressor_matches_sklearn(lunar, k):
    X, points, _ = _data()
    y = np.random.default_rng(1).normal(size=_N)
    expected = sk.KNeighborsRegressor(n_neighbors=k).fit(X, y)
    model = _fit(REGRESSOR, X, y, k)
    for values in (points, X):
        np.testing.assert_allclose(_output(model, values), expected.predict(values), rtol=1e-12)


def test_default_n_neighbors(lunar):
    from lunarlearn.ml.neighbors import KNNClassifier, KNNRegressor

    assert KNNClassifier().n_neighbors == KNNRegressor().n_neighbors == 5


@pytest.mark.parametrize("device", _DEVICES)
def test_equal_votes_give_the_smallest_class(lunar, device):
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    X, point = np.array([0.0, 1.0, 3.0, 7.0])[:, None], np.array([[-1.0]])
    # Each of the k nearest samples has another class, and the nearest one not the smallest.
    for y, k, expected in (([5, 2, 8, 2], 2, 2), ([8, 5, 2, 5], 3, 2), ([9, -1, 9, 4], 2, -1)):
        model = _fit(CLASSIFIER, X, np.array(y), k)
        probabilities = _output(model, point, "predict_proba")[0]
        votes = np.isin(np.unique(y), y[:k]) / k
        np.testing.assert_allclose(probabilities, votes, rtol=1e-6)
        np.testing.assert_array_equal(_output(model, point), [expected])


@pytest.mark.parametrize("offset", [0.0, 1e4])
@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_finds_the_same_neighbors(lunar, device, name, offset):
    # |x|^2 + |c|^2 - 2 x c of points near 1e4 subtracts numbers near 6e8, where the step of
    # float32 is 64. The squared distances are about 1, so the data must be centered first.
    X, points, _ = _data(offset)
    k = 5
    expected = _neighbors(X, points, k) / k
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    if name == CLASSIFIER:
        model, method = _fit(name, X, np.arange(_N), k), "predict_proba"
    else:
        y = np.random.default_rng(1).normal(size=_N)
        model, method, expected = _fit(name, X, y, k), "predict", expected @ y
    assert getattr(model, method)(tensor(points)).device == device
    np.testing.assert_allclose(_output(model, points, method), expected, rtol=0, atol=1e-6)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "scale",
    [
        1.0,
        *(
            pytest.param(scale, marks=pytest.mark.xfail(strict=True, reason="K-772"))
            for scale in (1e-25, 1e19, 1e20, 1e30)
        ),
    ],
)
def test_float32_in_other_units(lunar, scale, device, name):
    # A unit does not change the order of the distances, but their squares leave the range of
    # float32 for features above 1e19 or below 1e-22.
    X, points, y = _data()
    X, points = single_precision(scale * X), single_precision(scale * points)
    method = "predict"
    if name == CLASSIFIER:
        expected, method = sk.KNeighborsClassifier().fit(X, y), "predict_proba"
    else:
        y = np.random.default_rng(1).normal(size=_N)
        expected = sk.KNeighborsRegressor().fit(X, y)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit(name, X, y, 5)
    # The mean alone is a query much smaller than the training data.
    for values in (points, X, X.mean(axis=0, keepdims=True)):
        np.testing.assert_allclose(
            _output(model, values, method), getattr(expected, method)(values), rtol=0, atol=1e-6
        )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("far", [1e12, 1e25, 1e37])
def test_far_query_does_not_change_the_others(lunar, far, device):
    # One factor for the whole batch, chosen for the far query, would turn the squares of the
    # other ones into 0.
    X, points, _ = _data()
    expected = _neighbors(X, points, 5) / 5
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = _fit(CLASSIFIER, X, np.arange(_N), 5)
    actual = _output(model, np.concatenate([far * points[:1], points]), "predict_proba")
    np.testing.assert_allclose(actual[1:], expected, rtol=0, atol=1e-6)
    assert actual[0].sum() == pytest.approx(1)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("train", "query"),
    [
        pytest.param(1.0, 1e25, marks=pytest.mark.xfail(strict=True, reason="K-772")),
        pytest.param(1e-20, 1e30, marks=pytest.mark.xfail(strict=True, reason="K-772")),
        (0.0, 1e10),
    ],
)
def test_query_much_larger_than_the_training_data(lunar, train, query):
    # All samples are then equally far, so any of them can be chosen. NumPy reports infinity in
    # the distances as a warning.
    X, points, _ = _data()
    lunar.set_dtype("float32")
    model = _fit(CLASSIFIER, train * X, np.arange(_N), 5)
    probabilities = _output(model, query * points, "predict_proba")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-6)


@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
@pytest.mark.parametrize("n_neighbors", [0, -2, _N + 1])
def test_wrong_n_neighbors(lunar, name, n_neighbors):
    # The contract does not say which call checks the number, only that no prediction appears.
    X, points, y = _data()

    def use():
        _fit(name, X, y, n_neighbors).predict(tensor(points))

    assert_rejects(use)
    with pytest.raises(ValueError, match="n_neighbors"):
        use()


@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
@pytest.mark.parametrize("change", [-3, 3])
@pytest.mark.parametrize("device", _DEVICES)
def test_different_lengths(lunar, device, change, name):
    # CuPy wraps indices around instead of raising IndexError, so a GPU model would use the
    # target of a wrong sample. Too many targets are ignored on both devices.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    X, _, y = _data()
    assert_rejects(_fit, name, X, np.resize(y, _N + change), 3)


def test_one_class_is_certain(lunar):
    # Nearest neighbors accept one class (D-156).
    X, points, _ = _data()
    model = _fit(CLASSIFIER, X, np.full(_N, 4), 3)
    np.testing.assert_array_equal(_output(model, points, "predict_proba"), np.ones((30, 1)))
    np.testing.assert_array_equal(_output(model, points), np.full(30, 4))
