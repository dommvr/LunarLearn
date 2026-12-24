"""sample_weight in fit and max_features of both decision trees (D-139, D-156).

A split minimizes the impurity weighted by the sample weights, and leaves hold weighted means
or class shares. min_samples_split and min_samples_leaf count samples, not weights. All of this
is as in scikit-learn. max_features draws the candidate features separately in every node.
"""

import numpy as np
import pytest

from tests.helpers import _as_numpy
from tests.ml.tree.tree_checks import (
    CLASSIFIER,
    NAMES,
    REGRESSOR,
    assert_same_tree,
    build,
    data,
    features,
    fit,
    new_points,
    nodes,
    reference,
    structure,
    tensor,
)

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_weights = pytest.mark.xfail(strict=True, reason="K-668")
_max_features = pytest.mark.xfail(strict=True, reason="K-666")


def _fractional(n):
    return np.random.default_rng(104).uniform(0.1, 3, n)


# ======================================================
# sample_weight
# ======================================================
@_weights
@pytest.mark.parametrize(
    "kwargs",
    [{"max_depth": 3}, {"min_samples_leaf": 7}, {"max_depth": 4, "min_samples_split": 40}],
    ids=lambda kwargs: "-".join(f"{name}={value}" for name, value in kwargs.items()),
)
@pytest.mark.parametrize("name", NAMES)
def test_fractional_weights_match_sklearn(lunar, name, kwargs):
    X, y = data(name)
    weights = _fractional(len(X))
    expected = reference(name, X, y, weights, **kwargs)
    points = new_points()
    # Only the ratios of the weights matter.
    for scale in (1, 1e-3, 1e4):
        model = build(name, **kwargs)
        model.fit(tensor(X), tensor(y), sample_weight=tensor(scale * weights))
        assert_same_tree(model, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        _as_numpy(model.predict(tensor(points))), expected.predict(points), rtol=1e-9
    )


@_weights
@pytest.mark.parametrize("name", NAMES)
def test_whole_weights_repeat_samples(lunar, name):
    X, y = data(name)
    weights = np.random.default_rng(0).integers(0, 4, len(X))
    expected = reference(name, np.repeat(X, weights, axis=0), np.repeat(y, weights), max_depth=3)
    # The third positional argument, as in scikit-learn. Integers, lists and columns are fine.
    for values in (tensor(weights), weights.astype(np.float64), weights.tolist()):
        assert_same_tree(fit(name, X, y, values, max_depth=3), expected, rtol=1e-10, atol=1e-10)


@_weights
@pytest.mark.parametrize("name", NAMES)
def test_equal_weights_change_nothing(lunar, name):
    X, y = data(name)
    expected = structure(fit(name, X, y, max_depth=4))
    for weights in (None, np.ones(len(X)), np.full(len(X), 0.25)):
        assert structure(fit(name, X, y, weights, max_depth=4)) == expected


@_weights
@pytest.mark.parametrize("name", NAMES)
def test_zero_weight_removes_the_sample(lunar, name):
    # The samples with weight 0 have extreme features and wrong targets. They must not move a
    # threshold, and they do not count for min_samples_split and min_samples_leaf.
    X, y = np.array([0.0, 1, 2, 3, 4, 5]), np.array([0, 0, 0, 1, 1, 1])
    X_all = np.concatenate([X, [2.4, 2.6, -50, 50]])[:, None]
    y_all, weights = np.append(y, [1, 0, 1, 0]), np.repeat([1.0, 0.0], [6, 4])
    for kwargs in ({}, {"min_samples_split": 6}, {"min_samples_leaf": 3}):
        model = fit(name, X_all, y_all, weights, **kwargs)
        assert structure(model) == [(0, 2.5), None, None]
        assert_same_tree(model, reference(name, X_all, y_all, weights, **kwargs))
    for kwargs in ({"min_samples_split": 7}, {"min_samples_leaf": 4}):
        assert structure(fit(name, X_all, y_all, weights, **kwargs)) == [None]


@_weights
def test_class_with_zero_weight_keeps_its_column(lunar):
    # A bootstrap sample can miss a class. The columns of all trees must still agree.
    X, y = np.arange(6.0)[:, None], np.array([2, 2, 5, 5, 9, 9])
    weights = np.array([1.0, 1, 0, 0, 1, 1])
    expected = reference(CLASSIFIER, X, y, weights)
    model = fit(CLASSIFIER, X, y, weights)
    np.testing.assert_array_equal(_as_numpy(model.classes_), [2, 5, 9])
    probabilities = _as_numpy(model.predict_proba(tensor(X)))
    np.testing.assert_array_equal(probabilities, expected.predict_proba(X))


@_weights
@pytest.mark.parametrize("name", NAMES)
def test_limits_count_samples_and_not_weights(lunar, name):
    X, y = np.arange(4.0)[:, None], np.array([0, 1, 1, 1])
    weights = np.array([100.0, 0.01, 0.01, 0.01])
    assert structure(fit(name, X, y, weights, min_samples_split=4)) == [(0, 0.5), None, None]
    assert structure(fit(name, X, y, weights, min_samples_split=5)) == [None]
    model = fit(name, X, y, weights, min_samples_leaf=2)
    assert structure(model) == [(0, 1.5), None, None]


@_weights
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_weights_and_targets_with_offset(lunar, request, device):
    # Targets must be centered with weights too, see test_float32_targets_with_offset (K-665).
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    X, y = data(REGRESSOR, n=60)
    weights = _fractional(60)
    kwargs = {"max_depth": 3, "min_samples_leaf": 5}
    expected = reference(REGRESSOR, X, y, weights, **kwargs)
    model = fit(REGRESSOR, X, y + 1e4, tensor(weights), **kwargs)
    assert features(model) == [f for f in expected.tree_.feature if f >= 0]
    predictions = _as_numpy(model.predict(tensor(X))).astype(np.float64)
    np.testing.assert_allclose(predictions - 1e4, expected.predict(X), rtol=0, atol=4 * 2.0**-10)


_WRONG_WEIGHTS = {
    "negative": [1, 1, -0.5, 1, 1, 1],
    "nan": [1, 1, np.nan, 1, 1, 1],
    "inf": [1, 1, np.inf, 1, 1, 1],
    "zero-sum": [0.0] * 6,
    "short": [1.0] * 5,
    "long": [1.0] * 7,
    "empty": [],
    "scalar": 1.0,
    "row": [[1.0] * 6],
    "two-columns": [[1.0, 1.0]] * 6,
    "3d": [[[1.0]]] * 6,
}


@_weights
@pytest.mark.parametrize("weights", _WRONG_WEIGHTS.values(), ids=_WRONG_WEIGHTS)
@pytest.mark.parametrize("name", NAMES)
def test_wrong_weights(lunar, name, weights):
    X, y = np.arange(6.0)[:, None], np.array([0, 0, 0, 1, 1, 1])
    for make in (tensor, np.array):
        with pytest.raises(ValueError, match="sample_weight"):
            build(name).fit(X, y, sample_weight=make(weights))


@_weights
@pytest.mark.parametrize("name", NAMES)
def test_fit_keeps_the_weights(lunar, name):
    X, y = data(name)
    values = _fractional(len(X))
    weights = tensor(values, requires_grad=True)
    model = fit(name, X, y, weights, max_depth=2)
    np.testing.assert_array_equal(weights.data, values)
    assert weights.grad is None
    expected = _as_numpy(model.predict(tensor(X)))
    weights.data[:] = 1
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), expected)


@_weights
@pytest.mark.gpu
@pytest.mark.parametrize("name", NAMES)
def test_weights_gpu(lunar, gpu, name):
    lunar.set_dtype("float32")
    X, y = data(name, n=60)
    weights = _fractional(60)
    weights[::9] = 0
    kwargs = {"max_depth": 3, "min_samples_leaf": 5}
    expected = reference(name, X, y, weights, **kwargs)
    on_cpu = tensor(weights)
    lunar.use_gpu(warmup=False)
    for make in (tensor, gpu.asarray, np.ndarray.tolist):
        model = fit(name, X, y, make(weights), **kwargs)
        assert_same_tree(model, expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(RuntimeError, match=r"sample_weight.*(\.to\(|use_[cg]pu)"):
        fit(name, X, y, on_cpu)


# ======================================================
# max_features
# ======================================================
def _ranked():
    """Return data in which every feature gives a worse best split than the one before it."""
    # Feature k has the classes in order, except that k samples of class 1 come first.
    n = 40
    y = np.repeat([0, 1], n // 2)
    X = np.stack([np.arange(float(n))] * 8, axis=1)
    for k in range(8):
        X[n - k :, k] -= 2 * n
    return X, y


@pytest.mark.parametrize("name", NAMES)
def test_ranked_features(lunar, name):
    # test_number_of_candidates needs this order: among features k, ..., 7 the best one is k.
    X, y = _ranked()
    for k in range(7):
        reference(name, X[:, k:], y, max_depth=1)  # no ties
        for order in (range(k, 8), range(7, k - 1, -1)):
            model = fit(name, X[:, list(order)], y, max_depth=1)
            assert [order[f] for f in features(model)] == [k]


@_max_features
@pytest.mark.parametrize(
    ("max_features", "count"),
    [
        (None, 8), (1, 1), (3, 3), (8, 8), (100, 8),
        (0.01, 1), (0.3, 2), (0.5, 4), (1.0, 8), ("sqrt", 2), ("log2", 3),
    ],
)
def test_number_of_candidates(lunar, max_features, count):
    # The best of `count` different candidates is never one of the last count - 1 features, and
    # all the others can be the best one. The rarest result has a probability of at least 1/70,
    # so 500 trees miss it with a probability below 1e-3.
    X, y = map(tensor, _ranked())
    model = build(REGRESSOR, max_depth=1, max_features=max_features)
    lunar.set_seed(0)
    trees = 500 if count < 8 else 20
    used = [model.fit(X, y).root.feature for _ in range(trees)]
    assert set(used) == set(range(8 - count + 1))
    # Feature 0 wins whenever it is drawn, with probability count / 8. Allow 5 standard errors.
    share = count / 8
    error = 5 * np.sqrt(share * (1 - share) / trees)
    assert used.count(0) / trees == pytest.approx(share, abs=error + 1e-12)


@_max_features
@pytest.mark.parametrize("name", NAMES)
def test_every_node_draws_its_features(lunar, name):
    X, y = data(name)
    for seed in range(5):
        lunar.set_seed(seed)
        model = fit(name, X, y, max_features=1)
        # A full tree has tens of nodes. One draw per tree would give a single feature.
        assert set(features(model)) == {0, 1, 2}
        np.testing.assert_allclose(_as_numpy(model.predict(tensor(X))), y, rtol=1e-12)


@_max_features
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_seed_decides_the_tree(lunar, request, name, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    X, y = data(name, n=40)

    def tree(seed):
        lunar.set_seed(seed)
        return structure(fit(name, X, y, max_features=1, max_depth=3))

    first = tree(3)
    assert tree(3) == first
    assert any(tree(seed) != first for seed in range(4, 8))


@_max_features
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_all_features_use_no_random_numbers(lunar, request, name, device):
    from lunarlearn.core.backend import backend

    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    X, y = data(name, n=40)

    def next_numbers(**kwargs):
        lunar.set_seed(0)
        if kwargs:
            fit(name, X, y, max_depth=2, **kwargs)
        # The host generator and the generator of the active device.
        return np.append(np.random.rand(3), _as_numpy(backend.xp.random.rand(3)))

    expected = next_numbers()
    np.testing.assert_array_equal(next_numbers(max_features=None), expected)
    assert not np.array_equal(next_numbers(max_features=1), expected)


@_max_features
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("max_features", [0.0, 1.5, -0.5, "half"])
def test_wrong_max_features(lunar, name, max_features):
    X, y = data(name, n=20)
    with pytest.raises(ValueError, match="max_features"):
        fit(name, X, y, max_features=max_features)


@_max_features
@pytest.mark.parametrize("name", NAMES)
def test_max_features_with_weights(lunar, name):
    # Both arguments together: candidates are compared by weighted impurity.
    X, y = data(name)
    weights = _fractional(len(X))
    expected = reference(name, X, y, weights, max_depth=3)
    assert_same_tree(
        fit(name, X, y, weights, max_depth=3, max_features=3), expected, rtol=1e-9, atol=1e-10
    )
    lunar.set_seed(0)
    model = fit(name, X, y, weights, max_depth=3, max_features=1)
    assert len(nodes(model)) > 7
