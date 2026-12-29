"""Splits, stopping rules and predictions of both decision trees against scikit-learn.

The best split of a node has the lowest impurity (Gini or variance) of its children, weighted
by their samples. Ties go to the first feature and then to the lowest threshold. This is a rule
of this library, because scikit-learn visits the features in a random order.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn import tree as sk

from tests.helpers import _as_numpy
from tests.ml.tree.tree_checks import (
    CLASSIFIER,
    NAMES,
    REGRESSOR,
    assert_same_tree,
    data,
    features,
    fit,
    leaf_impurity,
    leaf_numbers,
    new_points,
    nodes,
    parity,
    reference,
    single_precision,
    structure,
    tensor,
)

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _use(lunar, device):
    if device == "gpu":
        lunar.use_gpu(warmup=False)


# ======================================================
# scikit-learn
# ======================================================
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 1},
        {"max_depth": 2},
        {"max_depth": 3},
        {"max_depth": 4},
        # Nodes of 2 or 3 samples nearly always have ties.
        {"max_depth": 5, "min_samples_leaf": 5},
        {"min_samples_leaf": 5},
        {"min_samples_leaf": 20},
        {"min_samples_split": 40},
        {"max_depth": 4, "min_samples_split": 30, "min_samples_leaf": 7},
    ],
    ids=lambda kwargs: "-".join(f"{name}={value}" for name, value in kwargs.items()),
)
@pytest.mark.parametrize("name", NAMES)
def test_matches_sklearn(lunar, name, kwargs):
    X, y = data(name)
    expected = reference(name, X, y, **kwargs)
    model = fit(name, X, y, **kwargs)
    assert_same_tree(model, expected)
    points = new_points()
    np.testing.assert_allclose(
        _as_numpy(model.predict(tensor(points))), expected.predict(points), rtol=1e-12
    )
    if name == CLASSIFIER:
        probabilities = _as_numpy(model.predict_proba(tensor(points)))
        np.testing.assert_allclose(probabilities, expected.predict_proba(points), atol=1e-12)


def test_unlimited_regressor_matches_sklearn(lunar):
    # With one feature a node of two samples has only one split, so even a full tree has no ties.
    X, y = data(REGRESSOR, n=80)
    X = X[:, :1]
    expected = reference(REGRESSOR, X, y)
    model = fit(REGRESSOR, X, y)
    assert expected.get_n_leaves() == 80
    assert_same_tree(model, expected)
    np.testing.assert_allclose(_as_numpy(model.predict(tensor(X))), y, rtol=1e-12)


@pytest.mark.parametrize("max_depth", [1, 2, 3, 4, 5, None])
@pytest.mark.parametrize("name", NAMES)
def test_impurity_on_real_data(lunar, name, max_depth):
    # Iris has many equal values and ties. A tie can change the next levels, so the result must
    # be one of the trees that scikit-learn builds with different orders of features.
    X, y = (datasets.load_iris if name == CLASSIFIER else datasets.load_diabetes)(return_X_y=True)
    X = single_precision(X)
    seeds = range(20 if name == CLASSIFIER else 5)
    possible = [
        leaf_impurity(
            name, getattr(sk, name)(max_depth=max_depth, random_state=seed).fit(X, y).apply(X), y
        )
        for seed in seeds
    ]
    model = fit(name, X, y, max_depth=max_depth)
    leaves = leaf_numbers(model, X)
    actual = leaf_impurity(name, leaves, y)
    scale = 1 if name == CLASSIFIER else y.var()
    assert np.abs(actual - np.array(possible)).min() <= 1e-10 * scale
    if max_depth is None:
        assert actual == pytest.approx(0, abs=1e-12)

    # predict agrees with the leaves found by the test.
    method = model.predict_proba if name == CLASSIFIER else model.predict
    values = _as_numpy(method(tensor(X)))
    all_nodes = nodes(model)
    expected = np.array([_as_numpy(all_nodes[leaf].value) for leaf in leaves])
    np.testing.assert_allclose(values, expected, rtol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_predicts_many_samples(lunar, name):
    X, y = data(name)
    expected = reference(name, X, y, min_samples_leaf=5)
    points = new_points(n=5000)
    predictions = _as_numpy(fit(name, X, y, min_samples_leaf=5).predict(tensor(points)))
    assert predictions.shape == (5000,)
    np.testing.assert_allclose(predictions, expected.predict(points), rtol=1e-12)


# ======================================================
# Thresholds and limits
# ======================================================
@pytest.mark.parametrize("name", NAMES)
def test_threshold_is_the_midpoint(lunar, name):
    X = np.array([[1.0], [9.0], [2.0], [5.0]])
    model = fit(name, X, np.array([0, 1, 0, 1]))
    assert structure(model) == [(0, 3.5), None, None]
    # A value equal to the threshold goes left.
    points = np.array([[3.5], [np.nextafter(3.5, 4)], [3.4], [-100.0], [100.0]])
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(points))), [0, 1, 0, 0, 1])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("steps", [0, 1], ids=["rounds-down", "rounds-up"])
@pytest.mark.parametrize("name", NAMES)
def test_neighboring_numbers_are_separated(lunar, request, name, steps, dtype, device):
    # No number lies between a and b, so the midpoint rounds to one of them (to the even one).
    # If it is b, then x <= threshold holds for both and the right child would be empty.
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype(dtype)
    values = [np.dtype(dtype).type(1)]
    for _ in range(2):
        values.append(np.nextafter(values[-1], values[-1] + 1))
    X = np.array(values[steps : steps + 2])[:, None]
    model = fit(name, X, np.array([0, 1]))
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), [0, 1])


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("name", NAMES)
def test_midpoint_of_huge_numbers(lunar, name, sign):
    # The sum of two neighbors is beyond float64, so their midpoint would be infinite.
    X = sign * np.array([[1.2e308], [1.4e308], [1.7e308]])
    model = fit(name, X, np.array([0, 1, 2]))
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), [0, 1, 2])


@pytest.mark.parametrize("name", NAMES)
def test_min_samples_split_is_inclusive(lunar, name):
    X, y = np.arange(6.0)[:, None], np.array([0, 0, 0, 1, 1, 1])
    assert structure(fit(name, X, y, min_samples_split=6)) == [(0, 2.5), None, None]
    assert structure(fit(name, X, y, min_samples_split=7)) == [None]


@pytest.mark.parametrize("name", NAMES)
def test_min_samples_leaf_is_inclusive(lunar, name):
    X, y = np.arange(6.0)[:, None], np.array([0, 1, 1, 1, 1, 1])
    for min_samples_leaf, threshold in ((1, 0.5), (2, 1.5), (3, 2.5)):
        model = fit(name, X, y, min_samples_leaf=min_samples_leaf, max_depth=1)
        assert structure(model) == [(0, threshold), None, None]
    assert structure(fit(name, X, y, min_samples_leaf=4)) == [None]


@pytest.mark.parametrize("name", NAMES)
def test_equal_values_are_not_separated(lunar, name):
    # The best cut of the sorted samples would be inside the group of ones.
    X = np.array([0.0, 1, 1, 1, 1, 2])[:, None]
    y = np.array([0, 0, 0, 1, 1, 1])
    model = fit(name, X, y)
    assert structure(model) == [(0, 0.5), None, (0, 1.5), None, None]
    expected = [0, 0.5, 0.5, 0.5, 0.5, 1]
    if name == CLASSIFIER:
        actual = _as_numpy(model.predict_proba(tensor(X)))[:, 1]
    else:
        actual = _as_numpy(model.predict(tensor(X)))
    np.testing.assert_allclose(actual, expected)


# ======================================================
# Zero gain and pure nodes
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(("n_bits", "copies"), [(2, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize("name", NAMES)
def test_split_without_gain(lunar, request, name, n_bits, copies, dtype, device):
    # Every first split of XOR leaves half of each class in both children, but the next ones
    # separate the classes. Three bits need two such levels.
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype(dtype)
    X, y = parity(n_bits, copies)
    model = fit(name, X, y)
    np.testing.assert_allclose(_as_numpy(model.predict(tensor(X))), y, atol=1e-6)
    assert model.score(tensor(X), tensor(y)) == pytest.approx(1)
    # 2^n_bits leaves and no split of a pure node.
    assert len(nodes(model)) == 2 ** (n_bits + 1) - 1


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("value", [2.0, 0.1, 10_000.1])
@pytest.mark.parametrize("name", NAMES)
def test_pure_node_is_a_leaf(lunar, request, name, value, dtype):
    lunar.set_dtype(dtype)
    for n in range(2, 30):
        y = np.full(n, 7) if name == CLASSIFIER else np.full(n, value)
        model = fit(name, np.arange(float(n)), y)
        assert structure(model) == [None], n
        np.testing.assert_allclose(
            _as_numpy(model.predict(tensor(np.arange(3.0)))), y[0], rtol=1e-6
        )


# ======================================================
# Small and constant data
# ======================================================
@pytest.mark.parametrize("name", NAMES)
def test_constant_features_give_only_the_root(lunar, name):
    X, y = np.full((5, 2), 3.0), np.array([4, 1, 4, 1, 4])
    model = fit(name, X, y)
    assert structure(model) == [None]
    # The most frequent class, or the mean.
    expected = 4 if name == CLASSIFIER else 2.8
    predictions = _as_numpy(model.predict(tensor([[3.0, 3.0], [-9.0, 50.0]])))
    np.testing.assert_allclose(predictions, expected, rtol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_constant_feature_is_skipped(lunar, name):
    X, y = data(name)
    kwargs = {"max_depth": 3}
    expected = reference(name, X, y, **kwargs)
    model = fit(name, np.insert(X, 0, 5.0, axis=1), y, **kwargs)
    assert features(model) == [f + 1 for f in expected.tree_.feature if f >= 0]


@pytest.mark.parametrize("name", NAMES)
def test_one_training_sample(lunar, name):
    model = fit(name, np.array([[1.0, 2.0]]), np.array([3]))
    assert structure(model) == [None]
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(new_points(2, 4)))), [3] * 4)


def test_one_class(lunar):
    model = fit(CLASSIFIER, new_points(2, 6), np.full(6, 5))
    np.testing.assert_array_equal(_as_numpy(model.classes_), [5])
    probabilities = _as_numpy(model.predict_proba(tensor(new_points(2, 4))))
    np.testing.assert_array_equal(probabilities, np.ones((4, 1)))
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(new_points(2, 4)))), [5] * 4)


@pytest.mark.parametrize("name", NAMES)
def test_one_sample_equals_its_row(lunar, name):
    X, y = data(name)
    model = fit(name, X, y, max_depth=4)
    methods = ("predict", "predict_proba") if name == CLASSIFIER else ("predict",)
    for method in methods:
        together = _as_numpy(getattr(model, method)(tensor(X[:10])))
        for row in range(10):
            alone = _as_numpy(getattr(model, method)(tensor(X[row : row + 1])))
            np.testing.assert_array_equal(alone, together[row : row + 1])


@pytest.mark.parametrize("name", NAMES)
def test_branches_of_different_depth(lunar, name):
    # The left child of the root is a leaf, and the right branch has two more levels.
    X = np.arange(8.0)[:, None]
    y = np.array([0, 0, 0, 0, 0, 8, 2, 4])
    model = fit(name, X, y)
    assert structure(model)[:2] == [(0, 4.5), None]
    assert len(nodes(model)) == 7
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), y)
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X[::-1].copy()))), y[::-1])


@pytest.mark.parametrize("name", NAMES)
def test_depth_above_the_recursion_limit(lunar, name):
    # Alternating targets: every split cuts off one sample at an end, so depth = n - 1.
    n = 1100
    X, y = np.arange(float(n))[:, None], np.arange(n) % 2
    assert getattr(sk, name)().fit(X, y).get_depth() > 1000
    model = fit(name, X, y)
    np.testing.assert_array_equal(_as_numpy(model.predict(tensor(X))), y)


# ======================================================
# Outputs
# ======================================================
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaves_and_shapes_of_the_classifier(lunar, dtype):
    lunar.set_dtype(dtype)
    X, y = data(CLASSIFIER)
    model = fit(CLASSIFIER, X, y, max_depth=3)
    for node in nodes(model):
        value = _as_numpy(node.value)
        assert value.shape == (3,)
        assert value.dtype == dtype
        assert value.sum() == pytest.approx(1)
        if node.is_leaf:
            assert node.left is None and node.right is None
        else:
            assert type(node.feature) is int and type(node.threshold) is float
    probabilities = model.predict_proba(tensor(X[:7]))
    assert probabilities.shape == (7, 3)
    assert probabilities.dtype == dtype
    assert model.predict(tensor(X[:7])).shape == (7,)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_leaves_and_shapes_of_the_regressor(lunar, dtype):
    lunar.set_dtype(dtype)
    X, y = data(REGRESSOR)
    model = fit(REGRESSOR, X, y, max_depth=3)
    for node in nodes(model):
        assert np.ndim(node.value) == 0
        if node.is_leaf:
            assert node.left is None and node.right is None
        else:
            assert type(node.feature) is int and type(node.threshold) is float
    predictions = model.predict(tensor(X[:7]))
    assert predictions.shape == (7,)
    assert predictions.dtype == dtype


@pytest.mark.parametrize("name", NAMES)
def test_predict_reads_the_current_leaf_values(lunar, name):
    # Gradient boosting replaces the values of the leaves after fit.
    X, y = np.arange(4.0)[:, None], np.array([0, 0, 1, 1])
    model = fit(name, X, y)
    assert _as_numpy(model.predict(tensor(X))).tolist() == [0, 0, 1, 1]
    model.root.left.value, model.root.right.value = model.root.right.value, model.root.left.value
    assert _as_numpy(model.predict(tensor(X))).tolist() == [1, 1, 0, 0]


# ======================================================
# Accuracy of the regressor
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_targets_with_offset(lunar, request, device):
    # E[y^2] - E[y]^2 subtracts numbers near 1e8, where neighboring float32 values differ by 8.
    # The variance of y is about 1. Centered targets keep all digits.
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype("float32")
    X, y = data(REGRESSOR, n=60)
    kwargs = {"max_depth": 3, "min_samples_leaf": 5}
    expected = reference(REGRESSOR, X, y, **kwargs)
    model = fit(REGRESSOR, X, y + 1e4, **kwargs)
    # Thresholds have the precision of float32, and values the four units of 2^-10 near 1e4.
    assert features(model) == [f for f in expected.tree_.feature if f >= 0]
    thresholds = [node.threshold for node in nodes(model) if not node.is_leaf]
    expected_thresholds = expected.tree_.threshold[expected.tree_.feature >= 0]
    np.testing.assert_allclose(thresholds, expected_thresholds, rtol=1e-6)
    predictions = _as_numpy(model.predict(tensor(X))).astype(np.float64)
    np.testing.assert_allclose(predictions - 1e4, expected.predict(X), rtol=0, atol=4 * 2.0**-10)


@pytest.mark.parametrize("weighted", [False, True])
def test_mean_of_equal_targets_is_exact(lunar, weighted):
    # The rounded sum of n equal numbers divided by n can differ from them.
    lunar.set_dtype("float32")
    y = np.float32(10_000.1)
    for n in range(1, 50):
        weights = np.random.default_rng(n).uniform(0.1, 3, n) if weighted else None
        model = fit(REGRESSOR, np.arange(float(n)), np.full(n, y), weights)
        assert model.root.value == y, n


@pytest.mark.parametrize("scale", [2.0**-30, 2.0**20])
def test_units_of_the_targets_do_not_matter(lunar, scale):
    # scikit-learn stops at a variance of 2e-16, although the targets still differ.
    X, y = data(REGRESSOR)
    kwargs = {"min_samples_leaf": 5}
    expected = fit(REGRESSOR, X, y, **kwargs)
    model = fit(REGRESSOR, X, scale * y, **kwargs)
    assert structure(model) == structure(expected)
    np.testing.assert_allclose(
        [node.value for node in nodes(model)],
        [scale * node.value for node in nodes(expected)],
        rtol=1e-12, atol=1e-14 * scale,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale", [2.0**-83, 2.0**83], ids=["2^-83", "2^83"])
@pytest.mark.parametrize("weighted", [False, True])
def test_extreme_units_of_float32_targets(lunar, request, weighted, scale, device):
    # The squares of sums near 1e-25 and 1e25 are outside float32. A power of two changes no
    # digit of y, so even the ties of a full tree must be resolved in the same way (D-161).
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype("float32")
    X, y = data(REGRESSOR, n=60)
    weights = np.random.default_rng(104).uniform(0.1, 3, 60) if weighted else None
    expected = fit(REGRESSOR, X, y, weights)
    model = fit(REGRESSOR, X, scale * y, weights)
    assert len(nodes(expected)) == 119  # a full tree
    assert structure(model) == structure(expected)
    np.testing.assert_allclose(
        [node.value / scale for node in nodes(model)],
        [node.value for node in nodes(expected)],
        rtol=1e-6, atol=1e-7,
    )


# ======================================================
# Ties
# ======================================================
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_ties_between_features_take_the_first(lunar, request, name, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype("float32")
    X, y = data(name, n=40)
    column = X[:, :1]
    kwargs = {"max_depth": 3}
    expected = structure(fit(name, column, y, **kwargs))
    assert len(expected) > 5
    # Identical columns give identical splits, so the second and third are never used.
    assert structure(fit(name, np.repeat(column, 3, axis=1), y, **kwargs)) == expected

    # Both columns separate the classes, the first one after 3 samples and the second one after
    # one sample. The order of the columns decides, not the position of the cut.
    ascending = np.arange(4.0)
    X, y = np.stack([ascending, ascending[::-1]], axis=1), np.array([0, 0, 0, 1])
    assert structure(fit(name, X, y)) == [(0, 2.5), None, None]
    assert structure(fit(name, X[::-1].copy(), y)) == [(0, 0.5), None, None]


def test_whole_targets_keep_exact_ties(lunar):
    # Both features separate the negative targets from the positive ones, but add them in another
    # order. Sums of whole numbers are exact, so the scores are equal and the first feature wins.
    # Scaled targets must stay exact too: y / 7 would be rounded, and the order would matter.
    lunar.set_dtype("float32")
    rng = np.random.default_rng(0)
    for _ in range(20):
        half = rng.integers(5, 8, 10)
        half[0] = 7
        y = np.concatenate([-half, half])  # the mean is exactly 0
        X = np.stack(
            [np.append(rng.permutation(10), 10 + rng.permutation(10)) for _ in range(2)], axis=1
        )
        model = fit(REGRESSOR, X.astype(np.float64), y, max_depth=1)
        assert structure(model) == [(0, 9.5), None, None]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_ties_in_a_column_take_the_lowest_threshold(lunar, request, name, device):
    # The cuts after 1 and 3 samples mirror each other and are better than the middle one.
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype("float32")
    X, y = np.array([[3.0], [0.0], [2.0], [1.0]]), np.array([0, 0, 1, 1])
    assert structure(fit(name, X, y, max_depth=1)) == [(0, 0.5), None, None]


# ======================================================
# GPU
# ======================================================
@pytest.mark.gpu
@pytest.mark.parametrize("name", NAMES)
def test_gpu_matches_sklearn(lunar, gpu, name):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    X, y = data(name, n=60)
    kwargs = {"max_depth": 3, "min_samples_leaf": 5}
    expected = reference(name, X, y, **kwargs)
    model = fit(name, X, y, **kwargs)
    assert_same_tree(model, expected, rtol=1e-6, atol=1e-6)
    points = new_points(n=20)
    predictions = model.predict(tensor(points))
    assert predictions.device == "gpu"
    np.testing.assert_allclose(
        _as_numpy(predictions), expected.predict(points), rtol=1e-5, atol=1e-6
    )
    if name == CLASSIFIER:
        probabilities = model.predict_proba(tensor(points))
        assert probabilities.device == "gpu"
        np.testing.assert_allclose(
            _as_numpy(probabilities), expected.predict_proba(points), atol=1e-6
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("ends", [(1e37, 3.4e38), (-3.4e38, -1e37), (-3.4e38, 3.4e38)])
@pytest.mark.xfail(strict=True, reason="K-766")
def test_large_target_means(lunar, request, device, weighted, ends):
    if device == "gpu":
        request.getfixturevalue("gpu")
    _use(lunar, device)
    lunar.set_dtype("float32")
    X = np.arange(60.0)[:, None]
    y = single_precision(np.linspace(*ends, 60) if ends[0] * ends[1] > 0
                         else np.repeat(ends, [10, 50]))
    weights = np.tile([1, 2, 3], 20) if weighted else None
    model = fit(REGRESSOR, X, y, weights, max_depth=1)
    expected = sk.DecisionTreeRegressor(max_depth=1).fit(X, y, weights)
    assert model.root.value == pytest.approx(expected.tree_.value[0, 0, 0], rel=2e-6)
    assert model.root.threshold == expected.tree_.threshold[0]
    np.testing.assert_allclose(_as_numpy(model.predict(X).data), expected.predict(X), rtol=2e-6)
