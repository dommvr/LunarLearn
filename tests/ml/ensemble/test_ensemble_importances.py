"""feature_importances_ of the ensembles, defined as in scikit-learn.

    Random forests:     mean of the normalized importances of the trees with a split, normalized.
    Gradient boosting:  mean of the importances before their normalization, then normalized.
    AdaBoost:           mean weighted by estimator_weights_.
"""

import numpy as np
import pytest
from sklearn import ensemble as sk
from sklearn import tree as sk_tree

from tests.helpers import _as_numpy
from tests.ml.ensemble.ensemble_checks import CLASSIFIERS, FORESTS, NAMES, build, fit, reference
from tests.ml.tree.tree_checks import CLASSIFIER, REGRESSOR, importance_data, tensor

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_BOOSTING = ("GradientBoostingClassifier", "GradientBoostingRegressor")
_ADABOOST = ("AdaBoostClassifier", "AdaBoostRegressor")


def _data(name):
    X, y = importance_data(CLASSIFIER if name in CLASSIFIERS else REGRESSOR)
    return X, (y > 0).astype(np.int64) if name == "GradientBoostingClassifier" else y


def _use(lunar, request, device):
    if device == "cpu":
        return 1e-12
    request.getfixturevalue("gpu")
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    return 5e-6


def _check(lunar, model, expected, atol):
    actual = model.feature_importances_
    assert isinstance(actual, lunar.backend.backend.xp.ndarray)
    assert actual.dtype == lunar.backend.backend.DTYPE
    np.testing.assert_allclose(_as_numpy(actual), expected, rtol=0, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", _BOOSTING)
def test_gradient_boosting_matches_sklearn(lunar, request, name, device):
    atol = _use(lunar, request, device)
    X, y = _data(name)
    kwargs = {"n_estimators": 8, "learning_rate": 0.5, "min_samples_leaf": 20, "max_depth": 3}
    expected = reference(name, X, y, **kwargs).feature_importances_
    model = fit(name, X, y, **kwargs)
    _check(lunar, model, expected, atol)
    # The later trees explain less, so the mean of the normalized importances is different.
    normalized = np.mean([_as_numpy(t.feature_importances_) for t in model.estimators_], axis=0)
    assert np.abs(normalized - expected).max() > 0.01


@pytest.mark.parametrize("scale", [1e-20, 1e15])
def test_gradient_boosting_in_other_units(lunar, scale):
    lunar.set_dtype("float32")
    X, y = _data(REGRESSOR)
    kwargs = {"n_estimators": 5, "learning_rate": 0.5, "min_samples_leaf": 20}
    expected = reference("GradientBoostingRegressor", X, y, **kwargs).feature_importances_
    model = fit("GradientBoostingRegressor", X, scale * y, **kwargs)
    np.testing.assert_allclose(model.feature_importances_, expected, rtol=0, atol=5e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", FORESTS)
def test_forest_without_randomness_matches_sklearn(lunar, request, name, device):
    atol = _use(lunar, request, device)
    X, y = _data(name)
    kwargs = {"n_estimators": 3, "min_samples_leaf": 20, "bootstrap": False, "max_features": None}
    expected = getattr(sk, name)(random_state=0, **kwargs).fit(X, y).feature_importances_
    _check(lunar, fit(name, X, y, **kwargs), expected, atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "offset", [1e5, pytest.param(1e6, marks=pytest.mark.xfail(strict=True, reason="K-763"))]
)
def test_offset_of_the_targets_of_a_forest(lunar, request, offset, device):
    # The trees get the numbers of repeated samples as weights. A constant added to y changes no
    # variance, so with the same bootstrap samples the importances stay the same.
    _use(lunar, request, device)
    lunar.set_dtype("float32")
    X, y = _data("RandomForestRegressor")
    # float32 numbers near 1e6 are multiples of 1/16, so y and y + offset are both exact.
    y = np.round(16 * y) / 16

    def importances(targets):
        lunar.backend.backend.set_seed(1)
        np.random.seed(1)
        model = fit("RandomForestRegressor", X, targets, n_estimators=8, min_samples_leaf=20)
        return _as_numpy(model.feature_importances_)

    np.testing.assert_allclose(importances(y + offset), importances(y), rtol=0, atol=2e-6)


@pytest.mark.parametrize("name", FORESTS)
def test_forest_averages_trees_with_a_split(lunar, name):
    # With 3 samples some bootstrap samples hold one target only. Such a tree has no split.
    X = np.array([[0.0, 5.0], [1.0, 3.0], [2.0, 4.0]])
    model = fit(name, X, np.array([0, 1, 0]), n_estimators=60, max_features=1)
    has_split = np.array([not tree.root.is_leaf for tree in model.estimators_])
    assert 0 < has_split.sum() < 60
    each = np.array([tree.feature_importances_ for tree in model.estimators_])
    np.testing.assert_array_equal(each[~has_split], 0)
    np.testing.assert_allclose(each[has_split].sum(axis=1), 1)
    np.testing.assert_allclose(
        model.feature_importances_, each[has_split].mean(axis=0), rtol=1e-12
    )
    assert model.feature_importances_.sum() == pytest.approx(1)


@pytest.mark.parametrize("name", FORESTS)
def test_random_forest_finds_the_useful_features(lunar, name):
    X, y = _data(name)
    model = fit(name, X, y, n_estimators=20, min_samples_leaf=5)
    assert _as_numpy(model.feature_importances_).argsort()[::-1][:2].tolist() == [0, 1]


@pytest.mark.parametrize("device", _DEVICES)
def test_adaboost_classifier_matches_sklearn(lunar, request, device):
    atol = _use(lunar, request, device)
    X, y = _data("AdaBoostClassifier")
    tree = sk_tree.DecisionTreeClassifier(max_depth=2)
    expected = sk.AdaBoostClassifier(tree, n_estimators=6, random_state=0).fit(X, y)
    model = fit("AdaBoostClassifier", X, y, n_estimators=6, max_depth=2)
    _check(lunar, model, expected.feature_importances_, atol)


@pytest.mark.parametrize("name", _ADABOOST)
def test_adaboost_weights_the_trees(lunar, name):
    X, y = _data(name)
    model = fit(name, X, y, n_estimators=6, max_depth=2)
    weights = _as_numpy(model.estimator_weights_)
    assert np.ptp(weights) > 0.1
    each = np.array([_as_numpy(tree.feature_importances_) for tree in model.estimators_])
    expected = (weights[:, None] * each).sum(axis=0) / weights.sum()
    np.testing.assert_allclose(model.feature_importances_, expected, rtol=0, atol=1e-12)
    assert model.feature_importances_.sum() == pytest.approx(1)


@pytest.mark.parametrize("name", NAMES)
def test_no_split_gives_zeros(lunar, name):
    # A constant matrix has no split. AdaBoostClassifier needs a better first tree, so a small
    # majority makes the root alone better than a guess.
    X, y = np.ones((5, 3)), np.array([0, 0, 0, 1, 1])
    model = build(name, n_estimators=2)
    assert model.feature_importances_ is None
    model.fit(tensor(X), tensor(y))
    np.testing.assert_array_equal(model.feature_importances_, np.zeros(3))
