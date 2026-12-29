"""Gradient boosting (Friedman 2001) against scikit-learn.

The model is F(x) = F_0 + learning_rate * sum_m h_m(x). A tree h_m is fitted to the residuals r,
which are y - F for squared loss and y - p with p = sigmoid(F) for log-loss. The leaves of the
classifier then get the Newton step sum(r) / sum(p (1 - p)). No step is random.
"""

from functools import lru_cache

import numpy as np
import pytest
from sklearn import ensemble as sk

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.ensemble.ensemble_checks import build, data, fit, output, reference
from tests.ml.tree.tree_checks import new_points, tensor

CLASSIFIER, REGRESSOR = "GradientBoostingClassifier", "GradientBoostingRegressor"

# Small nodes have ties, so deeper trees also have a limit on the size of the leaves.
_CONFIGS = [
    {"max_depth": 1, "learning_rate": 1.0},
    {"min_samples_leaf": 5},
    {"max_depth": 4, "min_samples_leaf": 10, "learning_rate": 0.3},
    {"max_depth": 2, "min_samples_split": 50, "min_samples_leaf": 5, "learning_rate": 0.5},
    {"max_depth": None, "min_samples_leaf": 12},
]


def _id(kwargs):
    return "-".join(f"{name}={value}" for name, value in kwargs.items())


@lru_cache(maxsize=None)
def _expected(name, config):
    """Return the training points, new points and (rounds, n, ...) scikit-learn results for both."""
    if name == CLASSIFIER:
        X, y = data((0.3, 0.7), seed=4)
    else:
        X, y = data()
        y = y + 20  # F_0 is the mean and not 0
    model = reference(name, X, y, n_estimators=50, **_CONFIGS[config])
    staged = model.staged_predict_proba if name == CLASSIFIER else model.staged_predict
    return X, y, [(points, np.array(list(staged(points)))) for points in (X, new_points())]


@pytest.mark.parametrize("n_estimators", [1, 10, 50])
@pytest.mark.parametrize("config", range(len(_CONFIGS)), ids=[_id(c) for c in _CONFIGS])
def test_regressor_matches_sklearn(lunar, config, n_estimators):
    X, y, results = _expected(REGRESSOR, config)
    model = fit(REGRESSOR, X, y, n_estimators=n_estimators, **_CONFIGS[config])
    assert len(model.estimators_) == n_estimators
    for points, expected in results:
        np.testing.assert_allclose(output(model, points), expected[n_estimators - 1], rtol=1e-12)


@pytest.mark.parametrize("n_estimators", [1, 10, 50])
@pytest.mark.parametrize("config", range(len(_CONFIGS)), ids=[_id(c) for c in _CONFIGS])
def test_classifier_matches_sklearn(lunar, config, n_estimators):
    # The classes are not balanced, so F_0 = log(p / (1 - p)) is not 0.
    X, y, results = _expected(CLASSIFIER, config)
    labels = np.array([-3, 4])
    model = fit(CLASSIFIER, X, labels[y], n_estimators=n_estimators, **_CONFIGS[config])
    assert len(model.estimators_) == n_estimators
    np.testing.assert_array_equal(_as_numpy(model.classes_), labels)
    for points, stages in results:
        expected = stages[n_estimators - 1]
        np.testing.assert_allclose(output(model, points, "predict_proba"), expected, atol=1e-9)
        np.testing.assert_array_equal(output(model, points), labels[expected.argmax(axis=1)])


def test_newton_step_by_hand(lunar):
    # 3 of 4 samples have class 1, so p = 3/4 and p (1 - p) = 3/16 for all. The split x <= 0.5
    # gives residuals -3/4 and 1/4, 1/4, 1/4. The steps are -(3/4) / (3/16) = -4 and
    # (3/4) / (9/16) = 4/3. The mean residuals would be -3/4 and 1/4.
    X, y = np.arange(4.0)[:, None], np.array([0, 1, 1, 1])
    model = fit(CLASSIFIER, X, y, n_estimators=1, learning_rate=0.5, max_depth=1)
    F = np.log(3) + 0.5 * np.array([-4, 4 / 3, 4 / 3, 4 / 3])
    expected = 1 / (1 + np.exp(-F))
    np.testing.assert_allclose(output(model, X, "predict_proba")[:, 1], expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_certain_probabilities_stay_finite(lunar, dtype):
    # After many rounds p rounds to 0 or 1. Then sum(p (1 - p)) = 0, and the leaf must be 0 as in
    # scikit-learn instead of 0 / 0.
    lunar.set_dtype(dtype)
    X, y = np.arange(6.0)[:, None], np.array([0, 0, 0, 1, 1, 1])
    kwargs = {"n_estimators": 60, "learning_rate": 1.0, "max_depth": 1}
    expected = sk.GradientBoostingClassifier(**kwargs).fit(X, y).predict_proba(X)
    model = fit(CLASSIFIER, X, y, **kwargs)
    np.testing.assert_allclose(output(model, X, "predict_proba"), expected, atol=1e-6)
    np.testing.assert_array_equal(output(model, X), y)


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", "float64"),
        ("cpu", "float32"),
        pytest.param("gpu", "float32", marks=pytest.mark.gpu),
    ],
)
def test_swapped_classes_swap_the_probabilities(lunar, device, dtype):
    # The log-loss treats both classes alike: y -> 1 - y gives -F, so the probabilities swap.
    # Near p = 1 the difference 1 - p loses digits, but p near 0 does not. Only data with such a
    # leaf show it, and these have one: without the digits a probability changes by 1.
    X, y = data((0.3, 0.7), seed=3)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype(dtype)
    kwargs = {"n_estimators": 20, "learning_rate": 1.0, "max_depth": 2, "min_samples_leaf": 5}
    model, swapped = (fit(CLASSIFIER, X, labels, **kwargs) for labels in (y, 1 - y))
    for points in (X, new_points()):
        np.testing.assert_allclose(
            output(swapped, points, "predict_proba")[:, ::-1],
            output(model, points, "predict_proba"),
            rtol=0,
            atol=1e-6,
        )


def test_eps_limits_the_probabilities(lunar):
    X, y = np.arange(6.0)[:, None], np.array([0, 0, 0, 1, 1, 1])
    model = fit(CLASSIFIER, X, y, n_estimators=20, learning_rate=1.0, eps=0.01)
    expected = np.where(y[:, None] == [0, 1], 0.99, 0.01)
    np.testing.assert_allclose(output(model, X, "predict_proba"), expected, rtol=1e-12)


@pytest.mark.parametrize("n_classes", [3, 4])
def test_only_two_classes(lunar, n_classes):
    X = np.arange(12.0)[:, None]
    y = np.arange(12) % n_classes
    assert_rejects(build(CLASSIFIER, n_estimators=2).fit, tensor(X), tensor(y))
    with pytest.raises(ValueError, match=rf"(?i)(binary|two).*{n_classes} classes"):
        fit(CLASSIFIER, X, y, n_estimators=2)


@pytest.mark.gpu
@pytest.mark.parametrize("name", [CLASSIFIER, REGRESSOR])
def test_gpu_matches_sklearn(lunar, gpu, name):
    X, y = data((0.3, 0.7) if name == CLASSIFIER else None, seed=3, n=60)
    kwargs = {"n_estimators": 5, "max_depth": 2, "min_samples_leaf": 8, "learning_rate": 0.5}
    expected = reference(name, X, y, **kwargs)
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = fit(name, X, y, **kwargs)
    points = new_points(n=50)
    method = "predict_proba" if name == CLASSIFIER else "predict"
    assert getattr(model, method)(tensor(points)).device == "gpu"
    np.testing.assert_allclose(
        output(model, points, method), getattr(expected, method)(points), rtol=1e-4, atol=1e-5
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("rounds", [13, 15])
def test_divergent_residuals(lunar, request, device, rounds):
    from lunarlearn.ml.ensemble import GradientBoostingRegressor

    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # Two pure leaves: r_m = (1 - lr)**m * y overflows at m=13.
    X, y = [[0.], [1.]], [-1., 1.]
    model = GradientBoostingRegressor(n_estimators=rounds).fit(X, y)
    trees = model.estimators_
    expected = _as_numpy(model.predict(X))
    model.learning_rate = 1e3
    with pytest.raises(ValueError, match="learning_rate"):
        model.fit(X, y)
    assert model.estimators_ is trees
    model.learning_rate = 0.1
    np.testing.assert_array_equal(_as_numpy(model.predict(X)), expected)
    with pytest.raises(ValueError, match="y contains"):
        model.fit(X, [np.inf, 1.])


def test_invalid_tree_option_is_not_divergence(lunar, monkeypatch):
    from lunarlearn.ml.ensemble import GradientBoostingRegressor
    from lunarlearn.ml.ensemble import gradient_boosting_regressor as module

    def reject(self, X, y):
        raise ValueError("min_samples_leaf is wrong")

    # The residuals are finite, so the error of the tree must reach the user unchanged.
    monkeypatch.setattr(module.DecisionTreeRegressor, "fit", reject)
    with pytest.raises(ValueError, match="^min_samples_leaf is wrong$"):
        GradientBoostingRegressor(n_estimators=1).fit([[0.0], [1.0]], [-1.0, 1.0])


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.xfail(strict=True, reason="K-766")
def test_large_initial_mean(lunar, request, device, sign):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    X = np.arange(60.0)[:, None]
    y = sign * np.repeat([1e37, 3.4e38], 30).astype(np.float32).astype(np.float64)
    options = dict(max_depth=1, n_estimators=3)
    expected = sk.GradientBoostingRegressor(**options).fit(X, y)
    model = fit(REGRESSOR, X, y, **options)
    assert model.init_ == pytest.approx(y.mean(), rel=2e-6)
    np.testing.assert_allclose(output(model, X), expected.predict(X), rtol=2e-6)
