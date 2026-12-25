"""LinearSVC and LinearSVR against the exact solvers of scikit-learn.

The docstrings give the objective, with the labels s_i = -1 or 1,

    L(w, b) = reg/2 |w|^2 + 1/n sum_i loss_i,

    loss_i = max(0, 1 - s_i f(x_i))  or  max(0, |f(x_i) - y_i| - eps),   f(x) = w x + b.

scikit-learn minimizes 1/2 |w|^2 + C sum_i loss_i. This is L / reg for C = 1 / (n reg), so both
have the same minimum. Neither penalizes b.

Gradient descent with a constant step only comes near the minimum, so the value of L is compared,
with 1% of tolerance. L is strongly convex in w, which gives |w - w*|^2 <= 2 (L - L*) / reg.
"""

from functools import lru_cache

import numpy as np
import pytest
from sklearn import datasets, svm

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import tensor

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_SOLVER = {"lr": 0.1, "n_epochs": 1500}  # within 0.2% of every optimum below


def _fit(name, X, y, **kwargs):
    from lunarlearn.ml import svm

    return getattr(svm, name)(**kwargs).fit(tensor(X), tensor(y))


def _output(model, X, method="predict"):
    return np.array(_as_numpy(getattr(model, method)(tensor(X))))


def _weights(model):
    """Return coef_ (K, d) and intercept_ (K,) in float64."""
    coef = np.atleast_2d(_as_numpy(model.coef_)).astype(np.float64)
    return coef, np.reshape(_as_numpy(model.intercept_), -1).astype(np.float64)


def _hinge(f, s):
    return np.maximum(0, 1 - s * f)


def _tube(f, y, eps):
    return np.maximum(0, np.abs(f - y) - eps)


def _objective(w, b, X, loss, reg):
    return reg / 2 * w @ w + loss(X @ w + b).mean()


def _assert_optimal(w, b, reference, X, loss, reg):
    """Require an objective within 1% of the optimum and weights near the only best ones."""
    best_w, best_b = np.atleast_2d(reference.coef_)[0], np.reshape(reference.intercept_, -1)[0]
    optimum = _objective(best_w, best_b, X, loss, reg)
    value = _objective(w, b, X, loss, reg)
    assert optimum * (1 - 1e-5) <= value <= optimum * 1.01
    assert reg / 2 * ((w - best_w) ** 2).sum() <= value - optimum + 1e-5 * optimum


# ======================================================
# Data
# ======================================================
@lru_cache(maxsize=None)
def _iris(n_classes):
    """Return standardized features and labels. The two classes overlap and are not balanced."""
    X, y = datasets.load_iris(return_X_y=True)
    if n_classes == 2:
        X, y = X[50:125], np.array([-1, 3])[y[50:125] - 1]
    return (X - X.mean(axis=0)) / X.std(axis=0), y


@lru_cache(maxsize=None)
def _diabetes():
    X, y = (values[:150] for values in datasets.load_diabetes(return_X_y=True))
    return (X - X.mean(axis=0)) / X.std(axis=0), (y - y.mean()) / y.std() + 3  # b is not 0


def _svc(X, s, reg, fit_intercept=True):
    C = 1 / (len(X) * reg)
    if fit_intercept:
        return svm.SVC(kernel="linear", C=C, tol=1e-6).fit(X, s)
    # SVC always has an intercept. LinearSVC without one has the same objective.
    options = {"loss": "hinge", "tol": 1e-6, "max_iter": 1_000_000, "random_state": 0}
    return svm.LinearSVC(C=C, fit_intercept=False, **options).fit(X, s)


def _svr(X, y, reg, eps, fit_intercept=True):
    C = 1 / (len(X) * reg)
    if fit_intercept:
        return svm.SVR(kernel="linear", C=C, epsilon=eps, tol=1e-6).fit(X, y)
    options = {"tol": 1e-6, "max_iter": 1_000_000, "random_state": 0}
    return svm.LinearSVR(C=C, epsilon=eps, fit_intercept=False, **options).fit(X, y)


# ======================================================
# LinearSVC
# ======================================================
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("reg", [0.01, 0.1, 1.0])
def test_two_classes_reach_the_optimum(lunar, reg, fit_intercept):
    X, y = _iris(2)
    s = np.where(y == 3, 1, -1)
    reference = _svc(X, s, reg, fit_intercept)
    model = _fit("LinearSVC", X, y, reg=reg, fit_intercept=fit_intercept, **_SOLVER)
    coef, intercept = _weights(model)
    assert coef.shape == (1, 4) and intercept.shape == (1,)
    assert fit_intercept or intercept[0] == 0
    _assert_optimal(coef[0], intercept[0], reference, X, lambda f: _hinge(f, s), reg)

    scores = _output(model, X, "decision_function")
    assert scores.shape == (len(X),)
    np.testing.assert_allclose(scores, X @ coef[0] + intercept[0], rtol=1e-9, atol=1e-12)
    predictions = _output(model, X)
    np.testing.assert_array_equal(predictions, np.where(scores > 0, 3, -1))
    clear = np.abs(reference.decision_function(X)) > 0.1  # the scores differ by a few percent
    assert clear.mean() > 0.8
    expected = np.where(reference.predict(X) > 0, 3, -1)
    np.testing.assert_array_equal(predictions[clear], expected[clear])


@pytest.mark.parametrize("reg", [0.1, 1.0])
def test_three_classes_are_one_against_the_rest(lunar, reg):
    X, y = _iris(3)
    model = _fit("LinearSVC", X, np.array([-1, 3, 8])[y], reg=reg, **_SOLVER)
    coef, intercept = _weights(model)
    assert coef.shape == (3, 4) and intercept.shape == (3,)
    for k in range(3):
        s = np.where(y == k, 1, -1)
        _assert_optimal(coef[k], intercept[k], _svc(X, s, reg), X, lambda f, s=s: _hinge(f, s), reg)
        binary = _fit("LinearSVC", X, (y == k).astype(np.int64), reg=reg, **_SOLVER)
        np.testing.assert_allclose(coef[k], _weights(binary)[0][0], rtol=1e-9)
        np.testing.assert_allclose(intercept[k], _weights(binary)[1][0], rtol=1e-9, atol=1e-12)

    scores = _output(model, X, "decision_function")
    assert scores.shape == (len(X), 3)
    np.testing.assert_allclose(scores, X @ coef.T + intercept, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(_output(model, X), np.array([-1, 3, 8])[scores.argmax(axis=1)])


def test_classifier_steps_by_hand(lunar):
    # Labels 1, 1, -1 and lr = 3, reg = 0.1. At w = b = 0 all margins are 0, so
    #     grad_w = -(2 + 1 + 1) / 3 = -4/3 and grad_b = -(1 + 1 - 1) / 3 = -1/3.
    # Then w = 4, b = 1 with margins 9, 5, 3 >= 1. Only the penalty acts: w is multiplied by
    # 1 - lr reg = 0.7 and b stays. At w = 1.96 the last margin is 0.96 < 1 and the sample acts
    # again: w = 1.96 * 0.7 + 3 * 1/3 and b = 1 - 3 * 1/3.
    X, y = np.array([2.0, 1.0, -1.0])[:, None], np.array([1, 1, 0])
    steps = [(0, 0), (4, 1), (2.8, 1), (1.96, 1), (2.372, 0)]
    for n_epochs, (w, b) in enumerate(steps):
        model = _fit("LinearSVC", X, y, lr=3.0, reg=0.1, n_epochs=n_epochs)
        coef, intercept = _weights(model)
        np.testing.assert_allclose([coef[0, 0], intercept[0]], [w, b], rtol=1e-12, atol=1e-12)


def test_one_class_is_rejected(lunar):
    # Without a second class there is nothing to separate (D-156).
    X, y = _iris(2)
    for label in (0, 3):
        assert_rejects(_fit, "LinearSVC", X, np.full(len(y), label))


# ======================================================
# LinearSVR
# ======================================================
@pytest.mark.parametrize(
    ("reg", "eps", "fit_intercept"),
    [
        (0.01, 0.1, True),
        (0.1, 0.1, True),
        (1.0, 0.1, True),
        (0.1, 0.0, True),
        (0.1, 0.5, True),
        (0.1, 1.0, True),
        (0.1, 0.1, False),
    ],
)
def test_regressor_reaches_the_optimum(lunar, reg, eps, fit_intercept):
    X, y = _diabetes()
    if not fit_intercept:
        y = y - 3
    reference = _svr(X, y, reg, eps, fit_intercept)
    model = _fit("LinearSVR", X, y, reg=reg, eps=eps, fit_intercept=fit_intercept, **_SOLVER)
    coef, intercept = _weights(model)
    assert np.shape(_as_numpy(model.coef_)) == (10,)
    assert fit_intercept or intercept[0] == 0
    _assert_optimal(coef[0], intercept[0], reference, X, lambda f: _tube(f, y, eps), reg)
    predictions = _output(model, X)
    np.testing.assert_allclose(predictions, X @ coef[0] + intercept[0], rtol=1e-9, atol=1e-12)
    assert np.abs(predictions - reference.predict(X)).max() < 0.15  # y has the deviation 1


def test_regressor_steps_by_hand(lunar):
    # Targets 3 and -3, eps = 1, lr = 2.5, reg = 0.2. At 0 the errors are -3 and 3, so grad_w = -1
    # and w = 2.5. Now |f - y| = 0.5 <= eps, so only the penalty halves w. At 1.25 the errors are
    # 1.75 and both samples act again: w = 0.625 + 2.5.
    X = np.array([[1.0], [-1.0]])
    for n_epochs, w in enumerate([0, 2.5, 1.25, 3.125, 1.5625]):
        model = _fit("LinearSVR", X, [3.0, -3.0], lr=2.5, reg=0.2, eps=1.0, n_epochs=n_epochs)
        np.testing.assert_allclose(_weights(model)[0], [[w]], rtol=1e-12)
        assert _weights(model)[1] == 0

        # Equal targets move only b. Inside the tube it stays, because it has no penalty.
        model = _fit("LinearSVR", X, [3.0, 3.0], lr=2.5, reg=0.2, eps=1.0, n_epochs=n_epochs)
        coef, intercept = _weights(model)
        np.testing.assert_allclose([coef[0, 0], intercept[0]], [0, 2.5 if n_epochs else 0])


# ======================================================
# Both classes
# ======================================================
def test_default_arguments(lunar):
    from lunarlearn.ml.svm import LinearSVC, LinearSVR

    for model in (LinearSVC(), LinearSVR()):
        assert (model.reg, model.lr, model.n_epochs) == (1e-4, 1e-2, 1000)
        assert model.fit_intercept is True
    assert LinearSVR().eps == 0.1


@pytest.mark.parametrize("name", ["LinearSVC", "LinearSVR"])
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_reaches_the_optimum(lunar, device, name):
    is_svc = name == "LinearSVC"
    X, y = _iris(2) if is_svc else _diabetes()
    s = np.where(y == 3, 1, -1)
    reference = _svc(X, s, 1.0) if is_svc else _svr(X, y, 1.0, 0.1)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    # A strong penalty needs fewer steps.
    model = _fit(name, X, y, reg=1.0, lr=0.05, n_epochs=400)
    assert model.predict(tensor(X)).device == device
    assert _output(model, X, "decision_function" if is_svc else "predict").dtype == np.float32
    coef, intercept = _weights(model)

    def loss(f):
        return _hinge(f, s) if is_svc else _tube(f, y, 0.1)

    _assert_optimal(coef[0], intercept[0], reference, X, loss, 1.0)
