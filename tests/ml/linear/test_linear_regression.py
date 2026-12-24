"""LinearRegression and RidgeRegression, which solve the normal equations, against scikit-learn."""

import numpy as np
import pytest
from sklearn import linear_model as sk
from sklearn.datasets import load_diabetes

from tests.helpers import _as_numpy

_RNG = np.random.default_rng(1)
# Columns with different scales and nonzero means, so a penalized or wrong intercept shows.
_X = _RNG.normal(size=(60, 4)) * [1.0, 3.0, 0.2, 10.0] + [5.0, -2.0, 1.0, 40.0]
_Y = _X @ [1.5, -0.7, 4.0, 0.05] + 3 + 0.5 * _RNG.normal(size=60)
_NEW = _RNG.normal(size=(9, 4)) * [2.0, 3.0, 1.0, 20.0]

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
_ITEM_ASSIGNMENT = pytest.mark.xfail(strict=True, reason="K-661")


def _data(name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True)
        return X, y, X[::7] * 2
    if name == "vector":
        return _X[:, 1], _Y, _NEW[:, 1]
    if name == "wide":
        return _X[:3], _Y[:3], _NEW
    return _X, _Y, _NEW


def _check(ours, reference, X, y, new, rtol):
    assert ours.fit(X, y) is ours
    reference.fit(X.reshape(len(X), -1), y)

    coef, intercept = _as_numpy(ours.coef_), _as_numpy(ours.intercept_)
    assert coef.shape == reference.coef_.shape
    assert intercept.shape == ()
    np.testing.assert_allclose(coef, reference.coef_, rtol=rtol)
    np.testing.assert_allclose(intercept, reference.intercept_, rtol=rtol)
    for values in (X, new):
        expected = reference.predict(values.reshape(len(values), -1))
        np.testing.assert_allclose(_as_numpy(ours.predict(values)), expected, rtol=rtol)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("name", ["synthetic", "vector", "diabetes"])
def test_linear_regression_matches_sklearn(lunar, name, fit_intercept):
    from lunarlearn.ml.linear import LinearRegression

    # The normal equations square the condition number, which is 22 for the scaled columns of
    # diabetes and 470 for their products, so a few digits are lost.
    ours = LinearRegression(fit_intercept=fit_intercept)
    _check(ours, sk.LinearRegression(fit_intercept=fit_intercept), *_data(name), rtol=1e-8)


@pytest.mark.parametrize("name", ["collinear", "zero", "wide"])
def test_linear_regression_without_a_unique_solution(lunar, name):
    # Many weights give the same residuals. Only the predictions for the training data are unique.
    from lunarlearn.ml.linear import LinearRegression

    X, y = _X, _Y
    if name == "collinear":
        X = np.column_stack([X, X[:, 0] + X[:, 1]])
    elif name == "zero":
        X = np.column_stack([X, np.zeros(len(X))])
    else:
        X, y = _RNG.normal(size=(5, 9)), _Y[:5]
    expected = sk.LinearRegression().fit(X, y).predict(X)
    actual = LinearRegression().fit(X, y).predict(X)
    np.testing.assert_allclose(_as_numpy(actual), expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "fit_intercept", [pytest.param(True, marks=_ITEM_ASSIGNMENT), False], ids=["bias", "no-bias"]
)
@pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0])
@pytest.mark.parametrize("name", ["synthetic", "vector", "wide", "diabetes"])
def test_ridge_matches_sklearn(lunar, name, alpha, fit_intercept):
    from lunarlearn.ml.linear import RidgeRegression

    ours = RidgeRegression(alpha=alpha, fit_intercept=fit_intercept)
    _check(ours, sk.Ridge(alpha=alpha, fit_intercept=fit_intercept), *_data(name), rtol=1e-8)


@_ITEM_ASSIGNMENT
def test_ridge_intercept_has_no_penalty(lunar):
    # Shifting y moves only the intercept. A huge penalty leaves the mean of y, not zero.
    from lunarlearn.ml.linear import RidgeRegression

    model = RidgeRegression().fit(_X, _Y)
    shifted = RidgeRegression().fit(_X, _Y + 1000)
    np.testing.assert_allclose(_as_numpy(shifted.coef_), _as_numpy(model.coef_), rtol=1e-8)
    difference = _as_numpy(shifted.intercept_) - _as_numpy(model.intercept_)
    np.testing.assert_allclose(difference, 1000, rtol=1e-10)
    predictions = RidgeRegression(alpha=1e12).fit(_X, _Y).predict(_X)
    np.testing.assert_allclose(_as_numpy(predictions), _Y.mean(), rtol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "name",
    [
        pytest.param("LinearRegression", marks=pytest.mark.xfail(strict=True, reason="K-713")),
        # Next: K-713.
        pytest.param("RidgeRegression", marks=_ITEM_ASSIGNMENT),
    ],
)
def test_float32_with_offset(lunar, name, device):
    # Without centering, X^T X is about n * 1e6 and its float32 rounding errors are larger than
    # the variances of the features, which are about n.
    from lunarlearn.ml import linear

    lunar.set_dtype("float32")
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    rng = np.random.default_rng(4)
    noise = rng.normal(size=(200, 3)) * [1.0, 2.0, 0.5]
    X = (noise + 1e3).astype(np.float32)
    y = (noise @ [1.5, -2.0, 3.0] + 4 + 0.1 * rng.normal(size=200)).astype(np.float32)
    reference = {"LinearRegression": sk.LinearRegression, "RidgeRegression": sk.Ridge}[name]()
    expected = reference.fit(X.astype(np.float64), y.astype(np.float64)).predict(X.astype(np.float64))

    predictions = getattr(linear, name)().fit(X, y).predict(X)
    assert predictions.dtype == np.float32
    # x @ w + b adds terms of size 1e3 * |w_j|. Each addition rounds by up to eps / 2 of the sum.
    tolerance = 4 * np.finfo(np.float32).eps * 1e3 * np.abs(reference.coef_).sum()
    np.testing.assert_allclose(_as_numpy(predictions), expected, rtol=0, atol=tolerance)
