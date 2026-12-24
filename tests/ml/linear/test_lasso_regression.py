"""LassoRegression and ElasticNetRegression against scikit-learn and the optimality conditions.

Both minimize, with l1_ratio = 1 for Lasso,

    1 / (2n) ||y - Xw - b||^2 + alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2).

The intercept b has no penalty, and alpha has the same scale as in scikit-learn.
"""

import numpy as np
import pytest
from sklearn import linear_model as sk

from tests.helpers import _as_numpy

_RNG = np.random.default_rng(2)
_BASE = _RNG.normal(size=(50, 5))
_BASE[:, 1] += 0.8 * _BASE[:, 0]  # correlated features need more than one pass
# Nonzero means: the intercept differs from the mean of y.
_X = _BASE * [1.0, 2.0, 0.5, 1.0, 3.0] + [3.0, -5.0, 1.0, 0.0, 10.0]
_Y = _X @ [2.0, -1.0, 0.0, 0.3, 0.1] - 4 + 0.3 * _RNG.normal(size=50)

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
# None is LassoRegression, a number is ElasticNetRegression with this l1_ratio.
_RATIOS = [None, 0.0, 0.5, 1.0]
_IDS = ["lasso", "ridge", "mixed", "elastic-lasso"]


def _model(ratio, alpha, **kwargs):
    from lunarlearn.ml.linear import ElasticNetRegression, LassoRegression

    # Small steps end the loop, so the solution is exact up to rounding.
    options = {"tol": 1e-13, "max_iter": 20_000, **kwargs}
    if ratio is None:
        return LassoRegression(alpha=alpha, **options)
    return ElasticNetRegression(alpha=alpha, l1_ratio=ratio, **options)


def _reference(ratio, alpha, n, fit_intercept=True):
    if ratio == 0:
        # The coordinate descent of scikit-learn is not meant for l1_ratio=0. n times the
        # objective is the objective of Ridge with n * alpha, which has a closed form.
        return sk.Ridge(alpha=n * alpha, fit_intercept=fit_intercept, tol=1e-12)
    options = {"alpha": alpha, "fit_intercept": fit_intercept, "tol": 1e-14, "max_iter": 200_000}
    return sk.Lasso(**options) if ratio is None else sk.ElasticNet(l1_ratio=ratio, **options)


def _l1_ratio(ratio):
    return 1.0 if ratio is None else ratio


def _largest_alpha(X, y, ratio, fit_intercept=True):
    """Return the smallest alpha for which all weights are 0: max_j |x_j^T y| / (n l1_ratio)."""
    if fit_intercept:
        X, y = X - X.mean(axis=0), y - y.mean()
    # With l1_ratio = 0 no alpha gives exact zeros. Use the scale of the other cases.
    return np.abs(X.T @ y).max() / len(X) / (_l1_ratio(ratio) or 1.0)


def _objective(X, y, w, b, alpha, ratio):
    residual, ratio = y - X @ w - b, _l1_ratio(ratio)
    penalty = ratio * np.abs(w).sum() + (1 - ratio) / 2 * w @ w
    return residual @ residual / (2 * len(X)) + alpha * penalty


def _weights(model):
    return _as_numpy(model.coef_), _as_numpy(model.intercept_)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("fraction", [1e-6, 0.02, 0.2, 0.7])
@pytest.mark.parametrize("ratio", _RATIOS, ids=_IDS)
def test_matches_sklearn(lunar, ratio, fraction, fit_intercept):
    alpha = fraction * _largest_alpha(_X, _Y, ratio, fit_intercept)
    ours = _model(ratio, alpha, fit_intercept=fit_intercept)
    assert ours.fit(_X, _Y) is ours
    reference = _reference(ratio, alpha, len(_X), fit_intercept).fit(_X, _Y)

    coef, intercept = _weights(ours)
    assert coef.shape == (5,)
    assert intercept.shape == ()
    np.testing.assert_allclose(coef, reference.coef_, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(intercept, reference.intercept_, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(coef == 0, reference.coef_ == 0)
    new = _X[::-3] * 1.5 - 1
    np.testing.assert_allclose(_as_numpy(ours.predict(new)), reference.predict(new), atol=1e-6)


@pytest.mark.parametrize("ratio", _RATIOS, ids=_IDS)
def test_optimality_conditions(lunar, ratio):
    # At the minimum the gradient of the smooth part, g = x_j^T r / n - alpha (1 - l1_ratio) w_j,
    # equals alpha l1_ratio sign(w_j) for w_j != 0 and is at most alpha l1_ratio for w_j = 0.
    alpha = 0.3 * _largest_alpha(_X, _Y, ratio)
    w, b = _weights(_model(ratio, alpha).fit(_X, _Y))
    residual, l1 = _Y - _X @ w - b, alpha * _l1_ratio(ratio)
    gradient = _X.T @ residual / len(_X) - alpha * (1 - _l1_ratio(ratio)) * w

    active = w != 0
    assert active.all() if ratio == 0 else 0 < active.sum() < 5
    assert abs(residual.mean()) < 1e-10  # the intercept has no penalty
    np.testing.assert_allclose(gradient[active], l1 * np.sign(w[active]), rtol=0, atol=1e-9)
    assert (np.abs(gradient[~active]) <= l1 + 1e-9).all()


@pytest.mark.parametrize("ratio", [None, 0.5, 1.0], ids=["lasso", "mixed", "elastic-lasso"])
def test_largest_alpha_gives_exact_zeros(lunar, ratio):
    limit = _largest_alpha(_X, _Y, ratio)
    for alpha in (1.0001 * limit, 10 * limit):
        coef, intercept = _weights(_model(ratio, alpha).fit(_X, _Y))
        np.testing.assert_array_equal(coef, np.zeros(5))
        np.testing.assert_allclose(intercept, _Y.mean(), rtol=1e-12)
    # Just below the limit a single feature enters the model.
    coef, _ = _weights(_model(ratio, 0.99 * limit).fit(_X, _Y))
    assert np.count_nonzero(coef) == 1


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("ratio", _RATIOS, ids=_IDS)
def test_zero_column(lunar, ratio, fit_intercept):
    # The column has the norm 0, so its update must not divide by zero.
    X = np.insert(_X, 2, 0.0, axis=1)
    alpha = 0.1 * _largest_alpha(_X, _Y, ratio, fit_intercept)
    coef, _ = _weights(_model(ratio, alpha, fit_intercept=fit_intercept).fit(X, _Y))
    without, _ = _weights(_model(ratio, alpha, fit_intercept=fit_intercept).fit(_X, _Y))
    assert coef[2] == 0
    np.testing.assert_allclose(np.delete(coef, 2), without, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("ratio", _RATIOS, ids=_IDS)
def test_more_features_than_samples(lunar, ratio, fit_intercept):
    # The weights of Lasso may not be unique here, but the predictions and the objective are.
    rng = np.random.default_rng(6)
    X = rng.normal(size=(12, 20)) + 2
    y = X[:, :3] @ [2.0, -1.0, 1.5] + 0.1 * rng.normal(size=12)
    alpha = 0.1 * _largest_alpha(X, y, ratio, fit_intercept)
    ours = _model(ratio, alpha, fit_intercept=fit_intercept).fit(X, y)
    reference = _reference(ratio, alpha, len(X), fit_intercept).fit(X, y)

    np.testing.assert_allclose(_as_numpy(ours.predict(X)), reference.predict(X), atol=1e-6)
    expected = _objective(X, y, reference.coef_, reference.intercept_, alpha, ratio)
    actual = _objective(X, y, *_weights(ours), alpha, ratio)
    assert actual == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("ratio", [None, 0.5], ids=["lasso", "mixed"])
def test_max_iter_and_tol_end_the_loop(lunar, ratio):
    alpha = 0.02 * _largest_alpha(_X, _Y, ratio)

    def objective(**kwargs):
        return _objective(_X, _Y, *_weights(_model(ratio, alpha, **kwargs).fit(_X, _Y)), alpha, ratio)

    # The features are correlated, so one pass over them is not enough.
    best, one_pass = objective(), objective(max_iter=1)
    assert one_pass > best * 1.01
    assert objective(tol=1e10) == pytest.approx(one_pass, rel=1e-12)
    assert best <= objective(max_iter=5) < one_pass


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ratio", _RATIOS, ids=_IDS)
def test_float32_with_offset(lunar, ratio, device):
    lunar.set_dtype("float32")
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    X = (_BASE + 1e3).astype(np.float32)
    y = (_BASE @ [2.0, -1.0, 0.0, 0.3, 0.1] - 4 + 0.3 * _RNG.normal(size=50)).astype(np.float32)
    exact = X.astype(np.float64), y.astype(np.float64)
    alpha = 0.1 * _largest_alpha(*exact, ratio)
    reference = _reference(ratio, alpha, len(X)).fit(*exact)
    # The default tol is 1e-4. Float32 weights cannot settle to the 1e-13 of the other tests.
    model = _model(ratio, alpha, tol=1e-6, max_iter=1000).fit(X, y)
    # As for LinearRegression: terms of size 1e3 * |w_j| are rounded in x @ w + b.
    tolerance = 4 * np.finfo(np.float32).eps * 1e3 * np.abs(reference.coef_).sum()
    actual = _as_numpy(model.predict(X))
    np.testing.assert_allclose(actual, reference.predict(exact[0]), rtol=0, atol=tolerance)


@pytest.mark.parametrize("ratio", [None, 0.5], ids=["lasso", "mixed"])
def test_float32_model_stays_in_float32(lunar, ratio):
    # The descent runs in float64 on the host. Its dtype must not leak into the model.
    lunar.set_dtype("float32")
    model = _model(ratio, 0.1, max_iter=5).fit(_X, _Y)
    for values in (model.coef_, model.intercept_, model.predict(_X)):
        assert values.dtype == np.float32
