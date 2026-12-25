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


# ======================================================
# Units of X and y
# ======================================================
_NAMES = {None: "lasso", 0.5: "mixed"}


def _use(lunar, device, dtype):
    lunar.set_dtype(dtype)
    if device == "gpu":
        lunar.use_gpu(warmup=False)


def _in_units(ratio, alpha, x_unit, y_unit=1.0):
    """Return alpha and l1_ratio which describe the same model for the data X x_unit, y y_unit.

    The weights are then w y_unit / x_unit. All terms of the objective have to grow y_unit**2
    times, so the strength alpha l1_ratio of |w| needs the factor x_unit y_unit, and the
    strength alpha (1 - l1_ratio) of w^2 needs x_unit**2.
    """
    l1 = alpha * _l1_ratio(ratio) * x_unit * y_unit
    l2 = alpha * (1 - _l1_ratio(ratio)) * x_unit**2
    return l1 + l2, None if ratio is None else l1 / (l1 + l2)


def _correlated(seed=1, n=200, d=6):
    """Return standardized features with a common part, and y with the standard deviation 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) + 3 * rng.normal(size=(n, 1))
    y = X @ rng.normal(size=d) + 0.5 * rng.normal(size=n)
    return (X - X.mean(axis=0)) / X.std(axis=0), (y - y.mean()) / y.std()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("unit", [1e7, 1e-5, 1e-7, 1e-12])
@pytest.mark.parametrize("ratio", _NAMES, ids=_NAMES.values())
def test_units_of_the_features_do_not_matter(lunar, ratio, unit, dtype, device):
    # Only eps can break the scaling here: with tol=0 the loop makes all its passes (K-717).
    _use(lunar, device, dtype)
    tolerance = {"float64": 1e-9, "float32": 2e-5}[dtype]
    X, y = _BASE + [1.0, -2.0, 0.0, 0.5, 1.0], _Y / _Y.std()
    for fit_intercept in (True, False):
        alpha, scaled_ratio = _in_units(ratio, 0.05, unit)
        model = _model(scaled_ratio, alpha, fit_intercept=fit_intercept, tol=0.0, max_iter=300)
        predictions = _as_numpy(model.fit(X * unit, y).predict(X * unit))
        # 1 - l1_ratio loses digits for a tiny l1_ratio or L2 part, so the oracle gets the
        # strengths which the model really has, converted back to the features of the size 1.
        exact = _in_units(scaled_ratio, alpha, 1 / unit)
        reference = _reference(exact[1], exact[0], len(X), fit_intercept).fit(X, y)
        np.testing.assert_allclose(predictions, reference.predict(X), rtol=0, atol=tolerance)
        weights = _as_numpy(model.coef_).astype(np.float64) * unit
        np.testing.assert_allclose(weights, reference.coef_, rtol=0, atol=tolerance)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ratio", _NAMES, ids=_NAMES.values())
def test_different_units_of_the_features(lunar, ratio, dtype, device):
    # One alpha cannot follow several units. Without a penalty the model is least squares.
    _use(lunar, device, dtype)
    tolerance = {"float64": 1e-9, "float32": 2e-5}[dtype]
    X, y = _BASE + [1.0, -2.0, 0.0, 0.5, 1.0], _Y / _Y.std()
    units = np.array([1e7, 1e-5, 1e-7, 1e-12, 1.0])
    for fit_intercept in (True, False):
        model = _model(ratio, 0.0, fit_intercept=fit_intercept, tol=0.0, max_iter=300)
        predictions = _as_numpy(model.fit(X * units, y).predict(X * units))
        reference = sk.LinearRegression(fit_intercept=fit_intercept).fit(X, y)
        np.testing.assert_allclose(predictions, reference.predict(X), rtol=0, atol=tolerance)
        weights = _as_numpy(model.coef_).astype(np.float64) * units
        np.testing.assert_allclose(weights, reference.coef_, rtol=0, atol=tolerance)


@pytest.mark.parametrize("unit", [1.0, 1e-3])
@pytest.mark.parametrize("ratio", _NAMES, ids=_NAMES.values())
def test_eps_is_relative_to_the_squared_norm(lunar, ratio, unit):
    # For one feature a single pass gives w = S(x^T y, l1) / ((1 + eps) ||x||^2 + l2). The L2
    # penalty of the user is not multiplied by 1 + eps.
    x, y = _BASE[:, 0] * unit, _Y
    rho, norm = x @ y, x @ x
    alpha = 0.4 * abs(rho) / len(x)
    l1 = len(x) * alpha * _l1_ratio(ratio)
    l2 = len(x) * alpha * (1 - _l1_ratio(ratio))
    model = _model(ratio, alpha, fit_intercept=False).fit(x, y, eps=0.1)
    expected = np.sign(rho) * (abs(rho) - l1) / (1.1 * norm + l2)
    np.testing.assert_allclose(_as_numpy(model.coef_), [expected], rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(
    ("x_unit", "y_unit"),
    [(1e-4, 1.0), (1.0, 1.0), (1e4, 1.0), (1e6, 1.0), (1.0, 1e-4), (1.0, 1e4)],
)
@pytest.mark.parametrize("ratio", _NAMES, ids=_NAMES.values())
def test_default_tol_does_not_depend_on_units(lunar, ratio, x_unit, y_unit, dtype, device):
    # Large features or a small y make the weights small, but not the errors of the predictions.
    # The correlations are 0.9, so the descent is slow: tol = 1e-4 would leave errors of 2e-3.
    from lunarlearn.ml.linear import ElasticNetRegression, LassoRegression

    _use(lunar, device, dtype)
    X, y = _correlated()
    X, y = X * x_unit, y * y_unit
    alpha, scaled_ratio = _in_units(ratio, 0.003, x_unit, y_unit)
    if ratio is None:
        model = LassoRegression(alpha=alpha)
    else:
        model = ElasticNetRegression(alpha=alpha, l1_ratio=scaled_ratio)
    # The oracle has the same data in the same units.
    options = {"alpha": alpha, "tol": 1e-13, "max_iter": 200_000}
    reference = sk.Lasso(**options) if ratio is None else sk.ElasticNet(l1_ratio=scaled_ratio, **options)
    expected = reference.fit(X, y).predict(X)
    assert expected.std() > 0.8 * y.std()
    predictions = _as_numpy(model.fit(X, y).predict(X))
    np.testing.assert_allclose(predictions, expected, rtol=0, atol=1e-3 * y.std())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ratio", _NAMES, ids=_NAMES.values())
def test_constant_target(lunar, ratio, device):
    # After centering y = 0, so the limit tol ||y|| is 0 and nothing may be divided by it.
    _use(lunar, device, "float32")
    model = _model(ratio, 0.1, tol=1e-5).fit(_X, np.full(len(_X), 0.7))
    coef, intercept = _weights(model)
    np.testing.assert_array_equal(coef, np.zeros(5))
    np.testing.assert_allclose(intercept, 0.7, rtol=1e-7)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ratio", [None, 1.0], ids=["lasso", "elastic-lasso"])
@pytest.mark.xfail(strict=True, reason="K-765")
def test_square_of_the_target_outside_float32(lunar, ratio, device):
    # ||y||^2 is near 1e42. An infinite limit would end the descent after the first pass.
    _use(lunar, device, "float32")
    X, y = _correlated()
    expected = _reference(ratio, 0.003, len(X)).fit(X, y).predict(X)
    unit = 1e20
    # Without a penalty on w^2 the weights, the predictions and alpha have the unit of y.
    model = _model(ratio, 0.003 * unit, tol=1e-5).fit(X, y * unit)
    predictions = _as_numpy(model.predict(X)).astype(np.float64) / unit
    np.testing.assert_allclose(predictions, expected, rtol=0, atol=1e-3)
