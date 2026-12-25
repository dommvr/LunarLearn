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
    "fit_intercept", [True, False], ids=["bias", "no-bias"]
)
@pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0])
@pytest.mark.parametrize("name", ["synthetic", "vector", "wide", "diabetes"])
def test_ridge_matches_sklearn(lunar, name, alpha, fit_intercept):
    from lunarlearn.ml.linear import RidgeRegression

    ours = RidgeRegression(alpha=alpha, fit_intercept=fit_intercept)
    _check(ours, sk.Ridge(alpha=alpha, fit_intercept=fit_intercept), *_data(name), rtol=1e-8)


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
        "LinearRegression",
        "RidgeRegression",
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


# ======================================================
# Units of the features and dependent columns
# ======================================================
# The matrix has one unit per column, so a penalty that ignores the units shows in every row.
_UNITS = {
    "1e7": 1e7,
    "1e-5": 1e-5,
    "1e-7": 1e-7,
    "1e-12": 1e-12,
    "mixed": np.array([1e7, 1e-5, 1e-7, 1e-12]),
}


def _use(lunar, device, dtype):
    lunar.set_dtype(dtype)
    if device == "gpu":
        lunar.use_gpu(warmup=False)


def _correlated(seed, n=40, d=4):
    """Return features of the size 1 with nonzero means and a target of the size 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X[:, 1] += 0.8 * X[:, 0]
    y = X @ rng.normal(size=d) + 0.3 * rng.normal(size=n)
    return X + rng.normal(size=d), y / y.std() + rng.normal()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("unit", _UNITS)
@pytest.mark.parametrize("name", ["LinearRegression", "RidgeRegression"])
def test_units_of_the_features_do_not_matter(lunar, name, unit, dtype, device):
    # For the features X u the weights are w / u and the predictions stay the same. The penalty
    # alpha ||w||^2 keeps its value with alpha u^2, but one alpha cannot follow several units.
    from lunarlearn.ml import linear

    _use(lunar, device, dtype)
    units = _UNITS[unit]
    alpha = 0.0 if name == "LinearRegression" or unit == "mixed" else 2.0
    tolerance = {"float64": 1e-9, "float32": 2e-5}[dtype]
    for fit_intercept in (True, False):
        X, y = _correlated(3)
        reference = sk.Ridge(alpha=alpha, fit_intercept=fit_intercept, solver="svd").fit(X, y)
        kwargs = {"alpha": alpha * units**2} if alpha else {}
        if name == "RidgeRegression" and not alpha:
            kwargs = {"alpha": 0.0}
        model = getattr(linear, name)(fit_intercept=fit_intercept, **kwargs)
        predictions = _as_numpy(model.fit(X * units, y).predict(X * units))
        assert predictions.dtype == dtype
        # The weights and the standard deviation of y are about 1, so these errors are relative.
        np.testing.assert_allclose(predictions, reference.predict(X), rtol=0, atol=tolerance)
        weights = _as_numpy(model.coef_).astype(np.float64) * units
        np.testing.assert_allclose(weights, reference.coef_, rtol=0, atol=tolerance)


def _add_dependent_column(X, kind):
    if kind == "duplicate":
        column = X[:, 0]
    elif kind == "sum":
        column = X[:, 0] + X[:, 1]
    else:
        column = np.full(len(X), {"zero": 0.0, "constant": 0.7}[kind])
    return np.column_stack([X, column])


def _dependent(kind, units, dtype, seed):
    """Return features without a unique solution, y and features of the size 1 for the oracle."""
    base, y = _correlated(seed, *((8, 12) if kind == "wide" else (40, 4)))
    # Whole numbers: the sum of two columns is exact also in float32.
    base = np.round(base)
    # Units below 1 are left out: an absolute eps is too large for them (K-715).
    exponents = np.random.default_rng(seed).uniform(0, 6, size=base.shape[1])
    X = base * {"one": 1.0, "thousand": 1e3, "mixed": 10.0**exponents}[units]
    X = X.astype(dtype)
    # Units, duplicates and sums do not change the set of possible predictions X w.
    if kind != "wide":
        X = _add_dependent_column(X, kind).astype(dtype)
    if kind == "constant":
        base = _add_dependent_column(base, kind)
    return X, y, base


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("units", ["one", "thousand", "mixed"])
@pytest.mark.parametrize("kind", ["duplicate", "sum", "zero", "constant", "wide"])
@pytest.mark.parametrize("name", ["LinearRegression", "RidgeRegression"])
def test_dependent_columns(lunar, name, kind, units, dtype, device):
    # Many weights give the same residuals, so only the predictions for the training data are
    # unique. Whether rounding makes X^T X singular depends on the data, hence many data sets.
    from lunarlearn.ml import linear

    _use(lunar, device, dtype)
    kwargs = {} if name == "LinearRegression" else {"alpha": 0.0}
    tolerance = {"float64": 1e-9, "float32": 1e-4}[dtype]
    for seed in range(16):
        X, y, base = _dependent(kind, units, dtype, seed)
        # A constant column adds nothing with an intercept, but it is an intercept without one.
        fit_intercept = seed % 2 == 0
        reference = sk.LinearRegression(fit_intercept=fit_intercept).fit(base, y)
        model = getattr(linear, name)(fit_intercept=fit_intercept, **kwargs).fit(X, y)
        for values in (model.coef_, model.intercept_):
            assert np.isfinite(_as_numpy(values)).all()
        # The standard deviation of y is 1.
        predictions = _as_numpy(model.predict(X))
        np.testing.assert_allclose(predictions, reference.predict(base), rtol=0, atol=tolerance)


@pytest.mark.parametrize("unit", [1.0, 1e-3])
def test_eps_is_relative_to_the_squared_norm(lunar, unit):
    # For one feature w = x^T y / (||x||^2 + p) with p = max(alpha, eps ||x||^2).
    from lunarlearn.ml.linear import LinearRegression, RidgeRegression

    x, y = _X[:, 0] * unit, _Y
    norm = x @ x
    for alpha_share, share in [(None, 0.1), (0.0, 0.1), (0.03, 0.1), (0.5, 0.5)]:
        if alpha_share is None:
            model = LinearRegression(fit_intercept=False)
        else:
            model = RidgeRegression(alpha=alpha_share * norm, fit_intercept=False)
        weight = _as_numpy(model.fit(x, y, eps=0.1).coef_)
        np.testing.assert_allclose(weight, [x @ y / (norm * (1 + share))], rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["LinearRegression", "RidgeRegression"])
def test_float32_strongly_correlated_columns(lunar, name, device):
    # The penalty against singular matrices must stay invisible for columns that are only similar.
    from lunarlearn.ml import linear

    _use(lunar, device, "float32")
    kwargs = {} if name == "LinearRegression" else {"alpha": 0.0}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(200, 4))
        X[:, 1] = 0.99 * X[:, 0] + np.sqrt(1 - 0.99**2) * X[:, 1]
        X = X.astype(np.float32)
        # Opposite weights: the target lies in the direction in which the columns differ. X^T X
        # is 100 times smaller there, so the penalty 1.2e-6 ||x_j||^2 changes w by about 1.2e-4.
        y = (X @ [5.0, -5.0, 1.0, 0.5] + 0.1 * rng.normal(size=200)).astype(np.float32)
        expected = sk.LinearRegression().fit(X.astype(np.float64), y.astype(np.float64))
        model = getattr(linear, name)(**kwargs).fit(X, y)
        difference = _as_numpy(model.predict(X)) - expected.predict(X.astype(np.float64))
        assert np.abs(difference).max() < 5e-4 * y.std()


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_small_alpha_with_large_features(lunar, fit_intercept):
    # With 3 samples and 6 features alpha alone selects the weights in the directions without
    # data. A penalty eps ||x_j||^2 of about 1e-6 on top of alpha = 1e-3 would change them.
    from lunarlearn.ml.linear import RidgeRegression

    rng = np.random.default_rng(5)
    X = rng.normal(size=(3, 6)) * 1e3 * [1.0, 2.0, 0.5, 1.0, 3.0, 1.0]
    y, new = rng.normal(size=3), rng.normal(size=(5, 6)) * 1e3
    reference = sk.Ridge(alpha=1e-3, fit_intercept=fit_intercept, solver="svd").fit(X, y)
    model = RidgeRegression(alpha=1e-3, fit_intercept=fit_intercept).fit(X, y)
    # The eigenvalues of the matrix are between 1e-3 and 1e7, so rounding costs 10 digits.
    pairs = [(model.coef_, reference.coef_), (model.predict(new), reference.predict(new))]
    for actual, expected in pairs:
        tolerance = 1e-4 * np.abs(expected).max()
        np.testing.assert_allclose(_as_numpy(actual), expected, rtol=0, atol=tolerance)


# Squares of features below about 1e-19 are not normal numbers in float32. The CPU still keeps some
# digits of them, and the GPU replaces them by 0.
def _tiny_cases():
    for device in ("cpu", "gpu"):
        for kind in ("all", "one"):
            for unit in (1e-17, 1e-19, 1e-20, 1e-21, 1e-22, 1e-23, 1e-30):
                for fit_intercept in (True, False):
                    # Without centering the squares are a bit larger.
                    limit = {"all": 1e-21, "one": 1e-22 if fit_intercept else 1e-23}[kind]
                    marks = []
                    if device == "gpu":
                        limit, marks = 1e-20, [pytest.mark.gpu]
                    if unit <= limit:
                        marks.append(pytest.mark.xfail(strict=True, reason="K-774"))
                    yield pytest.param(kind, unit, device, fit_intercept, marks=marks)


@pytest.mark.parametrize("name", ["LinearRegression", "RidgeRegression"])
@pytest.mark.parametrize(("kind", "unit", "device", "fit_intercept"), _tiny_cases())
def test_tiny_features(lunar, kind, unit, device, name, fit_intercept):
    # The weights w / u are large, but finite, and the predictions do not depend on the unit u.
    from lunarlearn.ml import linear

    _use(lunar, device, "float32")
    units = np.full(4, unit) if kind == "all" else np.array([1.0, unit, 1.0, 1.0])
    X, y = _correlated(3)
    reference = sk.LinearRegression(fit_intercept=fit_intercept).fit(X, y)
    kwargs = {} if name == "LinearRegression" else {"alpha": 0.0}
    model = getattr(linear, name)(fit_intercept=fit_intercept, **kwargs).fit(X * units, y)
    predictions = _as_numpy(model.predict(X * units))
    np.testing.assert_allclose(predictions, reference.predict(X), rtol=0, atol=1e-4)
    weights = _as_numpy(model.coef_).astype(np.float64) * units
    np.testing.assert_allclose(weights, reference.coef_, rtol=0, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("unit", [1e-20, 1e-23])
def test_alpha_of_tiny_features(lunar, unit, device):
    # alpha is much larger than ||x_j||^2, so w = X^T y / alpha, and the predictions are mean(y).
    from lunarlearn.ml.linear import RidgeRegression

    _use(lunar, device, "float32")
    X, y = _correlated(3)
    # The svd solver ignores singular values below 1e-15.
    reference = sk.Ridge(alpha=0.1, solver="cholesky").fit(X * unit, y)
    model = RidgeRegression(alpha=0.1).fit(X * unit, y)
    tolerance = 1e-5 * np.abs(reference.coef_).max()
    np.testing.assert_allclose(
        _as_numpy(model.coef_).astype(np.float64), reference.coef_, rtol=0, atol=tolerance
    )
    predictions = _as_numpy(model.predict(X * unit))
    np.testing.assert_allclose(predictions, reference.predict(X * unit), rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["LinearRegression", "RidgeRegression"])
def test_tiny_constant_feature_has_no_weight(lunar, name, device):
    # After centering nothing is left. A rounding error must not grow into a feature.
    from lunarlearn.ml import linear

    _use(lunar, device, "float32")
    X, y = _correlated(3)
    reference = sk.LinearRegression().fit(X, y)
    kwargs = {} if name == "LinearRegression" else {"alpha": 0.0}
    X = np.column_stack([X, np.full(len(X), 7e-22)])
    model = getattr(linear, name)(**kwargs).fit(X, y)
    assert _as_numpy(model.coef_)[4] == 0
    predictions = _as_numpy(model.predict(X))
    np.testing.assert_allclose(predictions, reference.predict(X[:, :4]), rtol=0, atol=2e-5)
