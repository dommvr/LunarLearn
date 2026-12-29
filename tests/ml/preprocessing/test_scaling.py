"""Scalers against scikit-learn: arguments, attributes, constant columns and float32."""

from functools import lru_cache

import numpy as np
import pytest
from sklearn import preprocessing as sk

from tests.helpers import _as_numpy

# Columns with different scales and offsets, without constant columns.
_RNG = np.random.default_rng(3)
_X = _RNG.normal(size=(40, 4)) * [1.0, 250.0, 0.02, 3.0] + [0.0, -1e3, 5.0, 40.0]
_NEW = _RNG.normal(size=(7, 4)) * [2.0, 400.0, 0.1, 5.0] + [1.0, -8e2, 5.0, 30.0]

_CASES = [
    ("StandardScaler", {}, ("mean_", "scale_")),
    ("StandardScaler", {"with_mean": False}, ("scale_",)),
    ("StandardScaler", {"with_std": False}, ("mean_",)),
    ("StandardScaler", {"with_mean": False, "with_std": False}, ()),
    ("MinMaxScaler", {}, ("data_min_", "data_max_", "data_range_", "scale_", "min_")),
    ("MinMaxScaler", {"feature_range": (-2, 3)}, ("data_range_", "scale_", "min_")),
    ("MinMaxScaler", {"feature_range": (5.0, 5.5)}, ("data_range_", "scale_", "min_")),
    ("MaxAbsScaler", {}, ("max_abs_",)),
    ("RobustScaler", {}, ("center_", "scale_")),
    ("RobustScaler", {"with_centering": False}, ("scale_",)),
    ("RobustScaler", {"with_scaling": False}, ("center_",)),
    ("RobustScaler", {"with_centering": False, "with_scaling": False}, ()),
    ("RobustScaler", {"quantile_range": (10.0, 65.0)}, ("center_", "scale_")),
    ("RobustScaler", {"quantile_range": (0, 100)}, ("center_", "scale_")),
]
_IDS = [f"{name}-{'-'.join(map(str, kwargs.values())) or 'default'}" for name, kwargs, _ in _CASES]
_SCALERS = ("StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler")


def _pair(name, kwargs=None):
    from lunarlearn.ml import preprocessing

    kwargs = kwargs or {}
    return getattr(preprocessing, name)(**kwargs), getattr(sk, name)(**kwargs)


@pytest.mark.parametrize(("name", "kwargs", "attributes"), _CASES, ids=_IDS)
def test_scaler_matches_sklearn(lunar, name, kwargs, attributes):
    ours, reference = _pair(name, kwargs)
    ours.fit(lunar.Tensor(_X))
    reference.fit(_X)

    # A disabled step has None in scikit-learn and a neutral array here, so only used
    # attributes are compared.
    for attribute in attributes:
        actual = _as_numpy(getattr(ours, attribute))
        np.testing.assert_allclose(
            actual, getattr(reference, attribute), rtol=1e-12, err_msg=attribute
        )
    assert ours.n_features_ == reference.n_features_in_

    for values in (_X, _NEW):
        scaled = ours.transform(lunar.Tensor(values))
        np.testing.assert_allclose(scaled.numpy(), reference.transform(values), rtol=1e-10, atol=1e-10)
        # Scaled values of another origin, not only the output of transform.
        restored = ours.inverse_transform(lunar.Tensor(values))
        np.testing.assert_allclose(restored.numpy(), reference.inverse_transform(values), rtol=1e-10)
        np.testing.assert_allclose(ours.inverse_transform(scaled).numpy(), values, rtol=1e-10)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("StandardScaler", {"with_mean": False, "with_std": False}),
        ("RobustScaler", {"with_centering": False, "with_scaling": False}),
    ],
)
def test_disabled_scaler_copies_data(lunar, name, kwargs):
    # Without any step the result has the values of X, but it must not be the array of the user.
    ours, _ = _pair(name, kwargs)
    X = lunar.Tensor(_X)
    ours.fit(X)
    for method in (ours.transform, ours.inverse_transform):
        result = method(X)
        np.testing.assert_array_equal(result.numpy(), _X)
        assert not np.shares_memory(result.data, X.data)


# ======================================================
# Constant and nearly constant columns
# ======================================================
@pytest.mark.parametrize("name", _SCALERS)
# The mean of equal numbers may differ from them by rounding, e.g. for 0.1.
@pytest.mark.parametrize("constant", [0.0, 5.0, 0.1, -12345.6])
def test_constant_column_has_scale_one(lunar, name, constant):
    ours, reference = _pair(name)
    values = _X[:, :2].copy()
    values[:, 1] = constant
    ours.fit(lunar.Tensor(values))
    reference.fit(values)

    if name != "MaxAbsScaler":  # Here a constant column has a scale unless it is zero.
        assert _as_numpy(ours.scale_)[1] == 1
    for data in (values, values + 1):
        actual = ours.transform(lunar.Tensor(data))
        np.testing.assert_allclose(actual.numpy(), reference.transform(data), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ours.inverse_transform(actual).numpy(), data, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    ("name", "attribute"),
    [
        ("MinMaxScaler", "data_range_"),
        ("MinMaxScaler", "data_min_"),
        ("MinMaxScaler", "data_max_"),
        ("MaxAbsScaler", "max_abs_"),
    ],
)
def test_attributes_describe_a_zero_column(lunar, name, attribute):
    # The range and the maximum of the data are 0. Only the divisor is replaced by 1.
    ours, reference = _pair(name)
    values = _X[:, :2].copy()
    values[:, 1] = 0
    ours.fit(lunar.Tensor(values))
    reference.fit(values)
    np.testing.assert_allclose(
        _as_numpy(getattr(ours, attribute)), getattr(reference, attribute), rtol=1e-12
    )


@pytest.mark.parametrize("name", _SCALERS)
def test_small_units_are_not_constant(lunar, name):
    # A column in small units has a standard deviation of 1e-8, which is not a rounding error.
    ours, reference = _pair(name)
    values = _X[:, :1] * 1e-8
    actual = ours.fit(lunar.Tensor(values)).transform(lunar.Tensor(values))
    np.testing.assert_allclose(actual.numpy(), reference.fit_transform(values), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("name", _SCALERS)
def test_single_sample(lunar, name):
    ours, reference = _pair(name)
    ours.fit(lunar.Tensor(_X[:1]))
    reference.fit(_X[:1])
    np.testing.assert_allclose(
        ours.transform(lunar.Tensor(_NEW)).numpy(), reference.transform(_NEW), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "steps",
    [
        # The values differ only in the last digit, which is a rounding error: scale 1.
        [0, 1, 0, 1],
        # The mean 1 + 2.5 eps is not a float64 number, so the centered data have a mean of 0.5 eps.
        [0, 5],
        # About 70 eps. The limit must stay close to the precision of the dtype.
        [0, 100, 200, 50],
    ],
    ids=["rounding", "rounded-mean", "small-spread"],
)
def test_standard_scaler_nearly_constant_column(lunar, steps):
    values = 1 + np.finfo(np.float64).eps * np.array(steps, dtype=np.float64)[:, None]
    ours, reference = _pair("StandardScaler")
    ours.fit(lunar.Tensor(values))
    np.testing.assert_allclose(_as_numpy(ours.scale_), reference.fit(values).scale_, rtol=1e-6)


def test_float32_long_constant_column(lunar):
    # Rounding errors grow with the number of rows. Here the computed deviation exceeds
    # eps * |mean|, so only the comparison of the extremes shows that the column is constant.
    lunar.set_dtype("float32")
    values = np.full((200_000, 2), 0.1, dtype=np.float32)
    values[:, 1] = np.random.default_rng(0).normal(size=len(values))
    ours, _ = _pair("StandardScaler")
    assert _as_numpy(ours.fit(lunar.Tensor(values)).scale_)[0] == 1


# ======================================================
# Float32 with a large offset
# ======================================================
_OFFSET = 1e4
_ULP = float(np.spacing(np.float32(_OFFSET)))  # 2**-10


def _shifted(samples):
    values = np.random.default_rng(5).normal(size=(samples, 2)) * [1.0, 4.0] + _OFFSET
    return values.astype(np.float32)


@pytest.mark.parametrize(
    ("name", "samples"),
    [
        *((name, samples) for name in _SCALERS[1:] for samples in (50, 2000)),
        ("StandardScaler", 50),
        # Rounding errors of the float32 sum grow with the number of samples.
        ("StandardScaler", 2000),
    ],
)
def test_float32_with_offset(lunar, name, samples):
    lunar.set_dtype("float32")
    values = _shifted(samples)
    ours, reference = _pair(name)
    reference.fit(values.astype(np.float64))
    expected = reference.transform(values.astype(np.float64))

    ours.fit(lunar.Tensor(values))
    actual = ours.transform(lunar.Tensor(values))
    assert actual.dtype == np.float32

    # The stored center is rounded to float32, which moves x - center by half a unit in the last
    # place (ulp) of the offset. One ulp leaves the same margin for the other operations.
    # MinMaxScaler computes x * scale + min, like scikit-learn, and both terms are about
    # offset * scale. MaxAbsScaler gives values near 1.
    scale = np.ones(2) if name == "MaxAbsScaler" else reference.scale_
    if name == "MaxAbsScaler":
        tolerance = 4 * np.finfo(np.float32).eps
    elif name == "MinMaxScaler":
        tolerance = 2 * _ULP * scale
    else:
        tolerance = _ULP / scale
    error = np.abs(actual.numpy().astype(np.float64) - expected).max(axis=0)
    assert (error <= tolerance).all(), f"error {error}, tolerance {tolerance}"

    restored = ours.inverse_transform(actual).numpy()
    assert np.abs(restored.astype(np.float64) - values).max() <= 3 * _ULP


@pytest.mark.parametrize("name", _SCALERS)
def test_float32_constant_column_with_offset(lunar, name):
    # The rounded mean differs from the constant, so the computed variance is not exactly zero.
    lunar.set_dtype("float32")
    values = _shifted(50)
    values[:, 1] = np.float32(10000.1)
    ours, reference = _pair(name)
    ours.fit(lunar.Tensor(values))
    reference.fit(values.astype(np.float64))
    new = values + np.float32(1)
    actual = ours.transform(lunar.Tensor(new)).numpy()[:, 1]
    expected = reference.transform(new.astype(np.float64))[:, 1]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2 * _ULP)


# ======================================================
# Float32 with millions of samples
# ======================================================
def _device_params(**problems):
    """Return one parameter per device, with the number of a known problem on it."""
    params = []
    for device in ("cpu", "gpu"):
        marks = [pytest.mark.gpu] if device == "gpu" else []
        if device in problems:
            marks.append(pytest.mark.xfail(strict=True, reason=problems[device]))
        params.append(pytest.param(device, marks=marks))
    return params


def _use(lunar, device):
    lunar.set_dtype("float32")
    if device == "gpu":
        lunar.use_gpu(warmup=False)


@lru_cache(maxsize=1)
def _long_data():
    """Return N(0, 1) and N(1e4, 1) in float32 with their float64 means and deviations."""
    values = np.random.default_rng(11).standard_normal((2_000_000, 2), dtype=np.float32)
    values[:, 1] += np.float32(_OFFSET)
    exact = values.astype(np.float64)
    return values, exact.mean(axis=0), exact.std(axis=0)


@pytest.mark.parametrize("device", _device_params())
def test_float32_mean_of_millions_of_samples(lunar, device):
    # Adding rows one after another loses digits: the partial sum reaches 2e10, where
    # neighboring float32 values differ by 2048. The error must not grow with the rows.
    _use(lunar, device)
    values, mean, _ = _long_data()
    ours, _ = _pair("StandardScaler")
    actual = _as_numpy(ours.fit(lunar.Tensor(values)).mean_)
    # One unit in the last place of the offset: half from rounding the result, half to spare.
    np.testing.assert_allclose(actual.astype(np.float64), mean, rtol=0, atol=_ULP)


@pytest.mark.parametrize("device", _device_params())
def test_float32_scale_of_millions_of_samples(lunar, device):
    # The sum of squares has the same rounding errors as the sum in the mean, also without
    # an offset. 1e-6 is about 8 eps.
    _use(lunar, device)
    values, _, std = _long_data()
    ours, _ = _pair("StandardScaler")
    actual = _as_numpy(ours.fit(lunar.Tensor(values)).scale_)
    np.testing.assert_allclose(actual.astype(np.float64), std, rtol=1e-6)


@pytest.mark.parametrize("device", _device_params())
def test_float32_mean_of_a_long_constant_column(lunar, device):
    _use(lunar, device)
    # A single column would lie next to each other in memory, where NumPy sums accurately.
    values = np.full((200_000, 2), 10000.1, dtype=np.float32)
    ours, _ = _pair("StandardScaler")
    actual = _as_numpy(ours.fit(lunar.Tensor(values)).mean_)
    np.testing.assert_allclose(
        actual.astype(np.float64), values[0].astype(np.float64), rtol=0, atol=_ULP
    )


# ======================================================
# Float32 with very large and very small units
# ======================================================
_RANGE_X = np.random.default_rng(8).normal(size=(40, 2)) * [1.0, 0.5] + [0.0, 1.0]


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("unit", [1e30, 1e20, 1e-22, 1e-30])
def test_standard_scaler_float32_range(lunar, unit, device):
    # Squares of these values overflow to infinity or underflow to 0 in float32, but the
    # standard deviation itself is an ordinary float32 number.
    _use(lunar, device)
    values = (_RANGE_X * unit).astype(np.float32)
    exact = values.astype(np.float64) / unit
    ours, reference = _pair("StandardScaler")
    expected = reference.fit_transform(exact)
    actual = ours.fit(lunar.Tensor(values)).transform(lunar.Tensor(values))

    for attribute in ("mean_", "scale_"):
        stored = _as_numpy(getattr(ours, attribute)).astype(np.float64) / unit
        np.testing.assert_allclose(stored, getattr(reference, attribute), rtol=1e-6, err_msg=attribute)
    # |x| / scale is at most 5, so the difference x - mean loses a few eps of this value.
    np.testing.assert_allclose(_as_numpy(actual), expected, rtol=0, atol=2e-6)
    restored = _as_numpy(ours.inverse_transform(actual)).astype(np.float64) / unit
    np.testing.assert_allclose(restored, exact, rtol=0, atol=2e-6)


# ======================================================
# RobustScaler with one feature
# ======================================================
@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_robust_scaler_with_one_feature(lunar, dtype, device):
    # CuPy reads outside the array for two quantiles of a matrix (n, 1), so the scale is random.
    # A single case could be right by chance, therefore one test covers all of them.
    _use(lunar, device)
    lunar.set_dtype(dtype)
    rng = np.random.default_rng(9)
    for quantile_range in ((25.0, 75.0), (10.0, 65.0)):
        for n in (1, 2, 7, 50, 1000):
            for column in (rng.normal(size=(n, 1)) * 3 + 2, np.full((n, 1), 0.1)):
                column = column.astype(dtype)
                ours, reference = _pair("RobustScaler", {"quantile_range": quantile_range})
                expected = reference.fit_transform(column.astype(np.float64))
                # Interpolation between two samples rounds a few times at the size of the data.
                tolerance = 4 * np.finfo(dtype).eps * np.abs(column).max()
                for values in (column, column[:, 0]):
                    actual = _as_numpy(ours.fit(lunar.Tensor(values)).transform(lunar.Tensor(values)))
                    case = f"n={n}, {quantile_range}, X {values.shape}"
                    for attribute in ("center_", "scale_"):
                        np.testing.assert_allclose(
                            _as_numpy(getattr(ours, attribute)).astype(np.float64),
                            getattr(reference, attribute),
                            rtol=0, atol=tolerance, err_msg=f"{attribute}, {case}",
                        )
                    scaled = tolerance / reference.scale_[0] * (1 + np.abs(expected).max())
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=scaled, err_msg=case)


# ======================================================
# Arguments
# ======================================================
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("MinMaxScaler", {"feature_range": (0.0, 0.5, 1.0)}),
        ("MinMaxScaler", {"feature_range": (1.0, 0.0)}),
        ("MinMaxScaler", {"feature_range": (1.0, 1.0)}),
        ("RobustScaler", {"quantile_range": (25.0,)}),
        ("RobustScaler", {"quantile_range": (75.0, 25.0)}),
        ("RobustScaler", {"quantile_range": (-1.0, 75.0)}),
        ("RobustScaler", {"quantile_range": (25.0, 101.0)}),
    ],
)
def test_wrong_arguments(lunar, name, kwargs):
    # scikit-learn checks the arguments in fit, so both places are accepted.
    from lunarlearn.ml import preprocessing

    with pytest.raises(ValueError, match="range"):
        getattr(preprocessing, name)(**kwargs).fit(lunar.Tensor(_X))


@pytest.mark.parametrize(
    "feature_range",
    [
        (0.0, np.inf),
        (-np.inf, 0.0),
        (-np.inf, np.inf),
        (np.nan, 1.0),
        (0.0, np.nan),
    ],
    ids=str,
)
def test_feature_range_must_be_finite(lunar, feature_range):
    # An infinite range gives an infinite scale and NaN in the result.
    from lunarlearn.ml.preprocessing import MinMaxScaler

    with pytest.raises(ValueError, match="feature_range"):
        MinMaxScaler(feature_range=feature_range).fit(lunar.Tensor(_X))


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("MinMaxScaler", {"feature_range": (0.25, 0.5, 1.5)}),
        ("MinMaxScaler", {"feature_range": (1.5, 0.25)}),
        ("RobustScaler", {"quantile_range": (35.0,)}),
        ("RobustScaler", {"quantile_range": (65.0, 35.0)}),
        ("RobustScaler", {"quantile_range": (-1.5, 65.0)}),
        ("Normalizer", {"norm": "l3"}),
        ("Imputer", {"strategy": "mode"}),
    ],
    ids=lambda value: value if isinstance(value, str) else str(*value.values()),
)
def test_messages_show_the_wrong_argument(lunar, name, kwargs):
    from lunarlearn.ml import preprocessing

    ((argument, value),) = kwargs.items()
    with pytest.raises(ValueError, match=argument) as info:
        getattr(preprocessing, name)(**kwargs).fit(lunar.Tensor(_X))
    for part in [value] if isinstance(value, str) else value:
        assert str(part) in str(info.value)


@pytest.mark.parametrize("device", _device_params())
def test_minmax_reciprocal_near_underflow(lunar, device):
    _use(lunar, device)
    ours, reference = _pair("MinMaxScaler")
    X = np.array([[0], [2e37], [8e37]], dtype=np.float32)
    expected = reference.fit_transform(X.astype(np.float64))
    np.testing.assert_allclose(_as_numpy(ours.fit(X).transform(X).data), expected, rtol=2e-6)


@pytest.mark.parametrize("device", _device_params(gpu="K-1001"))
def test_minmax_subnormal_reciprocal(lunar, device):
    _use(lunar, device)
    ours, reference = _pair("MinMaxScaler")
    X = np.array([[0], [2e37], [1e38]], dtype=np.float32)
    if device == "gpu":
        previous = np.array([[1, 2], [4, 6]], dtype=np.float32)
        ours.fit(previous)
        state = vars(ours).copy()
        with pytest.raises(ValueError, match="MinMaxScaler.*scale_"):
            ours.fit(X)
        assert all(getattr(ours, name) is value for name, value in state.items())
        np.testing.assert_array_equal(_as_numpy(ours.transform(previous).data), [[0, 0], [1, 1]])
    else:
        expected = reference.fit_transform(X.astype(np.float64))
        np.testing.assert_allclose(_as_numpy(ours.fit(X).transform(X).data), expected, rtol=2e-6)
