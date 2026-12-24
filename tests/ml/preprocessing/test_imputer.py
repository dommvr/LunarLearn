"""Imputer against sklearn.impute.SimpleImputer."""

import numpy as np
import pytest
from sklearn.impute import SimpleImputer

from tests.helpers import _as_numpy

_NAN = np.nan
_K660 = pytest.mark.xfail(strict=True, reason="K-660")
# Columns: skewed values, no missing values, a tie of two modes, an even number of values.
_X = np.array(
    [
        [1.0, 4.0, 7.0, _NAN],
        [_NAN, -2.0, 3.0, 10.0],
        [2.0, 0.5, 3.0, -1.0],
        [2.0, 8.0, 7.0, 4.0],
        [40.0, 0.5, _NAN, 2.0],
        [_NAN, 1.0, 5.0, _NAN],
    ]
)
# New data also have a gap in the column that was complete in fit.
_NEW = np.array([[_NAN, _NAN, _NAN, _NAN], [5.0, _NAN, 1.0, 3.0]])

_STRATEGIES = [("mean", None), ("median", None), ("most_frequent", None), ("constant", -3.5), ("constant", 0)]


def _pair(strategy, fill_value):
    from lunarlearn.ml.preprocessing import Imputer

    # Imputer keeps a column without any values, which scikit-learn does only on request.
    reference = SimpleImputer(strategy=strategy, fill_value=fill_value, keep_empty_features=True)
    return Imputer(strategy, fill_value), reference


def _statistics(reference):
    # scikit-learn stores a constant in an object array.
    return reference.statistics_.astype(np.float64)


@pytest.mark.parametrize(("strategy", "fill_value"), _STRATEGIES)
def test_imputer_matches_sklearn(lunar, strategy, fill_value):
    ours, reference = _pair(strategy, fill_value)
    ours.fit(lunar.Tensor(_X))
    reference.fit(_X)

    np.testing.assert_allclose(_as_numpy(ours.statistics_), _statistics(reference), rtol=1e-12)
    assert ours.n_features_ == 4
    for values in (_X, _NEW):
        actual = ours.transform(lunar.Tensor(values)).numpy()
        np.testing.assert_allclose(actual, reference.transform(values), rtol=1e-12)
        present = ~np.isnan(values)
        np.testing.assert_array_equal(actual[present], values[present])


@pytest.mark.parametrize(("strategy", "fill_value"), _STRATEGIES)
def test_column_without_values(lunar, strategy, fill_value):
    values = _X.copy()
    values[:, 1] = _NAN
    ours, reference = _pair(strategy, fill_value)
    actual = ours.fit(lunar.Tensor(values)).transform(lunar.Tensor(values))
    np.testing.assert_allclose(actual.numpy(), reference.fit_transform(values), rtol=1e-12)
    np.testing.assert_allclose(_as_numpy(ours.statistics_), _statistics(reference), rtol=1e-12)


@pytest.mark.parametrize(
    ("strategy", "fill_value"), [pytest.param(*case, marks=_K660) for case in _STRATEGIES]
)
def test_fit_transform(lunar, strategy, fill_value):
    ours, reference = _pair(strategy, fill_value)
    actual = ours.fit_transform(lunar.Tensor(_X))
    np.testing.assert_allclose(actual.numpy(), reference.fit_transform(_X), rtol=1e-12)


def test_wrong_arguments(lunar):
    from lunarlearn.ml.preprocessing import Imputer

    with pytest.raises(ValueError, match="strategy"):
        Imputer("mode")
    with pytest.raises(ValueError, match="fill_value"):
        Imputer("constant").fit(lunar.Tensor(_X))


@pytest.mark.gpu
@pytest.mark.parametrize(("strategy", "fill_value"), _STRATEGIES)
def test_imputer_gpu(lunar, gpu, strategy, fill_value):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    values = _X.copy()
    values[:, 1] = _NAN
    ours, reference = _pair(strategy, fill_value)
    actual = ours.fit(lunar.Tensor(values)).transform(lunar.Tensor(values))
    assert actual.device == "gpu"
    assert actual.dtype == np.float32
    np.testing.assert_allclose(_as_numpy(actual), reference.fit_transform(values), rtol=1e-6)
