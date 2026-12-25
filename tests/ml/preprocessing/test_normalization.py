"""Compare sample normalization against scikit-learn."""

import numpy as np
import pytest
from sklearn.preprocessing import Binarizer as SklearnBinarizer
from sklearn.preprocessing import Normalizer as SklearnNormalizer


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer_matches_sklearn(lunar, norm):
    from lunarlearn.ml.preprocessing.normalization import Normalizer

    values = np.array([[3.0, -4.0, 0.0], [-1.0, 2.0, -2.0], [0.0, 0.0, 0.0]])
    expected = SklearnNormalizer(norm=norm).fit_transform(values)

    actual = Normalizer(norm=norm).fit_transform(lunar.Tensor(values))

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer_small_rows(lunar, norm):
    # The norm of a row in small units is not zero, so the row still gets unit norm.
    from lunarlearn.ml.preprocessing.normalization import Normalizer

    values = np.array([[3.0, -4.0, 1.0], [1.0, 1.0, -2.0]]) * [[1e-8], [1e-13]]
    expected = SklearnNormalizer(norm=norm).fit_transform(values)
    actual = Normalizer(norm=norm).fit_transform(lunar.Tensor(values))
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
@pytest.mark.parametrize("scale", [1e-30, 1e-10, 1e10, 1e30])
def test_normalizer_float32_range(lunar, norm, scale):
    # Squares of these values underflow to 0 or overflow to infinity in float32.
    from lunarlearn.ml.preprocessing import Normalizer

    lunar.set_dtype("float32")
    values = (np.array([[3.0, -4.0, 1.0], [1.0, 1.0, -2.0]]) * scale).astype(np.float32)
    # scikit-learn leaves float64 rows with a norm below 2e-15 unchanged, so scale the oracle back.
    expected = SklearnNormalizer(norm=norm).fit_transform(values.astype(np.float64) / scale)
    actual = Normalizer(norm=norm).fit_transform(lunar.Tensor(values))
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)


def test_normalizer_wrong_norm():
    from lunarlearn.ml.preprocessing import Normalizer

    with pytest.raises(ValueError, match="norm"):
        Normalizer(norm="l3")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("threshold", [None, 0.0, 0.1, -1.0])
def test_binarizer_matches_sklearn(lunar, threshold, dtype):
    # A value equal to the threshold gives 0. In float32, 0.1 must compare equal to 0.1.
    from lunarlearn.ml.preprocessing import Binarizer

    lunar.set_dtype(dtype)
    options = {} if threshold is None else {"threshold": threshold}
    limit = np.asarray(threshold or 0.0, dtype=dtype)
    above, below = np.nextafter(limit, limit + 1), np.nextafter(limit, limit - 1)
    values = np.array([[limit, above], [below, 3.0], [-2.0, 0.0]], dtype=dtype)
    expected = SklearnBinarizer(**options).fit_transform(values)
    actual = Binarizer(**options).fit_transform(lunar.Tensor(values))
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual.numpy(), expected)
    assert actual.numpy()[0].tolist() == [0.0, 1.0]
