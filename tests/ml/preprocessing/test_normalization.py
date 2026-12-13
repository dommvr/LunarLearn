"""Compare sample normalization against scikit-learn."""

import numpy as np
import pytest
from sklearn.preprocessing import Normalizer as SklearnNormalizer


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer_matches_sklearn(lunar, norm):
    from lunarlearn.ml.preprocessing.normalization import Normalizer

    values = np.array([[3.0, -4.0, 0.0], [-1.0, 2.0, -2.0], [0.0, 0.0, 0.0]])
    expected = SklearnNormalizer(norm=norm).fit_transform(values)

    actual = Normalizer(norm=norm).fit_transform(lunar.Tensor(values))

    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=0)
