"""Image conversion defaults for augmentation helpers."""

import numpy as np


def test_as_float_img_uses_backend_dtype_for_lists(lunar):
    from lunarlearn.core.backend import backend
    from lunarlearn.data.augmentation.utils import _as_float_img

    values = [[[0.0, 0.25], [0.5, 1.0]]]

    actual = _as_float_img(values)

    assert actual.dtype == backend.DTYPE
    np.testing.assert_array_equal(actual, values)
