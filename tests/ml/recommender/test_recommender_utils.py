"""Repeated row accumulation on CPU and GPU."""

import numpy as np
import pytest


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("shape", [(3,), (3, 2)])
def test_row_scatter_add_accumulates_repeated_indices(lunar, device, shape):
    from lunarlearn.core.backend import backend
    from lunarlearn.ml.recommender.utils import row_scatter_add

    indices = np.array([2, 0, 2, 2])
    initial = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    updates = np.arange(1, 1 + indices.size * np.prod(shape[1:], dtype=int), dtype=np.float32)
    updates = updates.reshape(indices.size, *shape[1:])
    expected = initial.copy()
    for row, update in zip(indices, updates, strict=True):
        expected[row] += update

    actual = backend.to_device(initial.copy(), device)
    row_scatter_add(actual, backend.to_device(indices, device), backend.to_device(updates, device))

    np.testing.assert_array_equal(backend.to_device(actual, "cpu"), expected)
