"""Comparison of samples and batches with references built from NumPy arrays."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend


def known(issue):
    """Mark a case that fails because of an open problem from docs/STATUS.md."""
    return pytest.mark.xfail(strict=True, reason=issue)


def int64(values):
    return np.array(values, dtype=np.int64)


def host(value):
    """Return the values of a tensor or an array as a NumPy array."""
    value = value.data if isinstance(value, Tensor) else value
    return backend.to_device(value, "cpu")


def assert_tree(actual, expected, *, device="cpu", tensor=False, rtol=0, ordered=True):
    """
    Compare nested dicts, tuples and lists: container types, fields, dtypes, shapes, values.

    A NumPy array in `expected` stands for an array on `device`, or for a Tensor there if
    tensor=True. A NumPy scalar is accepted for a host array without axes. All other values
    must be equal and have the same type. ordered=False ignores the order of dict keys.
    """
    options = {"device": device, "tensor": tensor, "rtol": rtol, "ordered": ordered}
    if isinstance(expected, dict):
        assert type(actual) is type(expected)
        assert set(actual) == set(expected)
        if ordered:
            assert list(actual) == list(expected)
        for key, value in expected.items():
            assert_tree(actual[key], value, **options)
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_tree(a, b, **options)
    elif isinstance(expected, np.ndarray):
        if tensor:
            assert isinstance(actual, Tensor), type(actual)
            assert actual.device == device and not actual.requires_grad
            actual = actual.data
        elif device == "cpu":
            assert isinstance(actual, (np.ndarray, np.generic)), type(actual)
        assert backend.device_of(actual) == device
        actual = np.asarray(backend.to_device(actual, "cpu"))
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0)
    else:
        assert type(actual) is type(expected)
        assert actual == expected
