"""Verify the reference helpers without importing LunarLearn."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.helpers import (
    assert_close_torch,
    check_grad,
    from_torch,
    numeric_grad,
    to_torch,
)


def test_numeric_grad_sums_cubes():
    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3).T
    before = x.copy()
    x.setflags(write=False)

    (grad,) = numeric_grad(lambda a: np.sum(a**3), x)

    assert grad.dtype == np.float64
    np.testing.assert_allclose(grad, 3 * before**2)
    np.testing.assert_array_equal(x, before)


def test_numeric_grad_accepts_multiple_inputs_and_scalar_views():
    x = np.array([1, 2, 4], dtype=np.int64)
    y = np.array(2.0)
    grad_x, grad_y = numeric_grad(lambda a, b: np.dot(a, a) * b, x, y)

    np.testing.assert_allclose(grad_x, 4 * x)
    np.testing.assert_allclose(grad_y, np.dot(x, x))
    assert grad_y.shape == ()

    (grad_view,) = numeric_grad(lambda a: a.view(), y)
    np.testing.assert_allclose(grad_view, 1.0)


def test_numeric_grad_rejects_vector_output():
    with pytest.raises(ValueError, match="f must return a scalar"):
        numeric_grad(lambda a: a**2, np.array([1.0]))


@pytest.mark.parametrize("eps", [0.0, -1.0, np.inf, np.nan])
def test_numeric_grad_rejects_invalid_step(eps):
    with pytest.raises(ValueError, match="eps must be positive and finite"):
        numeric_grad(np.sum, np.array([1.0]), eps=eps)


@pytest.fixture
def numpy_tensor(monkeypatch):
    """Provide the Tensor interface used by check_grad with NumPy storage."""

    class NumpyTensor:
        def __init__(self, value, dtype=np.float64, requires_grad=False):
            self.data = np.asarray(value, dtype=dtype)
            self.shape = self.data.shape
            self.requires_grad = requires_grad
            self.grad = None

        def backward(self, upstream):
            self.pullback(upstream)

    monkeypatch.setitem(
        sys.modules, "lunarlearn.core", SimpleNamespace(Tensor=NumpyTensor)
    )
    monkeypatch.setitem(
        sys.modules,
        "lunarlearn.core.backend",
        SimpleNamespace(backend=SimpleNamespace(xp=np)),
    )
    return NumpyTensor


def test_check_grad_uses_a_seeded_vector_jacobian_product(numpy_tensor):
    def fn(x, scale):
        output = numpy_tensor(scale.data * x.data**3)

        def pullback(upstream):
            np.testing.assert_array_equal(
                upstream, np.random.default_rng(42).standard_normal(2)
            )
            assert x.requires_grad and scale.requires_grad
            x.grad = upstream * 3 * scale.data * x.data**2
            scale.grad = np.sum(upstream * x.data**3)

        output.pullback = pullback
        return output

    check_grad(fn, (np.array([-2.0, 3.0]), np.array(4.0)), seed=42)


def test_check_grad_reports_bad_gradient_and_index(numpy_tensor):
    def fn(x):
        output = numpy_tensor(x.data**2)

        def pullback(upstream):
            x.grad = 2 * x.data * upstream
            x.grad[1] += 1

        output.pullback = pullback
        return output

    with pytest.raises(
        AssertionError, match=r"Input 0:.*\nMax abs err .* at \(1,\)"
    ) as exc:
        check_grad(fn, (np.array([2.0, -3.0]),))
    assert "Max rel err" in str(exc.value)


def test_check_grad_handles_scalar_output(numpy_tensor):
    def fn(x):
        output = numpy_tensor(np.sum(x.data**3))

        def pullback(upstream):
            assert upstream.shape == ()
            x.grad = upstream * 3 * x.data**2

        output.pullback = pullback
        return output

    check_grad(fn, (np.array([2.0, -3.0]),))


def test_assert_close_torch_uses_dtype_tolerances():
    expected = np.array([0.0, 1.0], dtype=np.float64)
    actual = np.array([5e-6, 1.00005], dtype=np.float32)
    assert_close_torch(actual, expected)

    with pytest.raises(AssertionError):
        assert_close_torch(actual.astype(np.float64), expected)
    with pytest.raises(AssertionError):
        assert_close_torch(actual, expected, atol=0)


def test_assert_close_torch_rejects_broadcasting_and_nan():
    with pytest.raises(AssertionError, match="Shape mismatch"):
        assert_close_torch(np.array(1.0), np.ones(2))
    with pytest.raises(AssertionError):
        assert_close_torch(np.array([np.nan]), np.array([np.nan]))


def test_to_torch_copies_numpy_weights_and_preserves_dtype():
    source = np.arange(6, dtype=np.float32).reshape(2, 3)[:, ::-1]
    tensor = to_torch(source, requires_grad=True)

    assert tensor.requires_grad
    assert tensor.device.type == "cpu"
    copied = tensor.detach().numpy()
    assert copied.dtype == source.dtype
    np.testing.assert_array_equal(copied, source)
    source[:] = -1
    np.testing.assert_array_equal(copied, [[2, 1, 0], [5, 4, 3]])


def test_from_torch_copies_noncontiguous_grad_tracking_weights():
    import torch

    source = torch.arange(6, dtype=torch.float64, requires_grad=True).reshape(2, 3).T
    copied = from_torch(source)
    expected = np.array([[0, 3], [1, 4], [2, 5]], dtype=np.float64)

    assert copied.dtype == expected.dtype
    np.testing.assert_array_equal(copied, expected)
    assert_close_torch(expected, source)
    copied[:] = -1
    np.testing.assert_array_equal(source.detach().numpy(), expected)


@pytest.mark.gpu
def test_helpers_read_cupy_weights(gpu):
    expected = np.array([[1.0, -2.0]], dtype=np.float32)
    data = gpu.asarray(expected)

    assert_close_torch(data, expected)
    assert_close_torch(SimpleNamespace(data=data), expected)
    np.testing.assert_array_equal(to_torch(data).numpy(), expected)
