from operator import eq, ge, gt, le, lt, ne, pow, sub, truediv

import numpy as np
import pytest
import torch

from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("op", [sub, truediv, pow])
def test_tensor_binary_operators(lunar, op):
    a, b = [0.1, 0.3], [0.7, 1.1]
    left = lunar.Tensor(a, requires_grad=True)
    right = lunar.Tensor(b, requires_grad=True)
    ref_left = to_torch(a, requires_grad=True)
    ref_right = to_torch(b, requires_grad=True)
    actual, expected = op(left, right), op(ref_left, ref_right)
    assert_close_torch(actual, expected)

    upstream = np.array([0.3, -0.7])
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert_close_torch(left.grad, ref_left.grad)
    assert_close_torch(right.grad, ref_right.grad)


@pytest.mark.parametrize(
    "expression",
    [lambda x: 0.7 + x, lambda x: 0.7 - x, lambda x: 0.7 * x, lambda x: 0.7 / x, lambda x: 0.7 ** x],
    ids=["radd", "rsub", "rmul", "rdiv", "rpow"],
)
def test_tensor_reflected_scalar_operators(lunar, expression):
    values = [0.1, 0.3]
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual, expected = expression(x), expression(ref)
    assert_close_torch(actual, expected)

    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize(
    "left", [np.array([0.7, 1.3]), np.float64(0.7)], ids=["ndarray", "numpy-scalar"]
)
@pytest.mark.parametrize(
    "expression",
    [
        lambda c, x: c + x,
        lambda c, x: c - x,
        lambda c, x: c * x,
        lambda c, x: c / x,
        lambda c, x: c**x,
    ],
    ids=["radd", "rsub", "rmul", "rdiv", "rpow"],
)
def test_numpy_left_operand_uses_reflected_operator(lunar, left, expression):
    # NumPy must defer to Tensor instead of applying the ufunc to each element (K-092).
    values = [0.1, 0.3]
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual, expected = expression(left, x), expression(to_torch(np.asarray(left)), ref)
    assert isinstance(actual, lunar.Tensor)
    assert_close_torch(actual, expected)

    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("op", [eq, ne, lt, le, gt, ge])
def test_comparison_returns_bool_mask_without_grad(lunar, op):
    a, b = [0.1, -0.3, 0.7], [0.1, 0.7, -0.3]
    actual = op(lunar.Tensor(a, requires_grad=True), lunar.Tensor(b, requires_grad=True))
    expected = op(to_torch(a, requires_grad=True), to_torch(b, requires_grad=True))

    assert actual.requires_grad is expected.requires_grad
    assert_close_torch(actual, expected)
    assert actual.dtype == expected.numpy().dtype


@pytest.mark.parametrize("threshold", [0.0, 1.1], ids=["mixed-mask", "empty-selection"])
def test_comparison_mask_indexes_tensor_with_backward(lunar, threshold):
    values = [0.1, -0.3, 0.7]
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual, expected = x[x > threshold], ref[ref > threshold]

    assert_close_torch(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("selected", [True, False])
def test_scalar_comparison_mask_indexes_tensor_with_backward(lunar, selected):
    x = lunar.Tensor([0.1, 0.5], requires_grad=True)
    ref = to_torch([0.1, 0.5], requires_grad=True)
    threshold = 0 if selected else 2
    actual = x[lunar.Tensor(1) > threshold]
    expected = ref[to_torch(1.0) > threshold]

    assert_close_torch(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref.grad)


def test_where_backpropagates_through_both_mask_branches(lunar):
    from lunarlearn.core.tensor.ops import where

    a, b = [0.1, -0.3, 0.7], [1.1, 0.3, -0.7]
    x, y = lunar.Tensor(a, requires_grad=True), lunar.Tensor(b, requires_grad=True)
    ref_x, ref_y = to_torch(a, requires_grad=True), to_torch(b, requires_grad=True)
    actual = where(x > 0.0, x, y)
    expected = torch.where(ref_x > 0.0, ref_x, ref_y)
    upstream = np.array([0.3, 0.7, -1.1])

    assert_close_torch(actual, expected)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(y.grad, ref_y.grad)


def test_invert_negates_bool_mask(lunar):
    values = [0.1, -0.3, 0.7]
    actual = ~(lunar.Tensor(values, requires_grad=True) > 0.0)
    expected = ~(to_torch(values, requires_grad=True) > 0.0)

    assert actual.dtype == expected.numpy().dtype
    assert actual.requires_grad is expected.requires_grad
    assert_close_torch(actual, expected)


@pytest.mark.parametrize(
    "mask_first",
    [
        pytest.param(True, id="mask-times-x"),
        pytest.param(False, id="x-times-mask"),
    ],
)
def test_mask_multiplication_preserves_float_type_and_grad(lunar, mask_first):
    values = np.array([0.1, -0.3, 0.7], dtype=np.float32)
    x = lunar.Tensor(values, dtype=values.dtype, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    mask = x > 0.0
    ref_mask = ref > 0.0
    actual = mask * x if mask_first else x * mask
    expected = ref_mask * ref if mask_first else ref * ref_mask
    upstream = np.array([0.3, 0.7, -1.1], dtype=values.dtype)

    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert x.grad.dtype == ref.grad.numpy().dtype
    assert_close_torch(x.grad, ref.grad)


def test_subtracting_mask_from_one_uses_promoted_integer_type(lunar):
    values = [0.1, -0.3, 0.7]
    actual = 1 - (lunar.Tensor(values) > 0.0)
    ref_mask = to_torch(values) > 0.0
    # PyTorch forbids direct bool subtraction. Apply its type promotion before subtracting.
    expected = 1 - ref_mask.to(torch.result_type(1, ref_mask))

    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("name", ["sum", "all", "any"])
def test_mask_reduction_matches_torch_type_and_values(lunar, name):
    values = [0.1, -0.3, 0.7]
    mask = lunar.Tensor(values, requires_grad=True) > 0.0
    ref_mask = to_torch(values, requires_grad=True) > 0.0
    actual, expected = getattr(mask, name)(), getattr(ref_mask, name)()

    assert actual.dtype == expected.numpy().dtype
    assert actual.requires_grad is expected.requires_grad
    assert_close_torch(actual, expected)


def test_binary_operator_preserves_promoted_dtype(lunar):
    integers = np.array([1, 3], dtype=np.int32)
    fractions = np.array([0.1, 0.3], dtype=np.float32)
    actual = lunar.Tensor(integers, dtype=integers.dtype) + lunar.Tensor(
        fractions, dtype=fractions.dtype
    )
    expected = to_torch(integers) + to_torch(fractions)

    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("operand", [np.float64(-1.0001), np.array([-1.0001], dtype=np.float64)])
def test_binary_operator_keeps_explicit_numpy_precision(lunar, operand):
    x = lunar.Tensor([1.0], dtype="float16")
    ref = to_torch(np.array([1.0], dtype=np.float16))
    # A typed NumPy scalar carries the same precision as a one-element array here.
    expected = ref + to_torch(np.atleast_1d(operand))
    actual = x + operand

    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize(("dtype", "scalar"), [("int8", 128), ("int8", -129), ("uint8", -1)])
def test_python_integer_uses_fixed_width_tensor_arithmetic(lunar, dtype, scalar):
    values = np.array([1, 3], dtype=dtype)
    actual = lunar.Tensor(values, dtype=dtype) + scalar
    expected = to_torch(values) + scalar

    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)
