from operator import add, mul, neg

import numpy as np
import pytest

from tests.helpers import assert_close_torch, check_grad, to_torch


def test_tensor_set_and_dict_keys_use_identity(lunar):
    a = lunar.Tensor([2.0])
    alias = a
    b = lunar.Tensor([2.0])

    assert hash(a) == id(a)
    assert hash(b) == id(b)
    members = {a, b}
    assert len(members) == 2
    assert alias in members

    labels = {a: "first", b: "second"}
    assert len(labels) == 2
    assert labels[alias] == "first"
    assert labels[b] == "second"


def test_tensor_equality_remains_elementwise(lunar):
    a = np.array([2.0, -3.0])
    b = np.array([2.0, 4.0])

    actual = lunar.Tensor(a) == lunar.Tensor(b)
    expected = to_torch(a) == to_torch(b)

    assert isinstance(actual, lunar.Tensor)
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("op", [add, mul])
@pytest.mark.xfail(strict=True, reason="K-070", raises=AssertionError)
def test_binary_operation_builds_graph_and_backpropagates(lunar, op):
    # These values are inexact in float16, so a loss of precision is visible.
    a = np.array([0.1, -3.3])
    b = np.array([1.1, 4.3])
    upstream = np.array([0.3, -0.7])
    left = lunar.Tensor(a, requires_grad=True)
    right = lunar.Tensor(b, requires_grad=True)
    torch_left = to_torch(a, requires_grad=True)
    torch_right = to_torch(b, requires_grad=True)

    actual = op(left, right)
    expected = op(torch_left, torch_right)
    assert actual.requires_grad
    assert actual._prev == {left, right}
    assert_close_torch(actual, expected)

    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert_close_torch(left.grad, torch_left.grad)
    assert_close_torch(right.grad, torch_right.grad)


def _sum_of_squares(x):
    return (x * x).sum()


def test_sum_of_squares_matches_torch(lunar):
    values = np.array([2.0, -3.0, 0.5])
    tensor = lunar.Tensor(values, requires_grad=True)
    reference = to_torch(values, requires_grad=True)

    actual = _sum_of_squares(tensor)
    expected = _sum_of_squares(reference)
    assert_close_torch(actual, expected)

    actual.backward()
    expected.backward()
    assert_close_torch(tensor.grad, reference.grad)


@pytest.mark.xfail(strict=True, reason="K-070", raises=AssertionError)
def test_check_grad_on_sum_of_squares(lunar):
    check_grad(_sum_of_squares, (np.array([2.0, -3.0, 0.5]),))


def test_tensor_helpers_on_negation(lunar):
    values = np.array([2.0, -3.0, 0.5])

    assert_close_torch(-lunar.Tensor(values), -to_torch(values))
    check_grad(neg, (values,))
