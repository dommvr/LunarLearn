from itertools import product
from operator import matmul

import numpy as np
import pytest

from tests.helpers import assert_close_torch, to_torch

_DTYPES = ("bool", "int32", "int64", "float16", "float32", "float64")


@pytest.mark.xfail(strict=True, reason="K-070", raises=AssertionError)
def test_promote_dtype_matches_torch(lunar):
    import torch

    from lunarlearn.core.tensor import promote_dtype

    pairs = list(product(_DTYPES, repeat=2))
    actual = {pair: promote_dtype(*pair) for pair in pairs}
    expected = {
        (a, b): str(torch.promote_types(getattr(torch, a), getattr(torch, b)))
        for a, b in pairs
    }
    assert {pair: f"torch.{dtype}" for pair, dtype in actual.items()} == expected


@pytest.mark.xfail(strict=True, reason="K-070", raises=AssertionError)
def test_promote_dtype_reads_tensors_and_scalar_types(lunar):
    from lunarlearn.core.tensor import promote_dtype

    half = lunar.Tensor([1.0], dtype="float16")
    double = lunar.Tensor([1.0], dtype="float64")
    assert promote_dtype(half) == "float16"
    assert promote_dtype(half, np.float32, "int64") == "float32"
    assert promote_dtype(half, np.dtype("float32"), double) == "float64"


# Concatenation fails on its dtype, and solve rejects float16 with a TypeError.
@pytest.mark.parametrize("name", ["matmul", "dot", "solve", "concatenate"])
@pytest.mark.xfail(strict=True, reason="K-070", raises=(AssertionError, TypeError))
def test_operation_preserves_float64_precision(lunar, name):
    import torch

    from lunarlearn.core.tensor import ops

    our_op, torch_op = {
        "matmul": (matmul, torch.matmul),
        "dot": (ops.dot, torch.dot),
        "solve": (ops.solve, torch.linalg.solve),
        "concatenate": (
            lambda x, y: ops.concatenate([x, y]),
            lambda x, y: torch.cat([x, y]),
        ),
    }[name]
    # These values are inexact in float16, so a loss of precision is visible.
    a = np.array([[2.1, 0.3], [-0.7, 1.9]])
    b = np.array([[0.1, -3.3], [1.1, 4.3]])
    if name == "dot":
        a, b = a[0], b[0]
    left = lunar.Tensor(a, requires_grad=True)
    right = lunar.Tensor(b, requires_grad=True)
    torch_left = to_torch(a, requires_grad=True)
    torch_right = to_torch(b, requires_grad=True)

    actual = our_op(left, right)
    expected = torch_op(torch_left, torch_right)
    assert actual.dtype == np.float64
    assert_close_torch(actual, expected)

    upstream = np.random.standard_normal(actual.shape)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    for tensor, reference in ((left, torch_left), (right, torch_right)):
        assert tensor.grad.dtype == np.float64
        assert_close_torch(tensor.grad, reference.grad)


@pytest.mark.xfail(strict=True, reason="K-070", raises=AssertionError)
def test_integer_addition_is_exact(lunar):
    a = np.array([100001], dtype=np.int32)
    b = np.array([2], dtype=np.int32)

    actual = lunar.Tensor(a, dtype="int32") + lunar.Tensor(b, dtype="int32")
    assert actual.dtype == np.int32
    assert_close_torch(actual, to_torch(a) + to_torch(b))
