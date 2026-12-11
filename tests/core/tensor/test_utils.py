from itertools import product
from operator import matmul

import numpy as np
import pytest

from tests.helpers import assert_close_torch, check_grad, to_torch

_DTYPES = ("bool", "int32", "int64", "float16", "float32", "float64")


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


def test_promote_dtype_reads_tensors_and_scalar_types(lunar):
    from lunarlearn.core.tensor import promote_dtype

    half = lunar.Tensor([1.0], dtype="float16")
    double = lunar.Tensor([1.0], dtype="float64")
    assert promote_dtype(half) == "float16"
    assert promote_dtype(half, np.float32, "int64") == "float32"
    assert promote_dtype(half, np.dtype("float32"), double) == "float64"


@pytest.mark.parametrize("name", ["matmul", "dot", "solve", "concatenate"])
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


def test_integer_addition_is_exact(lunar):
    a = np.array([100001], dtype=np.int32)
    b = np.array([2], dtype=np.int32)

    actual = lunar.Tensor(a, dtype="int32") + lunar.Tensor(b, dtype="int32")
    assert actual.dtype == np.int32
    assert_close_torch(actual, to_torch(a) + to_torch(b))


@pytest.mark.parametrize(
    ("value", "dtype", "expected_dtype"),
    [
        (0.1, None, np.float64),
        ([0.1, -0.3], "float32", np.float32),
        (np.array([1, 100001]), np.dtype("int32"), np.int32),
    ],
)
def test_ensure_tensor_wraps_raw_values(lunar, value, dtype, expected_dtype):
    from lunarlearn.core.tensor.utils import ensure_tensor

    actual = ensure_tensor(value, dtype=dtype)
    expected = to_torch(np.array(value, dtype=expected_dtype))

    assert isinstance(actual, lunar.Tensor)
    assert not actual.requires_grad
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


def test_ensure_tensor_preserves_tensor_and_parameter_master_identity(lunar):
    from lunarlearn.core.tensor.utils import ensure_tensor

    x = lunar.Tensor([0.1], requires_grad=True)
    parameter = lunar.Parameter(np.array([0.3]))

    assert ensure_tensor(x, dtype="float32") is x
    assert ensure_tensor(parameter) is parameter.master


@pytest.mark.xfail(strict=True, reason="K-082")
def test_ensure_tensor_honors_int64_without_rounding_through_float64(lunar):
    from lunarlearn.core.tensor.utils import ensure_tensor

    values = np.array([2**53 + 1, -(2**53 + 3)], dtype=np.int64)
    actual = ensure_tensor(values, dtype="int64")
    expected = to_torch(values)

    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_array_equal(actual.data, expected.numpy())


@pytest.mark.parametrize("shape", [(), (2, 1), (1, 3, 1), (2, 3, 4), (0, 3)])
def test_unbroadcast_matches_adjoint_of_torch_broadcast(lunar, shape):
    from lunarlearn.core.tensor.utils import unbroadcast

    full_shape = (0, 3) if shape == (0, 3) else (2, 3, 4)
    if shape == (2, 1):
        full_shape = (3, 2, 4)
    upstream = (np.arange(np.prod(full_shape), dtype=np.float64) + 1).reshape(full_shape) / 10
    ref = to_torch(np.full(shape, 0.1), requires_grad=True)
    ref.expand(full_shape).backward(to_torch(upstream))

    actual = unbroadcast(upstream, shape)

    assert actual.shape == shape
    assert actual.dtype == ref.grad.numpy().dtype
    assert_close_torch(actual, ref.grad)


def test_debug_topo_orders_shared_dependencies_before_consumers(lunar, capsys):
    from lunarlearn.core.tensor.utils import debug_topo

    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    shared = x * x
    negative, ratio = -shared, shared / shared
    result = negative + ratio

    debug_topo(result)

    nodes = capsys.readouterr().out.splitlines()
    expected = [f"{t.grad_fn} -> {t.shape}" for t in (x, shared, negative, ratio, result)]
    assert len(nodes) == len(expected)
    assert nodes[:2] == expected[:2]
    assert set(nodes[2:4]) == set(expected[2:4])
    assert nodes[-1] == expected[-1]


@pytest.mark.xfail(strict=True, reason="K-009", raises=RecursionError)
def test_debug_topo_through_5000_operations(lunar, capsys):
    from lunarlearn.core.tensor.utils import debug_topo

    result = lunar.Tensor([0.1], requires_grad=True)
    for _ in range(5000):
        result = -result

    debug_topo(result)

    assert len(capsys.readouterr().out.splitlines()) == 5001


@pytest.mark.xfail(strict=True, reason="K-068")
def test_checkpoint_preserves_float32_output_and_gradient(lunar):
    from lunarlearn.core.tensor.utils import checkpoint

    values = np.array([0.1, -0.3], dtype=np.float32)
    x = lunar.Tensor(values, dtype=values.dtype, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual, expected = checkpoint(lambda v: v * v, x), ref * ref
    upstream = np.array([0.3, 0.7], dtype=values.dtype)

    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert x.grad.dtype == ref.grad.numpy().dtype
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.xfail(strict=True, reason="K-068")
def test_checkpoint_preserves_int32_output(lunar):
    from lunarlearn.core.tensor.utils import checkpoint

    values = np.array([1, 100001], dtype=np.int32)
    indices = lunar.Tensor(values, dtype=values.dtype)
    # A tracked input makes checkpoint run its detach path for the integer input.
    tracked = lunar.Tensor(0.1, requires_grad=True)
    actual = checkpoint(lambda idx, _: idx + idx, indices, tracked)
    expected = to_torch(values) + to_torch(values)

    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_array_equal(actual.data, expected.numpy())


def test_checkpoint_preserves_gradient_path_from_nonleaf_input(lunar):
    from lunarlearn.core.tensor.utils import checkpoint

    check_grad(
        lambda tensor: checkpoint(lambda value: value * value, tensor * 0.7),
        (np.array([0.1, -0.3]),),
    )
