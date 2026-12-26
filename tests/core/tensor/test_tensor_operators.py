import ast
import inspect
from operator import eq, ge, gt, le, lt, ne, pow, sub, truediv

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch


@pytest.mark.parametrize("name", ["exp", "log", "sin", "cos", "sqrt", "tanh", "multiply", "abs"])
def test_complex_forward_without_grad(lunar, name):
    args = [np.array([[0.3 + 0.7j], [-0.5 - 0.2j]])]
    if name == "multiply":
        args.append(np.array([-0.4 + 0.2j, 1j]))
    actual = getattr(lunar.ops, name)(*(lunar.Tensor(a, dtype=a.dtype) for a in args))
    expected = getattr(torch, name)(*(to_torch(a) for a in args))
    assert not actual.requires_grad
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("default", ["float32", "float64"])
@pytest.mark.parametrize(
    "dtype", ["float16", "float32", "float64", "int64", "uint8", "bool", "complex64", "complex128"]
)
def test_complex_literal_dtype_matches_torch(lunar, ops_backend, dtype, default):
    # torch promotes float16 to complex32, which NumPy lacks, so its reference is float32.
    reference = "float32" if dtype == "float16" else dtype
    values = np.array([0, 1, 1]).astype(dtype)
    lunar.set_dtype(default)
    x = lunar.Tensor(ops_backend.xp.asarray(values), dtype=dtype)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(getattr(torch, default))
        ref = to_torch(values.astype(reference))
        for fn in (
            lambda v: v * 1j, lambda v: 1j * v, lambda v: v + 1j, lambda v: v / 1j,
            lambda v: (v + 2) ** 1j,
        ):
            actual, expected = fn(x), fn(ref)
            assert actual.device == ops_backend.get_device()
            assert actual.dtype == expected.numpy().dtype
            assert_close_torch(actual, expected)
    finally:
        torch.set_default_dtype(previous)


def test_complex_sequence_operand(lunar, ops_backend):
    x = lunar.Tensor([[1.0], [-3.0]], dtype="float32")
    actual = x * [1j, 2]
    assert actual.dtype == np.complex64
    assert_close_torch(actual, to_torch(x) * torch.tensor([1j, 2], dtype=torch.complex64))


@pytest.mark.parametrize("op", [2, 3, "gelu"])
def test_negative_base_with_constant_exponent(lunar, op):
    from lunarlearn.nn.activations.activations import gelu

    values = np.array([-3.0, -0.5, 0.4])
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    expected = torch.nn.functional.gelu(ref, approximate="tanh") if op == "gelu" else ref ** op
    expected.sum().backward()
    with np.errstate(invalid="raise", divide="raise"):
        actual = gelu(x) if op == "gelu" else x ** op
        actual.sum().backward()
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)


def test_broadcast_exponent_gradient(lunar):
    values = np.array([[0.5], [2.0], [3.0]])
    powers = np.array([2.0, 3.0])
    x = lunar.Tensor(values)
    exponent = lunar.Tensor(powers, requires_grad=True)
    ref = to_torch(powers, requires_grad=True)
    actual, expected = x ** exponent, to_torch(values) ** ref
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(actual, expected)
    assert_close_torch(exponent.grad, ref.grad)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize(
    "name,axis,keepdims",
    [("relu", None, False)] + [
        (name, axis, keepdims)
        for name in ("max", "min")
        for axis, keepdims in [(0, False), (-1, True), (None, False), ((0, 1), True)]
    ],
)
def test_infinite_upstream_gradient(lunar, dtype, name, axis, keepdims):
    # No ties. torch.amax/amin also multiply by a zero mask at inactive entries.
    values = np.array([[-3, 0, 2], [4, -2, 1]], dtype=dtype)
    x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    if name == "relu":
        actual, expected = lunar.ops.relu(x), torch.relu(ref)
    else:
        actual = getattr(lunar.ops, name)(x, axis=axis, keepdims=keepdims)
        if axis is None or isinstance(axis, tuple):
            expected = getattr(torch, name)(ref.flatten(), dim=0).values
            if keepdims:
                expected = expected.reshape(1, 1)
        else:
            expected = getattr(torch, name)(ref, dim=axis, keepdim=keepdims).values
    assert_close_torch(actual, expected)
    upstream = np.full(expected.shape, np.inf, dtype=dtype)
    upstream.flat[1::2] = -np.inf
    expected.backward(to_torch(upstream))
    actual.backward(upstream)
    assert x.grad.dtype == dtype
    assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["max", "min"])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("axis,keepdims", [(0, False), (-1, True), (None, False), (None, True)])
@pytest.mark.parametrize("grad", [3.0, np.inf])
def test_nan_extrema_gradient(lunar, ops_backend, name, dtype, axis, keepdims, grad):
    values = np.array([[-3, np.nan, 2], [4, -2, 1]], dtype=dtype)
    x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual = getattr(lunar.ops, name)(x, axis=axis, keepdims=keepdims)
    reduce = getattr(torch, name)
    if axis is None:
        expected = reduce(ref.flatten(), dim=0).values
        if keepdims:
            expected = expected.reshape(1, 1)
    else:
        expected = reduce(ref, dim=axis, keepdim=keepdims).values
    torch.testing.assert_close(to_torch(actual), expected, equal_nan=True, atol=0, rtol=0)
    upstream = np.full(expected.shape, grad, dtype=dtype)
    upstream.flat[1::2] *= -1
    expected.backward(to_torch(upstream))
    actual.backward(ops_backend.xp.asarray(upstream))
    assert x.grad.dtype == dtype
    assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["max", "min"])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_nan_extrema_ties(lunar, ops_backend, name, dtype):
    # torch.max/min(dim) select the first NaN. LunarLearn splits ties equally.
    values = [[np.nan, 5, np.nan], [np.nan, np.nan, np.nan]]
    x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
    actual = getattr(lunar.ops, name)(x, axis=1)
    np.testing.assert_array_equal(actual.numpy(), [np.nan, np.nan])
    actual.backward(ops_backend.xp.asarray([6, -6], dtype=dtype))
    assert x.grad.dtype == dtype
    assert_close_torch(x.grad, [[3, 0, 3], [-2, -2, -2]], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["max", "min"])
def test_nan_and_infinite_extrema(lunar, ops_backend, name):
    # Reduce the outer axes, leaving one slice with a NaN and one with tied infinities.
    values = [[[np.inf, np.nan], [np.inf, -np.inf]], [[-np.inf, 1], [np.inf, -np.inf]]]
    x = lunar.Tensor(values, dtype="float32", requires_grad=True)
    ref = to_torch(x, requires_grad=True)
    first = getattr(torch, name)(ref[:, 0, :].flatten(), dim=0).values
    second = getattr(torch, "a" + name)(ref[:, 1, :])
    expected = torch.stack([first, second])
    actual = getattr(lunar.ops, name)(x, axis=(0, 2))
    torch.testing.assert_close(to_torch(actual), expected, equal_nan=True, atol=0, rtol=0)
    expected.backward(torch.tensor([3.0, -6.0], dtype=ref.dtype))
    actual.backward(ops_backend.xp.asarray([3.0, -6.0], dtype=x.dtype))
    assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["max", "min"])
def test_finite_gradient_shared_between_tied_extrema(lunar, name):
    values = np.array([[2, 2, -1, -1], [3, 3, 3, 3]], dtype=np.float64)
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    actual = getattr(lunar.ops, name)(x, axis=1)
    expected = getattr(torch, "a" + name)(ref, dim=1)
    upstream = np.array([3.0, -2.0])
    expected.backward(to_torch(upstream))
    actual.backward(upstream)
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)


# F4.10b: exponents 2 and 3 may take a shortcut, other exponents may not.
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("form", ["literal", "scalar_tensor", "one_element"])
@pytest.mark.parametrize("exponent", [2, 3, 2.0, 3.0, 2.5])
def test_power_constant_exponent_matches_torch(lunar, ops_backend, exponent, form, dtype):
    lunar.set_dtype(dtype)
    # A real power of a negative base is complex, so 2.5 only gets bases >= 0.
    values = np.array([[-3.0, -0.4, 0.0], [0.7, 1.5, 100.0]], dtype=dtype)
    if exponent == 2.5:
        values = np.abs(values)
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    power, ref_power = exponent, exponent
    if form != "literal":
        # An exponent of shape (1, 1, 1) also adds an axis to the result.
        constant = np.full(() if form == "scalar_tensor" else (1, 1, 1), exponent, dtype=dtype)
        power, ref_power = lunar.Tensor(constant), to_torch(constant)
    actual, expected = x ** power, ref ** ref_power
    upstream = np.random.default_rng(3).standard_normal(expected.shape).astype(dtype)
    actual.backward(ops_backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))

    assert actual.grad_fn == "power"
    assert actual.shape == tuple(expected.shape)
    assert actual.dtype == x.grad.dtype == np.dtype(dtype)
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("exponent", [2, 3, 2.5])
def test_power_constant_exponent_finite_differences(lunar, exponent):
    values = np.array([[-3.0, -0.4, 0.0], [0.7, 1.5, 2.0]])
    check_grad(lambda x: x ** exponent, [values if exponent != 2.5 else np.abs(values) + 0.1])


@pytest.mark.parametrize("exponent", [2, 3, 2.5])
def test_power_tracked_scalar_exponent_matches_torch(lunar, ops_backend, exponent):
    values = np.array([[0.2, 0.7], [1.5, 3.0]])
    x, power = lunar.Tensor(values, requires_grad=True), lunar.Tensor(float(exponent), requires_grad=True)
    ref, ref_power = to_torch(values, requires_grad=True), to_torch(float(exponent), requires_grad=True)
    actual, expected = x ** power, ref ** ref_power
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref.grad)
    assert_close_torch(power.grad, ref_power.grad)


@pytest.mark.parametrize("exponent", [2, 3, 2.5])
@pytest.mark.parametrize("dtype", ["int64", "uint8"])
def test_power_integer_base_matches_torch(lunar, ops_backend, dtype, exponent):
    values = np.array([0, 1, 5, 7], dtype=dtype)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        expected = to_torch(values) ** exponent
    finally:
        torch.set_default_dtype(previous)
    actual = lunar.Tensor(values, dtype=dtype) ** exponent
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("tracked", [False, True], ids=["fixed", "tracked"])
def test_power_at_zero_matches_torch_without_warnings(lunar, tracked):
    # Exponents 0, 1 and 2 keep both derivatives finite for a zero base.
    base, powers = np.array([[0.0], [2.0]]), np.array([0.0, 1.0, 2.0])
    x = lunar.Tensor(base, requires_grad=True)
    exponent = lunar.Tensor(powers, requires_grad=tracked)
    ref, ref_exponent = to_torch(base, requires_grad=True), to_torch(powers, requires_grad=tracked)
    upstream = np.array([[1.5, -2.0, 0.5], [3.0, 1.0, -1.0]])
    (ref ** ref_exponent).backward(to_torch(upstream))
    with np.errstate(all="raise"):
        (x ** exponent).backward(upstream)
    assert_close_torch(x.grad, ref.grad)
    if tracked:
        assert_close_torch(exponent.grad, ref_exponent.grad)
    else:
        assert exponent.grad is None


def test_power_zero_exponent_stops_infinite_gradient(lunar, ops_backend):
    # x ** 0 is the constant 1, so an overflowed upstream gradient must not give inf * 0 = NaN.
    values = np.array([0.0, 2.0, -3.0])
    upstream = np.array([np.inf, -np.inf, np.inf])
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    (x ** 0).backward(ops_backend.xp.asarray(upstream))
    (ref ** 0).backward(to_torch(upstream))
    assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["tensor", "array"])
def test_slice_host_array_with_gpu_index(lunar, gpu, kind):
    values = np.arange(12, dtype=np.float64).reshape(4, 3)
    indices = np.array([3, 0, 3])
    index = gpu.asarray(indices)
    if kind == "tensor":
        index = lunar.Tensor(index, dtype=index.dtype)
    assert lunar.get_device() == "cpu"
    actual = lunar.ops.slice(values, (index, slice(1, None)))
    assert actual.device == "gpu"
    assert_close_torch(actual, to_torch(values)[to_torch(indices), 1:])


@pytest.mark.gpu
def test_slice_host_array_with_single_gpu_index(lunar, gpu):
    values = np.arange(12, dtype=np.float64).reshape(4, 3)
    actual = lunar.ops.slice(values, gpu.asarray([3, 0]))
    assert actual.device == "gpu"
    assert_close_torch(actual, values[[3, 0]])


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


# ======================================================
# Methods that delegate to ops (K-676, K-678)
# ======================================================
_X = np.random.default_rng(7).uniform(0.5, 2.0, size=(2, 3, 4))
# Every other element ties with _X, so < differs from <= and == from !=.
_Y = np.where(np.arange(24).reshape(2, 3, 4) % 2 == 0, _X, _X[::-1])
_SCALAR = np.array(1.25)
_RIGHT = np.random.default_rng(8).normal(size=(4, 2))

# The operator and its reflected form: the operation, and whether the operands are masks.
_OPERATORS = {
    "add": "add", "sub": "subtract", "mul": "multiply", "truediv": "divide", "pow": "power",
    "eq": "eq", "ne": "ne", "lt": "lt", "le": "le", "gt": "gt", "ge": "ge",
    "and": "logical_and", "or": "logical_or", "xor": "logical_xor",
}
_REFLECTED = ("add", "sub", "mul", "truediv", "pow", "and", "or", "xor")
_REDUCTION_ARGUMENTS = [
    ((), {}), ((), {"axis": 1}), ((), {"axis": (0, -1)}), ((), {"keepdims": True}),
    ((), {"axis": (0, -1), "keepdims": True}), ((1, True), {}),
]
_REDUCTIONS = {name: list(_REDUCTION_ARGUMENTS) for name in ("sum", "mean", "max", "min", "std", "var", "logsumexp")}
_REDUCTIONS["std"] += [((), {"eps": 0.5}), ((1, True, 0.5), {})]


def _method_cases():
    """List each method, its call and the same call of the function from ops."""
    masks = _X > 1.0, _X > 1.5
    for name, function in _OPERATORS.items():
        left, right = masks if "logical" in function else (_X, _Y)
        yield f"__{name}__", "tensor", left, (
            lambda ops, x, y, name=name: getattr(x, f"__{name}__")(y),
            lambda ops, x, y, function=function: getattr(ops, function)(x, y),
        ), right
        if name in _REFLECTED:
            yield f"__r{name}__", "tensor", left, (
                lambda ops, x, y, name=name: getattr(x, f"__r{name}__")(y),
                lambda ops, x, y, function=function: getattr(ops, function)(y, x),
            ), right
    yield "__matmul__", "tensor", _X, (lambda ops, x, y: x @ y, lambda ops, x, y: ops.matmul(x, y)), _RIGHT
    yield "__abs__", "default", -_X, (lambda ops, x: abs(x), lambda ops, x: ops.abs(x)), None
    yield "__neg__", "default", _X, (lambda ops, x: -x, lambda ops, x: ops.neg(x)), None
    yield "__invert__", "default", masks[0], (lambda ops, x: ~x, lambda ops, x: ops.logical_not(x)), None
    for test_id, index in (("int", 1), ("range", (slice(None), slice(1, 3))), ("list", ([0, 1, 0],))):
        yield "__getitem__", test_id, _X, (
            lambda ops, x, index=index: x[index], lambda ops, x, index=index: ops.slice(x, index),
        ), None
    for test_id, arguments in (("numbers", (4, 6)), ("tuple", ((4, 6),)), ("list", ([4, 6],)), ("minus-one", (-1,))):
        shape = (-1,) if test_id == "minus-one" else (4, 6)
        yield "reshape", test_id, _X, (
            lambda ops, x, arguments=arguments: x.reshape(*arguments),
            lambda ops, x, shape=shape: ops.reshape(x, shape),
        ), None
    # K-679: np.int64 is not an int, so the method took only the first number as the shape.
    for test_id, arguments in (
        ("numpy", (np.int64(4), np.int64(6))), ("numpy-first", (np.int64(4), 6)), ("numpy-last", (4, np.int64(6))),
        ("numpy-trailing-one", (np.int64(24), 1)), ("numpy-one-number", (np.int64(24),)),
        ("numpy-in-tuple", ((np.int64(4), 6),)),
    ):
        shape = arguments[0] if isinstance(arguments[0], tuple) else arguments
        yield "reshape", test_id, _X, (
            lambda ops, x, arguments=arguments: x.reshape(*arguments),
            lambda ops, x, shape=shape: ops.reshape(x, shape),
        ), None
    for test_id, arguments in (("no-arguments", ()), ("empty-tuple", ((),))):
        yield "reshape", f"scalar-{test_id}", _SCALAR, (
            lambda ops, x, arguments=arguments: x.reshape(*arguments), lambda ops, x: ops.reshape(x, ()),
        ), None
    for kwargs in ({}, {"start_dim": 1}, {"end_dim": 1}, {"start_dim": 1, "end_dim": 2}):
        yield "flatten", str(kwargs), _X, (
            lambda ops, x, kwargs=kwargs: x.flatten(**kwargs), lambda ops, x, kwargs=kwargs: ops.flatten(x, **kwargs),
        ), None
    yield "transpose", "default", _X, (lambda ops, x: x.transpose(), lambda ops, x: ops.transpose(x)), None
    yield "transpose", "axes", _X, (
        lambda ops, x: x.transpose(1, 2, 0), lambda ops, x: ops.transpose(x, (1, 2, 0)),
    ), None
    for test_id, arguments, axes in (
        ("tuple", ((1, 2, 0),), (1, 2, 0)), ("list", ([1, 2, 0],), (1, 2, 0)),
        ("negative", (-1, 0, 1), (-1, 0, 1)), ("negative-tuple", ((-1, 0, 1),), (-1, 0, 1)),
        ("numpy", tuple(np.array([1, 2, 0])), (1, 2, 0)), ("numpy-in-list", (list(np.array([1, 2, 0])),), (1, 2, 0)),
    ):
        yield "transpose", test_id, _X, (
            lambda ops, x, arguments=arguments: x.transpose(*arguments),
            lambda ops, x, axes=axes: ops.transpose(x, axes),
        ), None
    yield "transpose", "vector", _X[0, 0], (lambda ops, x: x.transpose(0), lambda ops, x: ops.transpose(x, (0,))), None
    for test_id, arguments in (("no-arguments", ()), ("empty-tuple", ((),)), ("empty-list", ([],))):
        yield "transpose", f"scalar-{test_id}", _SCALAR, (
            lambda ops, x, arguments=arguments: x.transpose(*arguments), lambda ops, x: ops.transpose(x, ()),
        ), None
    yield "T", "default", _X, (lambda ops, x: x.T, lambda ops, x: ops.transpose(x)), None
    yield "expand", "shape", _X, (
        lambda ops, x: x.expand((5, 2, 3, 4)), lambda ops, x: ops.expand(x, (5, 2, 3, 4)),
    ), None
    for name in ("all", "any"):
        # There is no such operation in ops. The method only converts the axes there.
        yield name, "axis", masks[0], (
            lambda ops, x, name=name: getattr(x, name)(1),
            lambda ops, x, name=name: type(x)(getattr(np, name)(masks[0], axis=1), dtype=bool),
        ), None
    for name, arguments in _REDUCTIONS.items():
        for args, kwargs in arguments:
            yield name, f"{args}-{kwargs}", _X, (
                lambda ops, x, name=name, args=args, kwargs=kwargs: getattr(x, name)(*args, **kwargs),
                lambda ops, x, name=name, args=args, kwargs=kwargs: getattr(ops, name)(x, *args, **kwargs),
            ), None


def _method_params():
    for name, test_id, left, calls, right in _method_cases():
        yield pytest.param(left, right, calls, id=f"{name}-{test_id}")


def test_every_delegating_method_is_in_the_table(lunar):
    """A method that starts to call ops must get a row in the table."""
    tree = ast.parse(inspect.getsource(lunar.Tensor))
    delegating = {
        method.name
        for method in tree.body[0].body
        if isinstance(method, ast.FunctionDef)
        and any(isinstance(node, ast.Name) and node.id == "ops" for node in ast.walk(method))
    }
    assert delegating == {name for name, *_ in _method_cases()}


@pytest.mark.parametrize(("left", "right", "calls"), list(_method_params()))
def test_method_matches_the_operation(lunar, ops_backend, left, right, calls):
    results = []
    for call in calls:
        operands = [
            lunar.Tensor(values, dtype=values.dtype, requires_grad=values.dtype.kind == "f")
            for values in (left, right) if values is not None
        ]
        out = call(lunar.ops, *operands)
        if out.requires_grad:
            upstream = np.random.default_rng(9).normal(size=out.shape)
            out.backward(ops_backend.xp.asarray(upstream))
        results.append((out, operands))
    (actual, inputs), (expected, references) = results
    assert actual.dtype == expected.dtype
    assert actual.requires_grad is expected.requires_grad
    # assert_array_equal broadcasts a scalar, so it accepts shape () in place of (1, 1, 1).
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    for x, reference in zip(inputs, references, strict=True):
        assert (x.grad is None) == (reference.grad is None)
        if reference.grad is not None:
            assert x.grad.shape == reference.grad.shape
            np.testing.assert_array_equal(
                ops_backend.to_device(x.grad, "cpu"), ops_backend.to_device(reference.grad, "cpu")
            )


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [None, 1, (0, -1)])
def test_var_method_matches_torch(lunar, ops_backend, axis, keepdims):
    x = lunar.Tensor(_X, requires_grad=True)
    ref_x = to_torch(_X, requires_grad=True)
    out = x.var(axis=axis, keepdims=keepdims)
    ref = torch.var(ref_x, dim=axis, correction=0, keepdim=keepdims)
    upstream = np.random.default_rng(9).normal(size=ref.shape)
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("name", _REDUCTIONS)
def test_reduction_method_rejects_a_bool_axis(lunar, ops_backend, name, value):
    """K-682: x.max(True) looks like keepdims=True, but the first argument is the axis."""
    with pytest.raises(TypeError, match=r"\baxis\b"):
        getattr(lunar.Tensor(_X), name)(value)


def test_var_method_has_the_arguments_of_the_operation(lunar):
    """D-143: the population variance has no epsilon, unlike the square root in std."""
    def arguments(function):
        return [(p.name, p.default) for p in inspect.signature(function).parameters.values()][1:]

    assert arguments(lunar.ops.var) == [("axis", None), ("keepdims", False)]
    assert arguments(lunar.Tensor.std) == arguments(lunar.ops.std)


# ======================================================
# Axis 0, no axes, scalars and grad modes in methods (F5.1-C)
# ======================================================
@pytest.fixture(params=[
    "cpu-grad", "cpu-no_grad",
    *(pytest.param(f"gpu-{mode}", marks=pytest.mark.gpu) for mode in ("grad", "no_grad", "autocast")),
])
def grad_mode(request, lunar, monkeypatch):
    """Select the device. Return the input dtype and a context for the forward pass."""
    from lunarlearn.amp import amp
    from lunarlearn.core.backend import backend

    device, mode = request.param.split("-")
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    if mode != "autocast":
        return "float64", backend.no_grad if mode == "no_grad" else backend.enabled_grad
    lunar.set_dtype("float32")
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_mixed_precision(True)
    # Reductions widen a half input, so a method that skips the AMP policy returns float16.
    return "float16", amp.autocast


def _assert_same_calls(lunar, grad_mode, values, calls):
    """Compare a method with its operation: shape, dtype, values and gradient."""
    from lunarlearn.core.backend import backend

    dtype, context = grad_mode
    results = []
    for call in calls:
        x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
        with context():
            out = call(x)
        if out.requires_grad:
            upstream = np.random.default_rng(9).normal(size=out.shape)
            out.backward(backend.xp.asarray(upstream, dtype=out.dtype))
        results.append((out, None if x.grad is None else backend.to_device(x.grad, "cpu")))
    (actual, grad), (expected, expected_grad) = results
    # assert_array_equal broadcasts a scalar, so it accepts shape () in place of (1, 1, 1).
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.requires_grad is expected.requires_grad
    assert actual.requires_grad is (context is not backend.no_grad)
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    assert (grad is None) == (expected_grad is None)
    if grad is not None:
        assert grad.shape == expected_grad.shape
        np.testing.assert_array_equal(grad, expected_grad)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("shape", [(), (2, 3, 4)], ids=str)
@pytest.mark.parametrize("name", _REDUCTIONS)
def test_reduction_method_passes_every_axis(lunar, grad_mode, name, shape, keepdims):
    """Axis 0 and an empty tuple are false in Python, but they do not mean None."""
    values = np.random.default_rng(7).normal(size=shape)
    method, function = getattr(lunar.Tensor, name), getattr(lunar.ops, name)
    # A scalar has no axes, but 0 and -1 select its single element.
    for axis in (None, 0, -1, ()) + (([0], np.array(0), (0, 1)) if shape else ()):
        def expected(x, axis=axis):
            return function(x, axis=axis, keepdims=keepdims)

        _assert_same_calls(lunar, grad_mode, values, (lambda x, axis=axis: method(x, axis, keepdims), expected))
        _assert_same_calls(
            lunar, grad_mode, values, (lambda x, axis=axis: method(x, keepdims=keepdims, axis=axis), expected),
        )


@pytest.mark.parametrize(("shape", "dims"), [
    ((), [(0, 0), (-1, -1), (0, -1)]),
    ((2, 3, 4), [(0, 1), (1, 2), (0, 0), (-2, -1), (0, -1)]),
], ids=["scalar", "3d"])
def test_flatten_method_takes_positional_dims(lunar, grad_mode, shape, dims):
    values = np.random.default_rng(7).normal(size=shape)
    for start, end in dims:
        _assert_same_calls(lunar, grad_mode, values, (
            lambda x, start=start, end=end: x.flatten(start, end),
            lambda x, start=start, end=end: lunar.ops.flatten(x, start_dim=start, end_dim=end),
        ))


# ======================================================
# Axes of transpose, all and any (K-680, D-144, D-146)
# ======================================================
_AXES_FORMS = {
    "numbers": lambda axes: axes, "tuple": lambda axes: (tuple(axes),), "list": lambda axes: (list(axes),),
}


@pytest.mark.parametrize("form", _AXES_FORMS)
@pytest.mark.parametrize("axes", [(1, 2, 0), (0, 2, 1), (-1, 0, 1), (2, -2, 0)], ids=str)
def test_transpose_method_matches_torch(lunar, ops_backend, axes, form):
    """D-146: x.transpose((1, 2, 0)) equals x.transpose(1, 2, 0), as with a shape in reshape."""
    x, ref_x = lunar.Tensor(_X, requires_grad=True), to_torch(_X, requires_grad=True)
    out, ref = x.transpose(*_AXES_FORMS[form](axes)), ref_x.permute(axes)
    upstream = np.random.default_rng(9).normal(size=ref.shape)
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("form", _AXES_FORMS)
@pytest.mark.parametrize("axes", [(0,), (1, 0), (0, 1, 2, 0), (0, 0, 1), (0, -3, 1), (0, 1, 3)], ids=str)
def test_transpose_method_rejects_wrong_axes(lunar, ops_backend, axes, form):
    x = lunar.Tensor(_X, requires_grad=True)
    with pytest.raises(ValueError):
        x.transpose(*_AXES_FORMS[form](axes))


@pytest.mark.parametrize("arguments", [
    ((0, 1), (2,)), ((0, 1, 2), (0, 1, 2)), ([0, 1], [2]), ((0, 1), 2), (((0, 1, 2),),),
], ids=str)
def test_transpose_method_takes_one_sequence(lunar, ops_backend, arguments):
    with pytest.raises((TypeError, ValueError)):
        lunar.Tensor(_X, requires_grad=True).transpose(*arguments)


def _axis_forms(axis):
    """Yield the axis as given and in every other type that reductions accept (D-142)."""
    from lunarlearn.core.backend import backend

    yield axis
    if axis is None:
        return
    for xp in dict.fromkeys((np, backend.xp)):
        yield xp.array(axis, dtype="int64")
    if isinstance(axis, tuple):
        yield list(axis)
        yield list(np.array(axis, dtype="int64"))
    else:
        yield np.int64(axis)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [None, 0, -1, (), (1,), (0, 2), (0, -1), (0, 1, 2)], ids=str)
@pytest.mark.parametrize("name", ["all", "any"])
def test_all_and_any_match_numpy(lunar, ops_backend, name, axis, keepdims):
    # One element decides the result of its slice, so a wrong axis changes the result.
    values = np.full((3, 2, 4), name == "all")
    values[0, 1, 2] = name == "any"
    expected = getattr(np, name)(values, axis=axis, keepdims=keepdims)
    if axis is not None and axis != (0, 1, 2):
        assert expected.any() and not expected.all()
    # Numbers count as true unless they are zero.
    for x in (lunar.Tensor(values, dtype=bool), lunar.Tensor(values * -1.5, requires_grad=True)):
        for form in _axis_forms(axis):
            for out in (getattr(x, name)(form, keepdims), getattr(x, name)(keepdims=keepdims, axis=form)):
                assert out.dtype == bool and not out.requires_grad
                assert out.device == ops_backend.get_device()
                assert out.shape == np.shape(expected)
                np.testing.assert_array_equal(out.numpy(), expected)


@pytest.mark.parametrize("name", ["all", "any"])
def test_all_and_any_of_a_scalar(lunar, ops_backend, name):
    """A scalar has no axes, but every reduction accepts 0 and -1 for its single element."""
    for value in (0.0, 2.0):
        for axis in (None, 0, -1, ()):
            out = getattr(lunar.Tensor(value), name)(axis)
            assert out.shape == () and out.item() is bool(value)


@pytest.mark.parametrize(("axis", "error"), [
    (1.5, TypeError), (0.0, TypeError), ("1", TypeError), (True, TypeError), (False, TypeError),
    ((0, 1.5), TypeError), ([True, False], TypeError), (np.array([True, False]), TypeError),
    (np.array([0.0, 1.0]), TypeError), (((0, 1),), TypeError),
    ((1, 1), ValueError), ([0, -3], ValueError), (3, ValueError), ((0, 3), ValueError), (-4, ValueError),
], ids=str)
@pytest.mark.parametrize("name", ["all", "any"])
def test_all_and_any_reject_wrong_axes(lunar, ops_backend, name, axis, error):
    x = lunar.Tensor(_X > 1, dtype=bool)
    values = [axis]
    if isinstance(axis, np.ndarray):
        values.append(ops_backend.xp.asarray(axis))
    for value in values:
        with pytest.raises(error, match=r"\baxis\b" if error is TypeError else None):
            getattr(x, name)(value)
