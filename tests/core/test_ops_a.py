"""Elementwise arithmetic, comparisons, and logical masks."""

import numpy as np
import pytest
import torch

from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, check_grad, to_torch

pytest_plugins = ("tests.core.ops_checks",)

_SPECS = {spec.name: spec for spec in OPS if spec.group == "A"}
_CASES = [(spec, case) for spec in _SPECS.values() for case in spec.inputs()]
_TRANSCENDENTALS = ("exp", "log", "sqrt", "tanh", "erf", "erfc")


def _param(spec, case):
    return pytest.param(spec, case, id=f"{spec.name}-{case.name}")


def _typed_args(case, dtype, promoted_operand=None):
    return tuple(
        arg.astype(np.float64 if i == promoted_operand else dtype)
        if isinstance(arg, np.ndarray) and arg.dtype.kind == "f"
        else arg
        for i, arg in enumerate(case.args)
    )


def _tensor_args(args, convert, grad_args=()):
    return tuple(
        convert(arg, requires_grad=i in grad_args)
        if isinstance(arg, np.ndarray)
        else arg
        for i, arg in enumerate(args)
    )


def _lunar_tensor(backend, arg, *, requires_grad=False):
    from lunarlearn.core.tensor.tensor import Tensor

    return Tensor(backend.xp.asarray(arg), dtype=arg.dtype, requires_grad=requires_grad)


def _lunar_call(backend, spec, case, args, grad_args=()):
    from lunarlearn.core.tensor import ops

    def convert(arg, *, requires_grad):
        return _lunar_tensor(backend, arg, requires_grad=requires_grad)

    tensors = _tensor_args(args, convert, grad_args)
    result = getattr(ops, spec.name)(*tensors, **case.kwargs)
    assert isinstance(result.data, backend.xp.ndarray)
    return result, tensors


def _reference(spec, case, args):
    if spec.name == "unary_op":
        return args[0] ** 2
    if spec.name == "elementwise_op":
        return args[0] + 2 * args[1]
    return spec.torch_op(*args, **case.kwargs)


def _assert_forward(backend, spec, case, args):
    # A comparison or logical op must detach even when the float inputs track gradients.
    grad_args = (
        ()
        if spec.differentiable
        else tuple(
            i
            for i, arg in enumerate(args)
            if isinstance(arg, np.ndarray) and arg.dtype.kind == "f"
        )
    )
    actual, _ = _lunar_call(backend, spec, case, args, grad_args)
    expected = _reference(spec, case, _tensor_args(args, to_torch, grad_args))
    assert actual.requires_grad == expected.requires_grad
    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize(
    ("spec", "case"),
    [_param(spec, case) for spec, case in _CASES],
)
def test_forward(ops_backend, spec, case, dtype):
    _assert_forward(ops_backend, spec, case, _typed_args(case, dtype))


@pytest.mark.parametrize("operand", [0, 1], ids=["left-float64", "right-float64"])
@pytest.mark.parametrize(
    ("spec", "case"),
    [
        _param(spec, case)
        for spec, case in _CASES
        if len(spec.grad_args) == 2 and case.name == "broadcast"
    ],
)
def test_mixed_float_dtype(ops_backend, spec, case, operand):
    _assert_forward(
        ops_backend, spec, case, _typed_args(case, np.float32, spec.grad_args[operand])
    )


@pytest.mark.parametrize(
    "values",
    [np.array([1, 2, 3], dtype=np.int64), np.array([True, False])],
    ids=["int64", "bool"],
)
@pytest.mark.parametrize(
    "spec", [_SPECS[name] for name in _TRANSCENDENTALS], ids=lambda spec: spec.name
)
def test_transcendental_integer_input(ops_backend, spec, values):
    case = spec.inputs()[0]
    actual, _ = _lunar_call(ops_backend, spec, case, (values,))
    # The test config's default floating dtype is float64.
    expected = spec.torch_op(to_torch(values, dtype=torch.float64))
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("bound_type", [float, np.float32, np.float64])
def test_clip_scalar_bounds_keep_float_dtype(ops_backend, bound_type):
    from lunarlearn.core.tensor import ops

    values = np.array([-0.9, 0.1, 0.8], dtype=np.float32)
    actual = ops.clip(_lunar_tensor(ops_backend, values), bound_type(-0.5), bound_type(0.5))
    # A PyTorch scalar bound does not change the input dtype.
    expected = torch.clamp(to_torch(values), -0.5, 0.5)
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize(
    ("bounds", "dtype"),
    [
        ((0.5, 1.5), torch.float64),
        ((np.float32(0.5), np.float32(1.5)), torch.float64),
        ((0.5, None), torch.float64),
        ((0, 1), torch.int64),
    ],
    ids=["float", "numpy-float32", "lower-only", "int"],
)
def test_clip_integer_input(ops_backend, bounds, dtype):
    from lunarlearn.core.tensor import ops

    values = np.array([0, 1, 2], dtype=np.int64)
    actual = ops.clip(_lunar_tensor(ops_backend, values), *bounds)
    # A fractional bound gives the default floating dtype, float64 in the test config.
    reference_bounds = [b if b is None or type(b) is int else float(b) for b in bounds]
    expected = torch.clamp(to_torch(values, dtype=dtype), *reference_bounds)
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_clip_array_bounds(ops_backend, dtype):
    from lunarlearn.core.tensor import ops

    values = np.array([[-0.9, 0.1, 0.8], [0.3, -0.2, 0.5]], dtype=dtype)
    lower = np.array([-0.5, 0.2, 0.0])
    upper = np.array([0.6, 0.6, 0.4])
    x = _lunar_tensor(ops_backend, values, requires_grad=True)
    actual = ops.clip(x, ops_backend.xp.asarray(lower), ops_backend.xp.asarray(upper))
    ref = to_torch(values, requires_grad=True)
    # float64 bound arrays do not promote the float32 input.
    expected = torch.clamp(ref, to_torch(lower.astype(dtype)), to_torch(upper.astype(dtype)))
    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)

    upstream = np.random.default_rng(0).standard_normal(values.shape).astype(dtype)
    actual.backward(ops_backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize(
    ("lower", "upper", "values"),
    [
        pytest.param(-1.0, 1.0, [-2, -1, -0.5, 0.5, 1, 2], id="scalar"),
        pytest.param(
            [-1, -2, -3, -4, -5, -6],
            [6, 5, 4, 3, 2, 1],
            [-2, -2, -1, 1, 2, 2],
            id="array",
        ),
    ],
)
def test_clip_gradient_at_bounds(ops_backend, dtype, lower, upper, values):
    from lunarlearn.core.tensor import ops

    x = _lunar_tensor(ops_backend, np.array(values, dtype=dtype), requires_grad=True)
    if isinstance(lower, list):
        lower = ops_backend.xp.asarray(lower, dtype=dtype)
        upper = ops_backend.xp.asarray(upper, dtype=dtype)
    output = ops.clip(x, lower, upper)
    upstream = np.array([3, -2, 5, -7, 11, -13], dtype=dtype)
    output.backward(ops_backend.xp.asarray(upstream))

    # Below, lower bound, inside, inside, upper bound, above (D-034).
    derivative = np.array([0, 0, 1, 1, 0, 0], dtype=dtype)
    assert x.grad.dtype == upstream.dtype
    assert_close_torch(x.grad, derivative * upstream, rtol=0, atol=0)


def test_abs_complex_returns_real_modulus(ops_backend):
    from lunarlearn.core.tensor import ops

    values = np.array([3 + 4j, -1j, 0j])
    actual = ops.abs(_lunar_tensor(ops_backend, values))
    expected = torch.abs(to_torch(values))
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


def _assert_backward(backend, spec, case, args):
    actual, lunar_args = _lunar_call(backend, spec, case, args, spec.grad_args)
    torch_args = _tensor_args(args, to_torch, spec.grad_args)
    expected = _reference(spec, case, torch_args)
    upstream = (
        np.random.default_rng(0)
        .standard_normal(expected.shape)
        .astype(expected.detach().numpy().dtype)
    )
    actual.backward(backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    for i in spec.grad_args:
        actual_grad = lunar_args[i].grad
        expected_grad = torch_args[i].grad
        assert actual_grad is not None, f"Missing gradient for argument {i}"
        assert actual_grad.dtype == expected_grad.numpy().dtype
        assert_close_torch(actual_grad, expected_grad)
    for i, arg in enumerate(lunar_args):
        if isinstance(args[i], np.ndarray) and i not in spec.grad_args:
            assert arg.grad is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize(
    ("spec", "case"),
    [_param(spec, case) for spec, case in _CASES if spec.differentiable],
)
def test_backward(ops_backend, spec, case, dtype):
    _assert_backward(ops_backend, spec, case, _typed_args(case, dtype))


@pytest.mark.parametrize("operand", [0, 1], ids=["left-float64", "right-float64"])
@pytest.mark.parametrize(
    ("spec", "case"),
    [
        _param(spec, case)
        for spec, case in _CASES
        if len(spec.grad_args) == 2 and case.name == "broadcast"
    ],
)
def test_mixed_float_dtype_backward(ops_backend, spec, case, operand):
    # Each operand receives its gradient in its own dtype.
    _assert_backward(
        ops_backend, spec, case, _typed_args(case, np.float32, spec.grad_args[operand])
    )


@pytest.mark.parametrize(
    ("spec", "case"),
    [
        _param(spec, case)
        for spec, case in _CASES
        if spec.differentiable and case.smooth
    ],
)
def test_backward_finite_differences(ops_backend, spec, case):
    from lunarlearn.core.tensor import ops

    args = list(
        _tensor_args(case.args, lambda arg, **kw: _lunar_tensor(ops_backend, arg, **kw))
    )
    op = getattr(ops, spec.name)

    def fn(*variables):
        for i, variable in zip(spec.grad_args, variables, strict=True):
            args[i] = variable
        return op(*args, **case.kwargs)

    check_grad(fn, [case.args[i] for i in spec.grad_args])


@pytest.mark.gpu
def test_group_a_gpu(tmp_path):
    from tests.core.ops_checks import run_gpu_suite

    run_gpu_suite(__file__, tmp_path)
