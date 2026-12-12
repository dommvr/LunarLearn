"""Reductions, shape changes, and indexing on CPU and GPU."""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import run_gpu_suite
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, check_grad, to_torch

_SPECS = {spec.name: spec for spec in OPS if spec.group == "B"}
_CASES = [(spec, case) for spec in _SPECS.values() for case in spec.inputs()]
_FLOAT_DTYPES = pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64],
    ids=["float32", "float64"],
)

# These operations run the hooks before connecting the output to the graph (K-084).
# Composite operations also run them on intermediate results (K-141).
_HOOK_XFAIL = {
    **dict.fromkeys(("flip", "reshape", "stack", "tril", "expand"), "K-084"),
    **dict.fromkeys(("var", "std", "logsumexp", "normalize_absmax"), "K-141"),
}


def _param(spec, case, *, dtype=None):
    args = (spec, case)
    test_id = f"{spec.name}-{case.name}"
    if dtype is not None:
        args += (dtype,)
        test_id += f"-{dtype.__name__}"
    return pytest.param(*args, id=test_id)


def _map_arrays(arg, convert):
    if isinstance(arg, np.ndarray):
        return convert(arg)
    if isinstance(arg, (tuple, list)):
        return type(arg)(_map_arrays(value, convert) for value in arg)
    return arg


def _typed_args(case, dtype):
    return tuple(
        _map_arrays(
            arg, lambda array: array.astype(dtype) if array.dtype.kind == "f" else array
        )
        for arg in case.args
    )


def _lunar_tensor(backend, arg, *, requires_grad=False):
    from lunarlearn.core.tensor.tensor import Tensor

    return Tensor(backend.xp.array(arg), dtype=arg.dtype, requires_grad=requires_grad)


def _lunar_args(backend, args, grad_args=()):
    return tuple(
        _map_arrays(
            arg, lambda a, i=i: _lunar_tensor(backend, a, requires_grad=i in grad_args)
        )
        for i, arg in enumerate(args)
    )


def _torch_args(args, grad_args=()):
    return tuple(
        _map_arrays(arg, lambda a, i=i: to_torch(a, requires_grad=i in grad_args))
        for i, arg in enumerate(args)
    )


def _lunar_call(spec, case, args):
    from lunarlearn.core.tensor import ops

    return getattr(ops, spec.name)(*args, **case.kwargs)


def _reference(spec, case, args):
    name = spec.name
    op = spec.torch_op
    a = args[0]
    kwargs = case.kwargs
    axis = kwargs.get("axis")
    keepdims = kwargs.get("keepdims", False)
    if name in {"sum", "mean", "max", "min"}:
        return op(a, dim=axis, keepdim=keepdims)
    if name in {"argmax", "argmin"}:
        # PyTorch does not reduce bool directly. Casting preserves the ordering.
        return op(a.to(torch.int64) if a.dtype == torch.bool else a, dim=axis)
    if name == "var":
        return op(a, dim=axis, correction=0, keepdim=keepdims)
    if name == "std":
        variance = torch.var(a, dim=axis, correction=0, keepdim=keepdims)
        return (variance + kwargs.get("eps", 1e-8)).sqrt()
    if name == "logsumexp":
        return op(
            a, dim=tuple(range(a.ndim)) if axis is None else axis, keepdim=keepdims
        )
    if name == "norm":
        order = kwargs.get("ord", 2)
        norm = op(a, ord=order, dim=axis, keepdim=keepdims)
        return (norm.square() + kwargs.get("eps", 1e-8)).sqrt() if order == 2 else norm
    if name in {"normalize", "l2_normalize"}:
        if name == "l2_normalize":
            axis = kwargs.get("axis", -1)
        epsilon = kwargs.get("epsilon", kwargs.get("eps", 1e-8))
        # The documented divisor is the L2 norm plus epsilon.
        return a / (torch.linalg.vector_norm(a, dim=axis, keepdim=True) + epsilon)
    if name == "normalize_absmax":
        scale = a.abs().amax()
        return a / torch.where(scale == 0, torch.ones_like(scale), scale)
    if name == "renorm":
        # LunarLearn's dim is the reduction axis. Treat all other coordinates
        # as the row index so torch.renorm computes one norm per row.
        rows = a.movedim(kwargs.get("dim", 0), -1)
        result = op(
            rows.reshape(-1, rows.shape[-1]),
            kwargs.get("p", 2.0),
            0,
            kwargs.get("maxnorm", 1.0),
        )
        return result.reshape(rows.shape).movedim(-1, kwargs.get("dim", 0))
    if name == "cumsum":
        axis = kwargs.get("axis", -1)
        return op(a.flatten(), dim=0) if axis is None else op(a, dim=axis)
    if name == "transpose":
        return op(a, kwargs.get("axes", tuple(reversed(range(a.ndim)))))
    if name == "pad":
        mode = kwargs.get("mode", "constant")
        if mode == "symmetric":
            # F.pad lacks this mode. Select each axis's mirrored source positions,
            # e.g. [1, 0 | 0, 1, 2 | 2, 1].
            for dim, (before, after) in enumerate(args[1]):
                size = a.shape[dim]
                positions = (
                    *reversed(range(before)),
                    *range(size),
                    *reversed(range(size - after, size)),
                )
                a = a.index_select(dim, torch.tensor(positions))
            return a
        widths = args[1] if mode == "constant" else args[1][1:]
        padding = tuple(width for pair in reversed(widths) for width in pair)
        if mode == "constant":
            return op(a, padding, mode, kwargs.get("constant_values", 0))
        torch_mode = {"edge": "replicate", "wrap": "circular"}.get(mode, mode)
        return op(a, padding, torch_mode)
    if name in {"concatenate", "stack", "split"}:
        return op(*args, dim=kwargs.get("axis", 0))
    if name == "squeeze":
        return op(a) if axis is None else op(a, dim=axis)
    if name in {"unsqueeze", "expand_dims"}:
        axes = args[1] if len(args) == 2 else axis
        if isinstance(axes, int):
            return op(a, axes)
        # NumPy interprets each axis relative to the final rank.
        rank = a.ndim + len(axes)
        for dim in sorted(i % rank for i in axes):
            a = op(a, dim)
        return a
    if name == "slice":
        if case.name == "reverse":
            # PyTorch slicing does not support a negative step.
            return torch.flip(a, dims=(-1,))
        return a[args[1]]
    if name == "flip":
        dims = tuple(range(a.ndim)) if axis is None else axis
        return op(a, (dims,) if isinstance(dims, int) else dims)
    if name == "roll":
        return op(*args, dims=axis)
    if name == "repeat":
        counts = args[1]
        if isinstance(counts, list):
            counts = torch.tensor(counts)
        return op(a, counts, dim=axis)
    if name == "tril":
        return op(a, diagonal=kwargs.get("k", 0))
    if name == "searchsorted":
        return op(a.flatten(), args[1], side=kwargs.get("side", "left"))
    if name == "gather":
        dim, index = args[1:]
        if dim is None:
            return a.flatten()[index]
        if case.name == "broadcast":
            a = a.expand(index.shape[0], a.shape[-1])
        return op(a, dim, index)
    if name == "scatter":
        dim, index, src = args[1:]
        return op(a, dim, index, src.expand_as(index))
    return op(*args, **kwargs)


def _outputs(result):
    return tuple(result) if isinstance(result, (tuple, list)) else (result,)


def _tensor_operands(args):
    for arg in args:
        for value in _outputs(arg):
            if hasattr(value, "requires_grad"):
                yield value


def _assert_forward(backend, spec, case, args):
    expected = _outputs(_reference(spec, case, _torch_args(args)))
    actual = _outputs(_lunar_call(spec, case, _lunar_args(backend, args)))
    assert len(actual) == len(expected)
    for out, ref in zip(actual, expected, strict=True):
        assert isinstance(out.data, backend.xp.ndarray)
        assert out.dtype == ref.numpy().dtype
        assert_close_torch(out, ref)


@pytest.mark.parametrize(
    ("spec", "case", "dtype"),
    [
        _param(spec, case, dtype=dtype)
        for spec, case in _CASES
        for dtype in (np.float32, np.float64)
    ],
)
def test_forward(ops_backend, spec, case, dtype):
    _assert_forward(ops_backend, spec, case, _typed_args(case, dtype))


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(_SPECS[name], id=name)
        for name in ("sum", "mean", "cumsum", "argmax", "argmin")
    ],
)
@pytest.mark.parametrize("dtype", [np.bool_, np.int8], ids=["bool", "int8"])
def test_integral_reductions(ops_backend, spec, dtype):
    case = spec.inputs()[0]
    values = np.array([[1, 0, 1], [1, 1, 1]], dtype=dtype)
    if spec.name == "mean":
        actual = _lunar_call(spec, case, _lunar_args(ops_backend, (values,)))
        # A mask's mean is the fraction of true entries in the default float dtype.
        expected = torch.mean(to_torch(values, dtype=torch.float64))
        assert actual.dtype == expected.numpy().dtype
        assert_close_torch(actual, expected)
    else:
        _assert_forward(ops_backend, spec, case, (values,))


@pytest.mark.parametrize(
    ("spec", "case"),
    [
        pytest.param(spec, case, id=f"{spec.name}-{case.name}")
        for spec, case in _CASES
        if not spec.differentiable
    ],
)
def test_index_results_do_not_track_gradients(ops_backend, spec, case):
    args = _lunar_args(ops_backend, case.args, range(len(case.args)))
    actual = _lunar_call(spec, case, args)
    assert not actual.requires_grad
    assert actual.grad is None


def _upstreams(outputs, dtype):
    rng = np.random.default_rng(0)
    return tuple(rng.standard_normal(out.shape).astype(dtype) for out in outputs)


def _project(backend, outputs, upstreams):
    # Combine the split outputs into one loss so all siblings contribute in one pass.
    return sum(
        (out * _lunar_tensor(backend, grad)).sum()
        for out, grad in zip(outputs, upstreams, strict=True)
    )


def _assert_backward(ops_backend, spec, case, dtype, grad_args, *, order="C"):
    args = tuple(
        _map_arrays(arg, lambda array: np.array(array, order=order))
        for arg in _typed_args(case, dtype)
    )
    lunar_args = _lunar_args(ops_backend, args, grad_args)
    torch_args = _torch_args(args, grad_args)
    expected = _outputs(_reference(spec, case, torch_args))
    actual = _outputs(_lunar_call(spec, case, lunar_args))
    assert len(actual) == len(expected)
    pairs = []
    for out, ref in zip(actual, expected, strict=True):
        assert out.requires_grad == ref.requires_grad
        if ref.requires_grad:
            pairs.append((out, ref))
    lunar_outputs, torch_outputs = zip(*pairs, strict=True)
    upstreams = _upstreams(torch_outputs, dtype)
    torch.autograd.backward(torch_outputs, tuple(to_torch(grad) for grad in upstreams))
    if len(lunar_outputs) == 1:
        lunar_outputs[0].backward(ops_backend.xp.asarray(upstreams[0]))
    else:
        _project(ops_backend, lunar_outputs, upstreams).backward()
    for out, ref in zip(
        _tensor_operands(lunar_args), _tensor_operands(torch_args), strict=True
    ):
        if ref.grad is None:
            assert out.grad is None
        else:
            assert out.grad is not None
            assert out.grad.dtype == ref.grad.numpy().dtype
            assert_close_torch(out.grad, ref.grad)


@_FLOAT_DTYPES
@pytest.mark.parametrize(
    ("spec", "case"),
    [_param(spec, case) for spec, case in _CASES if spec.differentiable],
)
def test_backward(ops_backend, spec, case, dtype):
    _assert_backward(ops_backend, spec, case, dtype, spec.grad_args)


@pytest.mark.parametrize(
    ("spec", "case"),
    [_param(spec, case) for spec, case in _CASES if spec.differentiable],
)
def test_backward_fortran_layout(ops_backend, spec, case):
    # Transposed inputs are stored in this order. Reshaping such an array may copy it,
    # so a gradient written through the reshaped array would be lost.
    _assert_backward(ops_backend, spec, case, np.float64, spec.grad_args, order="F")


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            spec,
            id=name,
            marks=pytest.mark.xfail(strict=True, reason=_HOOK_XFAIL[name])
            if name in _HOOK_XFAIL
            else (),
        )
        for name, spec in _SPECS.items()
        if spec.differentiable
    ],
)
def test_activation_hook_replaces_output(ops_backend, spec):
    case = spec.inputs()[0]
    args = _lunar_args(ops_backend, case.args, spec.grad_args)
    refs = _torch_args(case.args, spec.grad_args)
    # A hook on one operand must see the final output and stay in the graph.
    hooked = next(_tensor_operands(args))
    hooked.register_activation_hook(lambda out: out * 0.7)
    actual = _outputs(_lunar_call(spec, case, args))
    expected = _outputs(_reference(spec, case, refs))
    if spec.name == "sort":
        actual, expected = actual[:1], expected[:1]
    expected = tuple(ref * 0.7 for ref in expected)
    for out, ref in zip(actual, expected, strict=True):
        assert_close_torch(out, ref)
    upstreams = _upstreams(expected, np.float64)
    _project(ops_backend, actual, upstreams).backward()
    torch.autograd.backward(expected, tuple(to_torch(grad) for grad in upstreams))
    for out, ref in zip(_tensor_operands(args), _tensor_operands(refs), strict=True):
        if ref.grad is not None:
            assert_close_torch(out.grad, ref.grad)


@_FLOAT_DTYPES
@pytest.mark.parametrize(
    ("spec", "case"),
    [
        pytest.param(spec, case, id=f"{spec.name}-{case.name}")
        for spec, case in _CASES
        if spec.name == "scatter" and case.name == "broadcast"
    ],
)
def test_scatter_broadcast_source_backward(ops_backend, spec, case, dtype):
    # Freeze the base to isolate the source gradient's reduction to its input shape.
    _assert_backward(ops_backend, spec, case, dtype, grad_args=(3,))


@pytest.mark.parametrize(
    ("spec", "case"),
    [
        _param(spec, case)
        for spec, case in _CASES
        if spec.differentiable and case.smooth
    ],
)
def test_backward_finite_differences(ops_backend, spec, case):
    args = list(_lunar_args(ops_backend, case.args))
    inputs = []
    for i in spec.grad_args:
        inputs.extend(_outputs(case.args[i]))

    def fn(*variables):
        values = iter(variables)
        for i in spec.grad_args:
            args[i] = _map_arrays(case.args[i], lambda _: next(values))
        result = _lunar_call(spec, case, args)
        if spec.name == "sort":
            return result[0]
        if spec.name == "split":
            return _project(ops_backend, result, _upstreams(result, np.float64))
        return result

    check_grad(fn, inputs)


def test_split_retained_outputs(ops_backend):
    spec = _SPECS["split"]
    case = spec.inputs()[1]
    args = _lunar_args(ops_backend, case.args, spec.grad_args)
    refs = _torch_args(case.args, spec.grad_args)
    actual = _lunar_call(spec, case, args)
    expected = _reference(spec, case, refs)
    upstreams = _upstreams(expected, np.float64)
    for out in actual:
        out.retain_grad()
    _project(ops_backend, actual, upstreams).backward()
    torch.autograd.backward(expected, tuple(to_torch(grad) for grad in upstreams))
    assert_close_torch(args[0].grad, refs[0].grad)


@pytest.mark.gpu
def test_group_b_gpu(tmp_path):
    run_gpu_suite(__file__, tmp_path)
