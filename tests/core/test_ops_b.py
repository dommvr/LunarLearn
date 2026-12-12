"""Reductions, shape changes, and indexing on CPU and GPU."""

import numpy as np
import pytest
import torch

from tests.core.ops_checks import OPS_DEVICE, run_gpu_suite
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

# A failed forward blocks its gradient checks as well.
_BLOCKED = {
    "norm": "K-090",
    "l2_normalize": "K-090",
    ("flatten", "scalar"): "K-120",
    ("pad", "reflect"): "K-122",
    ("pad", "edge"): "K-122",
    "expand_dims": "K-013",
    ("searchsorted", "flatten-sequence"): "K-132",
}
_FORWARD_XFAIL = {
    "argmax": "K-088",
    "argmin": "K-088",
    ("sort", "descending-nonlast"): "K-130",
}
_BACKWARD_XFAIL = {
    ("sum", "scalar"): "K-114",
    ("max", "axes-keepdims"): "K-115",
    ("min", "axes-keepdims"): "K-115",
    ("logsumexp", "axis"): "K-115",
    ("logsumexp", "axes-keepdims"): "K-115",
    ("logsumexp", "large-values"): "K-115",
    ("max", "ties"): "K-116",
    ("min", "ties"): "K-116",
    ("normalize", "axes-epsilon"): "K-117",
    ("renorm", "default"): "K-119",
    ("renorm", "l1-axis-limit"): "K-119",
    ("transpose", "negative-axes"): "K-121",
    "pad": "K-123",
    ("squeeze", "negative-axis"): "K-124",
    ("slice", "repeated-indices"): "K-125",
    ("roll", "axes"): "K-126",
    ("repeat", "default"): "K-127",
    ("repeat", "zero-repeats"): "K-128",
    ("tile", "columns"): "K-129",
    ("tile", "short-reps"): "K-129",
    "sort": "K-131",
    "gather": "K-133",
    ("scatter", "default"): "K-134",
    ("scatter", "axis"): "K-134",
    ("scatter", "broadcast"): "K-134",
}
_GPU_FORWARD_XFAIL = {("sum", "scalar"): "K-114"}
_GPU_BACKWARD_XFAIL = {
    "mean": "K-086",
    "var": "K-086",
    "std": "K-086",
    ("transpose", "permutation"): "K-086",
    "concatenate": "K-086",
}


def _param(spec, case, *, backward=False, dtype=None):
    problems = _BACKWARD_XFAIL if backward else _FORWARD_XFAIL
    gpu_problems = _GPU_BACKWARD_XFAIL if backward else _GPU_FORWARD_XFAIL
    issue = None
    for known in (_BLOCKED, problems, gpu_problems if OPS_DEVICE == "gpu" else {}):
        issue = known.get((spec.name, case.name), known.get(spec.name))
        if issue:
            break
    args = (spec, case)
    test_id = f"{spec.name}-{case.name}"
    if dtype is not None:
        args += (dtype,)
        test_id += f"-{dtype.__name__}"
        if spec.name == "normalize_absmax" and dtype is np.float32:
            issue = "K-118"
    marks = pytest.mark.xfail(strict=True, reason=issue) if issue else ()
    return pytest.param(*args, id=test_id, marks=marks)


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
        return op(a, dim=kwargs.get("axis", -1))
    if name == "transpose":
        return op(a, kwargs.get("axes", tuple(reversed(range(a.ndim)))))
    if name == "pad":
        mode = kwargs.get("mode", "constant")
        widths = args[1] if mode == "constant" else args[1][1:]
        padding = tuple(width for pair in reversed(widths) for width in pair)
        if mode == "constant":
            return op(a, padding, mode, kwargs.get("constant_values", 0))
        return op(a, padding, "replicate" if mode == "edge" else mode)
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
    if name in {"roll", "repeat"}:
        return op(*args, dims=axis) if name == "roll" else op(*args, dim=axis)
    if name == "tril":
        return op(a, diagonal=kwargs.get("k", 0))
    if name == "searchsorted":
        return op(a.flatten(), args[1], side=kwargs.get("side", "left"))
    if name == "gather":
        dim, index = args[1:]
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
    [pytest.param(_SPECS[name], id=name) for name in ("sum", "mean")]
    + [
        pytest.param(
            _SPECS[name], id=name, marks=pytest.mark.xfail(strict=True, reason="K-088")
        )
        for name in ("cumsum", "argmax", "argmin")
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
        pytest.param(
            spec,
            case,
            id=f"{spec.name}-{case.name}",
            marks=pytest.mark.xfail(strict=True, reason="K-132")
            if case.name == "flatten-sequence"
            else (),
        )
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


def _assert_backward(ops_backend, spec, case, dtype, grad_args):
    args = _typed_args(case, dtype)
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
    [_param(spec, case, backward=True) for spec, case in _CASES if spec.differentiable],
)
def test_backward(ops_backend, spec, case, dtype):
    _assert_backward(ops_backend, spec, case, dtype, spec.grad_args)


@_FLOAT_DTYPES
@pytest.mark.xfail(strict=True, reason="K-135")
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
        _param(spec, case, backward=True)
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


@pytest.mark.xfail(strict=True, reason="K-089")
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
