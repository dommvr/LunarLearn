"""Reductions, shape changes, and indexing on CPU and GPU."""

from functools import partial

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS, InputCase
from tests.helpers import assert_close_torch, check_grad, to_torch

_SPECS = {spec.name: spec for spec in OPS if spec.group == "B"}
_CASES = [(spec, case) for spec in _SPECS.values() for case in spec.inputs()]
_FLOAT_DTYPES = pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64],
    ids=["float32", "float64"],
)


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
        pytest.param(spec, id=name)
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


@pytest.mark.parametrize("keepdims", [False, True], ids=["drop-dims", "keep-dims"])
@pytest.mark.parametrize(
    ("values", "axis"),
    [
        pytest.param(
            np.array([-np.inf, -np.inf]),
            0,
            id="negative-infinities",
        ),
        pytest.param(
            np.array([np.inf, 0.0]),
            0,
            id="positive-infinity",
        ),
        pytest.param(
            np.array([np.inf, np.inf]),
            0,
            id="positive-infinities",
        ),
        pytest.param(
            np.array([np.inf, -np.inf]),
            0,
            id="opposite-infinities",
        ),
        pytest.param(np.array([np.nan, 0.0]), 0, id="nan"),
        pytest.param(
            np.array([[-np.inf, -np.inf], [-0.5, 1.5]]),
            1,
            id="mixed-rows",
        ),
        pytest.param(np.empty((0, 3)), 0, id="empty-axis-0"),
        pytest.param(np.empty((3, 0)), 1, id="empty-axis-1"),
    ],
)
def test_logsumexp_nonfinite_and_empty(ops_backend, values, axis, keepdims):
    spec = _SPECS["logsumexp"]
    case = InputCase("nonfinite-or-empty", (values,), {"axis": axis, "keepdims": keepdims})
    expected = _reference(spec, case, _torch_args(case.args))
    actual = _lunar_call(spec, case, _lunar_args(ops_backend, case.args))
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert actual.shape == tuple(expected.shape)
    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_allclose(
        actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-8, equal_nan=True
    )


@pytest.mark.parametrize("keepdims", [False, True], ids=["drop-dims", "keep-dims"])
def test_logsumexp_finite_result_backward(ops_backend, keepdims):
    spec = _SPECS["logsumexp"]
    values = np.array([[-np.inf, 0.0, -np.inf], [1.0, -np.inf, 2.0]])
    case = InputCase("finite-result", (values,), {"axis": 1, "keepdims": keepdims})
    _assert_forward(ops_backend, spec, case, case.args)
    _assert_backward(ops_backend, spec, case, np.float64, spec.grad_args)


@pytest.fixture(
    params=[
        pytest.param(("C", False), id="c-order"),
        pytest.param(("F", False), id="fortran-order"),
        pytest.param(("F", True), id="fortran-order-with-hook"),
    ],
)
def flattened_concatenation(ops_backend, request):
    from lunarlearn.core.tensor import ops

    order, with_hook = request.param
    values = (
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], order=order),
        np.array([-1.0, -2.0]),
        np.array([[[0.25, 0.5], [0.75, 1.0]]], order=order),
    )
    (inputs,) = _lunar_args(ops_backend, (values,), grad_args=(0,))
    (refs,) = _torch_args((values,), grad_args=(0,))
    if order == "F":
        assert inputs[0].data.flags.f_contiguous
        assert inputs[2].data.flags.f_contiguous
    if with_hook:
        inputs[0].register_activation_hook(lambda out: out * 0.7)
    actual = ops.concatenate(inputs, axis=None)
    expected = torch.cat([ref.flatten() for ref in refs])
    if with_hook:
        expected = expected * 0.7
    return actual, expected, inputs, refs


def test_concatenate_flattened_forward(ops_backend, flattened_concatenation):
    actual, expected, _, _ = flattened_concatenation
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)


def test_concatenate_flattened_backward(ops_backend, flattened_concatenation):
    actual, expected, inputs, refs = flattened_concatenation
    (upstream,) = _upstreams((expected,), np.float64)
    expected.backward(to_torch(upstream))
    actual.backward(ops_backend.xp.asarray(upstream))
    for operand, ref in zip(inputs, refs, strict=True):
        assert operand.grad is not None
        assert operand.grad.dtype == ref.grad.numpy().dtype
        assert_close_torch(operand.grad, ref.grad)


_REPEATED_SCATTER_CASES = pytest.mark.parametrize(
    ("shape", "dim", "index", "src_shape"),
    [
        pytest.param((2,), 0, [0, 0], (2,), id="vector"),
        pytest.param((3, 2), 0, [[2, 0], [1, 2], [2, 2]], (3, 2), id="axis-0"),
        pytest.param((2, 3), 1, [[2, 1, 2], [1, 0, 1]], (2, 3), id="axis-1"),
        pytest.param((3,), 0, [-1, 2], (2,), id="negative-alias"),
        pytest.param((2, 3), 1, [[0, 0, 2], [1, 1, 2]], (2, 1), id="broadcast-columns"),
        pytest.param((3, 2), 0, [[1, 2], [1, 0], [2, 0]], (3, 1), id="shared-source"),
    ],
)


def _scatter_reference(a, dim, index, src):
    output = a.copy()
    winners = np.full(a.shape, -1, dtype=np.intp)
    expanded_src = np.broadcast_to(src, index.shape)
    # np.ndindex visits positions in C order.
    for write, position in enumerate(np.ndindex(index.shape)):
        destination = position[:dim] + (index[position],) + position[dim + 1 :]
        output[destination] = expanded_src[position]
        winners[destination] = write
    return output, winners


@pytest.fixture
def repeated_scatter_args(shape, dim, index, src_shape):
    a = -np.arange(1, np.prod(shape) + 1, dtype=np.float64).reshape(shape)
    src = np.arange(1, np.prod(src_shape) + 1, dtype=np.float64).reshape(src_shape)
    return a, dim, np.array(index, dtype=np.int64), src


@_REPEATED_SCATTER_CASES
def test_scatter_repeated_forward(ops_backend, repeated_scatter_args):
    from lunarlearn.core.tensor import ops

    expected, _ = _scatter_reference(*repeated_scatter_args)
    actual = ops.scatter(*_lunar_args(ops_backend, repeated_scatter_args))
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert_close_torch(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "ops_backend",
    [pytest.param("cpu", marks=pytest.mark.slow), pytest.param("gpu", marks=pytest.mark.gpu)],
    indirect=True,
)
def test_scatter_repeated_large_forward(ops_backend):
    from lunarlearn.core.tensor import ops

    a = np.full((400, 5), -1.0)
    index = np.random.default_rng(997).integers(0, 5, size=(400, 4000), dtype=np.int64)
    # Unique values expose any losing write that ends up in the output.
    src = np.arange(index.size, dtype=np.float64).reshape(index.shape)
    args = (a, 1, index, src)
    expected, _ = _scatter_reference(*args)
    actual = ops.scatter(*_lunar_args(ops_backend, args))
    assert isinstance(actual.data, ops_backend.xp.ndarray)
    assert_close_torch(actual, expected, rtol=0, atol=0)


@_REPEATED_SCATTER_CASES
@pytest.mark.parametrize(
    "operand",
    [
        pytest.param(0, id="base"),
        pytest.param(3, id="src"),
    ],
)
def test_scatter_repeated_backward(ops_backend, repeated_scatter_args, operand):
    from lunarlearn.core.tensor import ops

    a, _, index, src = repeated_scatter_args
    _, winners = _scatter_reference(*repeated_scatter_args)
    written = winners >= 0
    upstream = np.arange(1, a.size + 1, dtype=np.float64).reshape(a.shape)
    if operand == 0:
        expected = np.where(written, 0, upstream)
    else:
        expected = np.zeros_like(src)
        # Map each winning write back to its original source before broadcasting.
        src_positions = np.arange(src.size).reshape(src.shape)
        expanded_positions = np.broadcast_to(src_positions, index.shape)
        winning_src_positions = expanded_positions.ravel()[winners[written]]
        np.add.at(expected.ravel(), winning_src_positions, upstream[written])

    args = _lunar_args(ops_backend, repeated_scatter_args, grad_args=(0, 3))
    ops.scatter(*args).backward(ops_backend.xp.asarray(upstream))
    assert args[operand].grad is not None
    assert args[operand].grad.dtype == expected.dtype
    assert_close_torch(args[operand].grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
# Finite differences require deterministic forward writes.
@_REPEATED_SCATTER_CASES
def test_scatter_repeated_finite_differences(ops_backend, repeated_scatter_args):
    from lunarlearn.core.tensor import ops

    a, dim, index, src = repeated_scatter_args
    indices = _lunar_tensor(ops_backend, index)
    check_grad(lambda base, source: ops.scatter(base, dim, indices, source), (a, src))


# ======================================================
# Memory layouts of reshape and transpose
# ======================================================
# On the CPU reshape may copy a transposed gradient in blocks of 8 elements along the last
# axis: less than one block, exact blocks, one element more and an incomplete last block.
_SAMPLE_COUNTS = pytest.mark.parametrize("samples", [0, 1, 7, 8, 9, 20])


def _distinct(shape, dtype=np.float64, start=1):
    """Different integers, exact also in float16, so that a misplaced element is visible."""
    return np.arange(start, start + int(np.prod(shape)), dtype=dtype).reshape(shape)


@_SAMPLE_COUNTS
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("samples_last", [True, False], ids=["reshape-transpose", "transpose-reshape"])
def test_reshape_and_transpose_of_samples(ops_backend, samples_last, samples, dtype):
    """Conv2D moves its batch axis like this: columns (C, H*W*N) and images (N, C, H, W)."""
    if samples_last:
        shape, result = (3, 4 * samples), (samples, 3, 2, 2)

        def move(x, transpose):
            return transpose(x.reshape(3, 2, 2, samples), (3, 0, 1, 2))
    else:
        shape, result = (samples, 3, 2, 2), (3, 4 * samples)

        def move(x, transpose):
            return transpose(x, (1, 2, 3, 0)).reshape(3, 4 * samples)

    values, upstream = _distinct(shape, dtype), _distinct(result, dtype, start=500)
    x = _lunar_tensor(ops_backend, values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    out = move(x, lambda t, axes: t.transpose(*axes))
    expected = move(ref, torch.permute)
    assert out.dtype == dtype
    assert_close_torch(out, expected, rtol=0, atol=0)

    out.backward(ops_backend.xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert x.grad.dtype == dtype
    assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@_SAMPLE_COUNTS
def test_reshape_and_transpose_integers(ops_backend, samples):
    values = _distinct((samples, 3, 2), np.int64, start=2**60)
    out = _lunar_tensor(ops_backend, values).transpose(1, 2, 0).reshape(-1, 2).transpose(1, 0)
    expected = to_torch(values).permute(1, 2, 0).reshape(3 * samples, 2).permute(1, 0)
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out.numpy(), expected.numpy())


# Each entry builds, from a function that creates a contiguous array of a given shape,
# an array of 6*n elements whose memory order differs from its index order.
_LAYOUTS = {
    "contiguous": lambda new, n: new((n, 6)),
    "fortran": lambda new, n: new((n, 6)).T,
    "samples-last": lambda new, n: new((n, 3, 2)).transpose(1, 2, 0),
    "samples-last-swapped": lambda new, n: new((n, 3, 2)).transpose(2, 1, 0),
    "samples-middle": lambda new, n: new((n, 3, 2)).transpose(1, 0, 2),
    "one-channel": lambda new, n: new((n, 1, 3, 2)).transpose(1, 2, 3, 0),
    "reversed-samples": lambda new, n: new((n, 3, 2))[::-1].transpose(1, 2, 0),
    "reversed-pixels": lambda new, n: new((n, 3, 2))[:, ::-1, ::-1].transpose(1, 2, 0),
    "skipped-samples": lambda new, n: new((2 * n, 3, 2))[::2].transpose(1, 2, 0),
    "skipped-vector": lambda new, n: new((6 * n, 2))[:, 1],
    "skipped-row": lambda new, n: new((6 * n, 2))[:, 1][None],
    "reversed-vector": lambda new, n: new((6 * n,))[::-1],
    "repeated-samples": lambda new, n: np.broadcast_to(new((3, 2, 1)), (3, 2, n)),
}


@_SAMPLE_COUNTS
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_reshape_gradient_layouts(ops_backend, layout, samples, dtype):
    xp = ops_backend.xp
    upstream = _LAYOUTS[layout](lambda shape: xp.asarray(_distinct(shape, dtype)), samples)
    before = ops_backend.to_device(upstream, "cpu").copy()

    x = _lunar_tensor(ops_backend, np.zeros(6 * samples, dtype), requires_grad=True)
    out = x.reshape(upstream.shape)
    # Call the rule itself, because the graph traversal casts its result to the dtype of x.
    out._backward(upstream)
    assert x.grad.dtype == dtype
    assert x.grad.shape == x.shape
    # Reshaping keeps the index order, so element i of x receives element i of the upstream gradient.
    np.testing.assert_array_equal(ops_backend.to_device(x.grad, "cpu"), before.ravel(order="C"))
    np.testing.assert_array_equal(ops_backend.to_device(upstream, "cpu"), before)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_reshape_and_transpose_scalars(ops_backend, dtype):
    x = _lunar_tensor(ops_backend, np.array(3.0, dtype), requires_grad=True)
    out = x.transpose().reshape(1).reshape(())
    assert out.shape == () and out.dtype == dtype
    out.backward(ops_backend.xp.asarray(5.0, dtype))
    assert x.grad.shape == () and x.grad.dtype == dtype
    assert float(out.data) == 3 and float(x.grad) == 5


# ======================================================
# Axes and shifts as lists and arrays (K-654, K-675, K-677)
# ======================================================
_REDUCED = np.random.default_rng(5).normal(size=(3, 4, 2))
# Infinite orders read the axes again in backward, to count ties.
_NORMS = {f"norm-{order}": {"ord": order} for order in (2, np.inf, -np.inf)}
_AXES_OPS = {name: {} for name in ("sum", "mean", "max", "min", "var", "std", "logsumexp")} | _NORMS
_NORMALIZED = ("normalize", "l2_normalize")
_SINGLE_AXIS = ("argmax", "argmin", "cumsum")


def _log_softmax_reference(x, axes):
    shifted = x - x.amax(axes, keepdim=True)
    return shifted - (shifted.exp() + 0.125).sum(axes, keepdim=True).log()


def _renorm_reference(x, axes, order):
    norm = torch.linalg.vector_norm(x, ord=order, dim=axes, keepdim=True)
    return x * torch.where(norm > 1.5, 1.5 / norm, 1.0)


# Operations that read axes without reducing them: the call and its reference for a tuple of
# axes. torch.softmax and torch.renorm take one axis, so these references are the formulas.
# epsilon and the infinite order make backward count ties along the axes again.
_OTHER_AXES_OPS = {
    "softmax": (
        lambda ops, x, axis: ops.softmax(x, axis=axis), lambda x, axes: x.exp() / x.exp().sum(axes, keepdim=True),
    ),
    "log_softmax": (lambda ops, x, axis: ops.log_softmax(x, axis=axis, epsilon=0.125), _log_softmax_reference),
    "renorm": (
        lambda ops, x, axis: ops.renorm(x, dim=axis, maxnorm=1.5), lambda x, axes: _renorm_reference(x, axes, 2),
    ),
    "renorm-inf": (
        lambda ops, x, axis: ops.renorm(x, p=np.inf, dim=axis, maxnorm=1.5),
        lambda x, axes: _renorm_reference(x, axes, np.inf),
    ),
    "flip": (lambda ops, x, axis: ops.flip(x, axis=axis), torch.flip),
    "squeeze": (lambda ops, x, axis: ops.squeeze(x, axis=axis), torch.squeeze),
}


def _sequence(kind, values):
    """Write a tuple of axes or shifts as the given type. Numbers and None stay as they are."""
    if not isinstance(values, tuple):
        return values
    if kind == "cupy":
        import cupy

        return cupy.asarray(values)
    return {"tuple": tuple, "list": list, "numpy": np.array}[kind](values)


def _device_kinds(kinds=("tuple", "list", "numpy", "cupy")):
    """Combine the devices with the argument types. CuPy arrays need a GPU."""
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for kind in kinds:
            if kind != "cupy" or device == "gpu":
                yield device, kind, marks


def _axis_type_cases():
    for device, kind, marks in _device_kinds():
        for name in (*_AXES_OPS, *_NORMALIZED):
            for keepdims in (None,) if name in _NORMALIZED else (False, True):
                yield pytest.param(
                    device, name, kind, keepdims, marks=marks, id=f"{device}-{name}-{kind}-{keepdims}"
                )


@pytest.mark.parametrize("axes", [(0, 2), (-1, 0), (1,), (-2,)], ids=str)
@pytest.mark.parametrize(
    ("ops_backend", "name", "kind", "keepdims"), list(_axis_type_cases()), indirect=["ops_backend"]
)
def test_axis_types(ops_backend, name, kind, keepdims, axes):
    spec = _SPECS[name.split("-")[0]]
    kwargs = _AXES_OPS.get(name, {}) | ({} if keepdims is None else {"keepdims": keepdims})
    results = []
    for axis in (axes, _sequence(kind, axes)):
        case = InputCase("axes", (_REDUCED,), {"axis": axis} | kwargs)
        x, = _lunar_args(ops_backend, case.args, (0,))
        out = _lunar_call(spec, case, (x,))
        upstream = _upstreams((out,), np.float64)[0]
        out.backward(ops_backend.xp.asarray(upstream))
        results.append((out.numpy(), ops_backend.to_device(x.grad, "cpu")))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    expected = _reference(spec, InputCase("axes", (_REDUCED,), {"axis": axes} | kwargs), (ref_x,))
    expected.backward(to_torch(upstream))
    for actual, reference in zip(results[0], (expected, ref_x.grad), strict=True):
        assert_close_torch(actual, reference)
    # Every type of the argument takes the same path as the tuple.
    for actual, reference in zip(results[1], results[0], strict=True):
        np.testing.assert_array_equal(actual, reference)


def _run_other(backend, name, values, axis):
    """Return the result, its random upstream gradient and the gradient of the input."""
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(backend, (values,), (0,))
    out = _OTHER_AXES_OPS[name][0](ops, x, axis)
    upstream = _upstreams((out,), np.float64)[0]
    out.backward(backend.xp.asarray(upstream))
    return out.numpy(), upstream, backend.to_device(x.grad, "cpu")


def _other_axis_type_cases():
    for device, kind, marks in _device_kinds():
        for name in _OTHER_AXES_OPS:
            yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize("axes", [(0, 2), (-1, 0), (1,), (-2,)], ids=str)
@pytest.mark.parametrize(
    ("ops_backend", "name", "kind"), list(_other_axis_type_cases()), indirect=["ops_backend"]
)
def test_other_axis_types(ops_backend, name, kind, axes):
    values = _REDUCED
    if name == "squeeze":
        # Only axes of length one can be removed.
        values = values.max(axis=axes, keepdims=True)
    expected = _run_other(ops_backend, name, values, axes)
    ref_x = to_torch(values, requires_grad=True)
    ref = _OTHER_AXES_OPS[name][1](ref_x, axes)
    ref.backward(to_torch(expected[1]))
    assert_close_torch(expected[0], ref)
    assert_close_torch(expected[2], ref_x.grad)
    # Every type of the argument takes the same path as the tuple.
    actual = _run_other(ops_backend, name, values, _sequence(kind, axes))
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize(
    ("ops_backend", "name", "kind"), list(_other_axis_type_cases()), indirect=["ops_backend"]
)
def test_other_empty_sequence_selects_no_axes(ops_backend, name, kind):
    axis = np.array([], dtype=np.int64) if kind == "numpy" else _sequence(kind, ())
    if kind == "cupy":
        axis = axis.astype(np.int64)
    values = _REDUCED[:1]
    expected = _run_other(ops_backend, name, values, ())
    actual = _run_other(ops_backend, name, values, axis)
    assert expected[0].shape == values.shape
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def _other_scalar_cases():
    for device, kind, marks in _device_kinds(("numpy", "cupy")):
        for name in _OTHER_AXES_OPS:
            yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize(
    ("ops_backend", "name", "kind"), list(_other_scalar_cases()), indirect=["ops_backend"]
)
def test_other_array_without_axes_is_a_number(ops_backend, name, kind):
    values = _REDUCED[:, :1]
    axis = np.array(1) if kind == "numpy" else ops_backend.xp.array(1)
    expected = _run_other(ops_backend, name, values, 1)
    for result, reference in zip(_run_other(ops_backend, name, values, axis), expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def _scalar_input_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _OTHER_AXES_OPS:
            # NumPy and CuPy reject an axis of a scalar in flip.
            for axis in (None, ()) if name == "flip" else (None, (), 0, -1):
                yield pytest.param(device, name, axis, marks=marks, id=f"{device}-{name}-{axis}")


@pytest.mark.parametrize(("ops_backend", "name", "axis"), list(_scalar_input_cases()), indirect=["ops_backend"])
def test_other_axes_of_a_scalar(ops_backend, name, axis):
    values = np.array(-2.5)
    out, upstream, grad = _run_other(ops_backend, name, values, axis)
    ref_x = to_torch(values, requires_grad=True)
    # Every accepted axis selects the single element, as the empty tuple does.
    ref = _OTHER_AXES_OPS[name][1](ref_x, ())
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(grad, ref_x.grad)


@pytest.mark.parametrize("name", [*_AXES_OPS, *_NORMALIZED])
def test_empty_list_reduces_no_axes(ops_backend, name):
    spec = _SPECS[name.split("-")[0]]
    results = []
    for axis in ((), []):
        x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
        out = _lunar_call(spec, InputCase("empty", (), {"axis": axis} | _AXES_OPS.get(name, {})), (x,))
        assert out.shape == _REDUCED.shape
        out.sum().backward()
        results.append((out.numpy(), ops_backend.to_device(x.grad, "cpu")))
    for actual, reference in zip(results[1], results[0], strict=True):
        np.testing.assert_array_equal(actual, reference)


def _array_scalar_cases():
    for device, kind, marks in _device_kinds(("numpy", "cupy")):
        for name in (*_AXES_OPS, *_NORMALIZED, *_SINGLE_AXIS):
            yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize(("ops_backend", "name", "kind"), list(_array_scalar_cases()), indirect=["ops_backend"])
def test_array_without_axes_is_a_number(ops_backend, name, kind):
    """np.argmin(sizes) returns a number, but xp.array(1) and CuPy reductions return 0-d arrays."""
    spec = _SPECS[name.split("-")[0]]
    results = []
    for axis in (1, _sequence(kind, (1,))[0]):
        x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
        # NumPy indexing returns a scalar, so make it an array again.
        axis = np.array(axis) if kind == "numpy" and not isinstance(axis, int) else axis
        out = _lunar_call(spec, InputCase("scalar", (), {"axis": axis} | _AXES_OPS.get(name, {})), (x,))
        grad = None
        if out.requires_grad:
            out.backward(ops_backend.xp.asarray(_upstreams((out,), np.float64)[0]))
            grad = ops_backend.to_device(x.grad, "cpu")
        results.append((out.numpy(), grad))
    for actual, reference in zip(results[1], results[0], strict=True):
        np.testing.assert_array_equal(actual, reference)


def _single_axis_cases():
    for device, kind, marks in _device_kinds():
        for name in _SINGLE_AXIS:
            yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize("axes", [(1,), (0, 2), (0, 5), (1, 1)], ids=str)
@pytest.mark.parametrize(("ops_backend", "name", "kind"), list(_single_axis_cases()), indirect=["ops_backend"])
def test_operations_along_one_axis_reject_every_sequence(ops_backend, name, kind, axes):
    """D-143: argmax and argmin take one axis, like cumsum. CuPy alone would accept a tuple."""
    args = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with pytest.raises(TypeError, match=None if name == "cumsum" else "axis"):
        _lunar_call(_SPECS[name], InputCase("axes", (), {"axis": _sequence(kind, axes)}), args)


# The last two repeat an axis, whose shifts then add up, and give one shift for two axes.
_ROLLS = [((1, -2), (0, -1)), ((5,), (1,)), ((1, 1), (0, -3)), (1, (0, 2))]


def _roll_type_cases():
    for device, kind, marks in _device_kinds():
        # Both arguments of the same type, and each one next to a tuple.
        for shift_kind, axis_kind in dict.fromkeys([(kind, kind), (kind, "tuple"), ("tuple", kind)]):
            for shift, axis in _ROLLS:
                yield pytest.param(
                    device, shift_kind, axis_kind, shift, axis, marks=marks,
                    id=f"{device}-{shift_kind}-{axis_kind}-{shift}-{axis}",
                )


@pytest.mark.parametrize(
    ("ops_backend", "shift_kind", "axis_kind", "shift", "axis"), list(_roll_type_cases()), indirect=["ops_backend"]
)
def test_roll_argument_types(ops_backend, shift_kind, axis_kind, shift, axis):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    out = ops.roll(x, _sequence(shift_kind, shift), axis=_sequence(axis_kind, axis))
    ref = torch.roll(ref_x, shift if isinstance(shift, tuple) else (shift,) * len(axis), axis)
    upstream = _upstreams((ref,), np.float64)[0]
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize(
    ("ops_backend", "kind"),
    [
        pytest.param(device, kind, marks=marks, id=f"{device}-{kind}")
        for device, kind, marks in _device_kinds()
    ],
    indirect=["ops_backend"],
)
def test_roll_without_axes_adds_the_shifts(ops_backend, kind):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    out = ops.roll(x, _sequence(kind, (3, 2)))
    # torch.roll takes one shift for the flattened input.
    ref = torch.roll(ref_x, 5)
    upstream = _upstreams((ref,), np.float64)[0]
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


# Each wrong argument with the error it must raise. AxisError is a ValueError.
_WRONG_AXES = {
    "fraction": (1.5, TypeError),
    "string": ("1", TypeError),
    "fraction-in-axes": ((0, 1.5), TypeError),
    "whole-float-in-axes": ((0.0, 1.0), TypeError),
    "string-in-axes": (("0", "1"), TypeError),
    "nested": (((0, 1),), TypeError),
    "mask": (np.array([True, False]), TypeError),
    # x.sum(True) is a likely slip for x.sum(keepdims=True), and True equals 1 in Python.
    "true": (True, TypeError),
    "bools-in-axes": ((True, False), TypeError),
    "repeated": ((1, 1), ValueError),
    "repeated-negative": ((0, -3), ValueError),
    "out-of-range": (3, ValueError),
    "out-of-range-in-axes": ((0, 3), ValueError),
    "out-of-range-negative": ((-4,), ValueError),
}


def _raises(error, value, argument):
    """Expect the error of a wrong argument. D-145: the one for True and False names the argument."""
    holds_bool = any(isinstance(v, bool) for v in (value if isinstance(value, tuple) else (value,)))
    return pytest.raises(error, match=rf"\b{argument}\b" if holds_bool else None)


def _wrong_cases(wrong):
    cases = []
    for device, kind, marks in _device_kinds():
        for name, (value, error) in wrong.items():
            # Numbers do not depend on the type of the sequence, and CuPy has no string arrays.
            single = not isinstance(value, tuple)
            if single and kind != "tuple" or kind == "cupy" and "string" in name:
                continue
            cases.append(pytest.param(
                device, kind, value, error, marks=marks, id=f"{device}-{kind}-{name}"
            ))
    return cases


@pytest.mark.parametrize("name", [*_AXES_OPS, *_NORMALIZED])
@pytest.mark.parametrize(
    ("ops_backend", "kind", "value", "error"), _wrong_cases(_WRONG_AXES), indirect=["ops_backend"]
)
def test_wrong_axes_fail_in_forward(ops_backend, name, kind, value, error):
    args = _lunar_args(ops_backend, (_REDUCED,), (0,))
    case = InputCase("wrong", (), {"axis": _sequence(kind, value)} | _AXES_OPS.get(name, {}))
    with _raises(error, value, "axis"):
        _lunar_call(_SPECS[name.split("-")[0]], case, args)


def _other_wrong_cases():
    for case in _wrong_cases(_WRONG_AXES):
        device, kind, value, error = case.values
        for name in _OTHER_AXES_OPS:
            yield pytest.param(
                device, name, kind, value, error, marks=case.marks, id=f"{name}-{case.id}"
            )


@pytest.mark.parametrize(
    ("ops_backend", "name", "kind", "value", "error"), list(_other_wrong_cases()), indirect=["ops_backend"]
)
def test_other_wrong_axes_fail_in_forward(ops_backend, name, kind, value, error):
    from lunarlearn.core.tensor import ops

    # Axes of length one, so that squeeze can fail only because of the argument.
    x, = _lunar_args(ops_backend, (np.ones((1, 1, 1)),), (0,))
    with _raises(error, value, "dim" if name.startswith("renorm") else "axis"):
        _OTHER_AXES_OPS[name][0](ops, x, _sequence(kind, value))


@pytest.mark.parametrize("name", _SINGLE_AXIS)
@pytest.mark.parametrize(("value", "error"), [(1.5, TypeError), ("1", TypeError), (3, ValueError), (-4, ValueError)])
def test_wrong_single_axis_fails_in_forward(ops_backend, name, value, error):
    args = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with pytest.raises(error):
        _lunar_call(_SPECS[name], InputCase("wrong", (), {"axis": value}), args)


@pytest.mark.parametrize(("name", "value"), [
    pytest.param(name, value, id=f"{name}-{value}")
    for name in _SINGLE_AXIS
    for value in (True, False, [True, False], (True, False))
])
def test_single_axis_rejects_bools(ops_backend, name, value):
    args = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with pytest.raises(TypeError, match=r"\baxis\b"):
        _lunar_call(_SPECS[name], InputCase("wrong", (), {"axis": value}), args)


_WRONG_SHIFTS = {
    "fraction": (1.5, TypeError),
    "string": ("1", TypeError),
    "fraction-in-shifts": ((1, 0.5), TypeError),
    "string-in-shifts": (("1", "2"), TypeError),
    "nested": (((1, 2),), (TypeError, ValueError)),
    "mask": (np.array([True, False]), TypeError),
    "true": (True, TypeError),
    "bools-in-shifts": ((True, False), TypeError),
    "too-many": ((1, 2, 3), ValueError),
}


@pytest.mark.parametrize(
    ("ops_backend", "kind", "value", "error"),
    _wrong_cases(_WRONG_SHIFTS),
    indirect=["ops_backend"],
)
def test_wrong_shifts_fail_in_forward(ops_backend, kind, value, error):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with _raises(error, value, "shift"):
        ops.roll(x, _sequence(kind, value), axis=(0, 1))


@pytest.mark.parametrize(
    ("ops_backend", "kind", "value", "error"),
    # roll allows a repeated axis, as PyTorch does.
    _wrong_cases({name: case for name, case in _WRONG_AXES.items() if "repeated" not in name}),
    indirect=["ops_backend"],
)
def test_wrong_roll_axes_fail_in_forward(ops_backend, kind, value, error):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with _raises(error, value, "axis"):
        ops.roll(x, 1, axis=_sequence(kind, value))


# ======================================================
# Integer types of axes and shifts (F5.1-C)
# ======================================================
def _torch_unsqueeze(x, axes):
    """Insert axes given as positions in the result. torch.unsqueeze takes one at a time."""
    if isinstance(axes, int):
        return x.unsqueeze(axes)
    rank = x.ndim + len(axes)
    for axis in sorted(axis % rank for axis in axes):
        x = x.unsqueeze(axis)
    return x


_INTEGER_CALLS = {
    "expand_dims": (lambda ops, x, v: ops.expand_dims(x, axis=v), _torch_unsqueeze),
    "unsqueeze": (lambda ops, x, v: ops.unsqueeze(x, axis=v), _torch_unsqueeze),
    "sum": (lambda ops, x, v: ops.sum(x, axis=v), lambda x, v: x.sum(v)),
    "max": (lambda ops, x, v: ops.max(x, axis=v), lambda x, v: x.amax(v)),
    "cumsum": (lambda ops, x, v: ops.cumsum(x, axis=v), lambda x, v: x.cumsum(v)),
    "argmax": (lambda ops, x, v: ops.argmax(x, axis=v), lambda x, v: x.argmax(v)),
    "softmax": (lambda ops, x, v: ops.softmax(x, axis=v), lambda x, v: x.exp() / x.exp().sum(v, keepdim=True)),
    "flip": (lambda ops, x, v: ops.flip(x, axis=v), lambda x, v: x.flip(v)),
    # Negating an unsigned shift in backward would wrap around: -uint8(2) is 254.
    "roll-shift": (lambda ops, x, v: ops.roll(x, v, 1 if np.ndim(v) == 0 else (1, 2)),
                   lambda x, v: x.roll(v, 1 if isinstance(v, int) else (1, 2))),
    "roll-axis": (lambda ops, x, v: ops.roll(x, 1 if np.ndim(v) == 0 else (1, 1), v),
                  lambda x, v: x.roll(1 if isinstance(v, int) else (1, 1), v)),
}


@pytest.mark.parametrize("dtype", ["int8", "int32", "int64", "uint8", "uint64"])
@pytest.mark.parametrize("value", [0, 2, (0, 2)], ids=str)
@pytest.mark.parametrize("name", _INTEGER_CALLS)
def test_every_integer_type_is_an_axis_or_a_shift(ops_backend, name, value, dtype):
    """D-142 accepts integers of any width, as NumPy numbers and as elements of a list or an array."""
    from lunarlearn.core.tensor import ops

    call, reference = _INTEGER_CALLS[name]
    if name in _SINGLE_AXIS and isinstance(value, tuple):
        value = 1
    if isinstance(value, tuple):
        arguments = [np.array(value, dtype), list(np.array(value, dtype)), tuple(np.array(value, dtype))]
    else:
        # np.argmin(sizes) returns such a number, and an array without axes also holds one.
        arguments = [np.dtype(dtype).type(value), np.array(value, dtype)]
    if ops_backend.get_device() == "gpu":
        arguments.append(ops_backend.xp.array(value, dtype))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    ref = reference(ref_x, value)
    upstream = _upstreams((ref,), np.float64)[0]
    if ref.requires_grad:
        ref.backward(to_torch(upstream))
    for argument in arguments:
        x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
        out = call(ops, x, argument)
        assert_close_torch(out, ref)
        assert out.requires_grad is ref.requires_grad
        if out.requires_grad:
            out.backward(ops_backend.xp.asarray(upstream))
            assert_close_torch(x.grad, ref_x.grad)


# ======================================================
# One axis or offset, and repeat counts (K-681, K-683)
# ======================================================
# Any axis of _REDUCED has at least two elements. The repeated indices add up their gradients.
_GATHERED = np.random.default_rng(6).integers(0, 2, size=_REDUCED.shape)


def _gather(ops, x, v, index=_GATHERED):
    return ops.gather(x, v, type(x)(index, dtype="int64"))


# The name of the argument that holds the number, the call and its reference in PyTorch.
_NUMBER_OPS = {
    "stack": ("axis", lambda ops, x, v: ops.stack([x, x * 2], axis=v), lambda x, v: torch.stack([x, x * 2], v)),
    "concatenate": (
        "axis", lambda ops, x, v: ops.concatenate([x, x * 2], axis=v), lambda x, v: torch.cat([x, x * 2], v),
    ),
    "repeat": ("axis", lambda ops, x, v: ops.repeat(x, 2, axis=v), lambda x, v: x.repeat_interleave(2, v)),
    "split": ("axis", lambda ops, x, v: ops.split(x, 2, axis=v)[1], lambda x, v: x.tensor_split(2, v)[1]),
    "split-at": ("axis", lambda ops, x, v: ops.split(x, [1], axis=v)[1], lambda x, v: x.tensor_split([1], v)[1]),
    "sort": ("dim", lambda ops, x, v: ops.sort(x, dim=v)[0], lambda x, v: x.sort(v)[0]),
    "sort-descending": (
        "dim", lambda ops, x, v: ops.sort(x, dim=v, descending=True)[0], lambda x, v: x.sort(v, descending=True)[0],
    ),
    "gather": ("dim", _gather, lambda x, v: x.gather(v, torch.tensor(_GATHERED))),
    "tril": ("k", lambda ops, x, v: ops.tril(x, k=v), lambda x, v: x.tril(v)),
    "flatten-start": (
        "start_dim", lambda ops, x, v: ops.flatten(x, start_dim=v), lambda x, v: x.flatten(start_dim=v),
    ),
    "flatten-end": ("end_dim", lambda ops, x, v: ops.flatten(x, end_dim=v), lambda x, v: x.flatten(end_dim=v)),
}


def _run_number(backend, name, value, upstream):
    """Return the result of an operation and the gradient of its input."""
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(backend, (_REDUCED,), (0,))
    out = _NUMBER_OPS[name][1](ops, x, value)
    out.backward(backend.xp.asarray(upstream))
    return out.numpy(), backend.to_device(x.grad, "cpu")


def _number(kind, value):
    """Write a Python number as a NumPy number or as an array without axes."""
    if kind == "cupy-0d":
        import cupy

        return cupy.array(value)
    return {"numpy": np.int64, "numpy-uint8": np.uint8, "numpy-0d": np.array}[kind](value)


def _number_type_cases():
    """Combine the operations with the types of a number. A CuPy number may also come with a CPU tensor."""
    for device in ("cpu", "gpu"):
        for kind in ("numpy", "numpy-uint8", "numpy-0d", "cupy-0d"):
            marks = [pytest.mark.gpu] if "cupy" in kind or device == "gpu" else []
            for name in _NUMBER_OPS:
                for value in (1,) if "uint" in kind else (1, -2):
                    yield pytest.param(
                        device, name, kind, value, marks=marks, id=f"{device}-{name}-{kind}-{value}"
                    )


@pytest.mark.parametrize(
    ("ops_backend", "name", "kind", "value"), list(_number_type_cases()), indirect=["ops_backend"]
)
def test_one_number_of_any_integer_type(ops_backend, name, kind, value):
    """D-145: a NumPy number and an array without axes act like the Python number, and stay as they are."""
    ref_x = to_torch(_REDUCED, requires_grad=True)
    ref = _NUMBER_OPS[name][2](ref_x, value)
    upstream = _upstreams((ref,), np.float64)[0]
    ref.backward(to_torch(upstream))
    expected = _run_number(ops_backend, name, value, upstream)
    for result, reference in zip(expected, (ref, ref_x.grad), strict=True):
        assert_close_torch(result, reference)
    argument = _number(kind, value)
    actual = _run_number(ops_backend, name, argument, upstream)
    assert int(argument) == value
    for result, reference in zip(actual, expected, strict=True):
        assert result.shape == reference.shape
        np.testing.assert_array_equal(result, reference)


# The same operations without an axis, which then work on the flattened tensor.
_FLATTENED = {
    "concatenate": lambda x: torch.cat([x.flatten(), x.flatten() * 2]),
    "repeat": lambda x: x.flatten().repeat_interleave(2),
    "sort": lambda x: x.flatten().sort()[0],
    "gather": lambda x: x.flatten()[_GATHERED.ravel()],
}


@pytest.mark.parametrize("name", _FLATTENED)
def test_none_still_flattens(ops_backend, monkeypatch, name):
    if name == "gather":
        # Without an axis the index has one dimension.
        call = partial(_gather, index=_GATHERED.ravel())
        monkeypatch.setitem(_NUMBER_OPS, name, ("dim", call, None))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    ref = _FLATTENED[name](ref_x)
    upstream = _upstreams((ref,), np.float64)[0]
    ref.backward(to_torch(upstream))
    actual = _run_number(ops_backend, name, None, upstream)
    for result, reference in zip(actual, (ref, ref_x.grad), strict=True):
        assert_close_torch(result, reference)


# scatter reads its axis only in forward, and accepted the right types before D-145.
_REJECTING_OPS = {name: (argument, call) for name, (argument, call, _) in _NUMBER_OPS.items()} | {
    "scatter": ("dim", lambda ops, x, v: ops.scatter(x, v, type(x)(_GATHERED, dtype="int64"), x * 2)),
}
_WRONG_NUMBERS = {
    "true": True,
    "false": False,
    "bools-in-list": [True, False],
    "bools-in-tuple": (True, False),
    "numpy-bool": np.True_,
    "bool-array": np.array(True),
    "one-element-tuple": (1,),
    "one-element-list": [1],
    "one-element-array": np.array([1]),
    "tuple": (0, 1),
    "empty": (),
    "fraction": 1.5,
    "whole-float": 1.0,
    "zero-float": 0.0,
    "numpy-float": np.float64(1),
    "float-array": np.array(1.0),
    "string": "1",
}


def _wrong_number_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _REJECTING_OPS:
            for kind in _WRONG_NUMBERS:
                yield pytest.param(
                    device, name, kind, marks=marks, id=f"{device}-{name}-{kind}"
                )


@pytest.mark.parametrize(("ops_backend", "name", "kind"), list(_wrong_number_cases()), indirect=["ops_backend"])
def test_wrong_numbers_fail_in_forward(ops_backend, name, kind):
    from lunarlearn.core.tensor import ops

    argument, call = _REJECTING_OPS[name]
    value = _WRONG_NUMBERS[kind]
    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    values = [value]
    if ops_backend.get_device() == "gpu" and isinstance(value, np.ndarray):
        values.append(ops_backend.xp.asarray(value))
    for wrong in values:
        with pytest.raises(TypeError, match=rf"\b{argument}\b" if kind in ("true", "false") else None):
            call(ops, x, wrong)


@pytest.mark.parametrize("kind", ["python", "numpy-0d"])
@pytest.mark.parametrize("name", [name for name in _REJECTING_OPS if name != "tril"])
def test_number_out_of_range_fails_in_forward(ops_backend, name, kind):
    """Any k is a valid diagonal of tril, so only the axes have a range."""
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    # stack counts the axes of its result.
    rank = x.ndim + (name == "stack")
    for value in (rank, -rank - 1):
        with pytest.raises((IndexError, ValueError)):
            _REJECTING_OPS[name][1](ops, x, value if kind == "python" else np.array(value))


_WRONG_REPEATS = {
    "fraction": 1.5,
    "whole-float": 2.0,
    "true": True,
    "string": "2",
    "fractions-in-list": [1.5, 2.7, 1],
    "fraction-in-tuple": (1, 2.7, 1),
    "bools-in-list": [True, False, True],
    "float-array": np.array([1.5, 2.7, 1]),
    "whole-float-array": np.array([1.0, 2.0, 1.0]),
    "bool-array": np.array([True, False, True]),
    "float-0d": np.array(1.5),
    "bool-0d": np.array(True),
}


def _wrong_repeat_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for kind in _WRONG_REPEATS:
            yield pytest.param(device, kind, marks=marks, id=f"{device}-{kind}")


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize(("ops_backend", "kind"), list(_wrong_repeat_cases()), indirect=["ops_backend"])
def test_repeats_must_be_integers(ops_backend, kind, requires_grad):
    """K-683: the backends round 2.7 down to 2 repetitions."""
    from lunarlearn.core.tensor import ops

    x = _lunar_tensor(ops_backend, _REDUCED, requires_grad=requires_grad)
    repeats = _WRONG_REPEATS[kind]
    if isinstance(repeats, np.ndarray):
        repeats = ops_backend.xp.asarray(repeats)
    with pytest.raises(TypeError):
        ops.repeat(x, repeats, axis=0)


@pytest.mark.parametrize("kind", ["tuple", "list", "numpy-numbers", "range", "array", "int8-array"])
def test_integer_repeats(ops_backend, kind):
    from lunarlearn.core.tensor import ops

    counts = [0, 1, 2]
    repeats = {
        "tuple": tuple(counts),
        "list": counts,
        "numpy-numbers": list(np.array(counts)),
        "range": range(3),
        "array": ops_backend.xp.array(counts),
        "int8-array": ops_backend.xp.array(counts, dtype="int8"),
    }[kind]
    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    out = ops.repeat(x, repeats, axis=0)
    ref = ref_x.repeat_interleave(torch.tensor(counts), 0)
    upstream = _upstreams((ref,), np.float64)[0]
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("kind", _WRONG_REPEATS)
def test_wrong_repeats_name_the_argument(ops_backend, kind):
    """The call also takes an axis, so the message must say which argument is wrong."""
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    repeats = _WRONG_REPEATS[kind]
    if isinstance(repeats, np.ndarray):
        repeats = ops_backend.xp.asarray(repeats)
    with pytest.raises(TypeError, match=r"\brepeats\b"):
        ops.repeat(x, repeats, axis=0)


@pytest.mark.parametrize("axis", [None, 1])
def test_one_repeat_count_in_an_array(ops_backend, axis):
    """An array without axes holds one count, which the caller may change before backward."""
    from lunarlearn.core.tensor import ops

    repeats = ops_backend.xp.array(2)
    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    out = ops.repeat(x, repeats, axis=axis)
    ref = ref_x.repeat_interleave(2, axis)
    repeats[...] = 3
    upstream = _upstreams((ref,), np.float64)[0]
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


# ======================================================
# New axes and the sections of split (K-684, K-685, D-148)
# ======================================================
_INSERTING = ("expand_dims", "unsqueeze")


def _inserted_axes_cases():
    for device, kind, marks in _device_kinds(("tuple", "list", "numpy", "cupy", "numpy-0d", "cupy-0d")):
        if kind == "cupy-0d" and device == "cpu":
            continue
        for axes in (0, 3, -1, -4) if kind.endswith("0d") else ((1,), (-1,), (0, 2), (-1, 0), (4, -5, 2)):
            yield pytest.param(device, kind, axes, marks=marks, id=f"{device}-{kind}-{axes}")


@pytest.mark.parametrize("name", _INSERTING)
@pytest.mark.parametrize(
    ("ops_backend", "kind", "axes"), list(_inserted_axes_cases()), indirect=["ops_backend"]
)
def test_inserted_axes_of_any_type(ops_backend, name, kind, axes):
    """An axis counts in the result, so 3 and -4 are valid for three dimensions."""
    from lunarlearn.core.tensor import ops

    ref_x = to_torch(_REDUCED, requires_grad=True)
    ref = _torch_unsqueeze(ref_x, axes)
    upstream = _upstreams((ref,), np.float64)[0]
    ref.backward(to_torch(upstream))
    for argument in (axes, _number(kind, axes) if kind.endswith("0d") else _sequence(kind, axes)):
        x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
        out = getattr(ops, name)(x, argument)
        assert out.shape == tuple(ref.shape)
        out.backward(ops_backend.xp.asarray(upstream))
        assert_close_torch(out, ref)
        assert_close_torch(x.grad, ref_x.grad)


_WRONG_NEW_AXES = {
    "true": True,
    "false": False,
    "bools-in-list": [True, False],
    "bools-in-tuple": (True, False),
    "fraction": 1.5,
    "zero-float": 0.0,
    "fraction-in-tuple": (0, 1.5),
    "string": "1",
    "string-in-list": ["1"],
    "nested": ((0, 1),),
    "bool-0d": np.array(True),
    "float-0d": np.array(0.0),
    "bool-array": np.array([True, False]),
    "float-array": np.array([0.0, 1.0]),
}


@pytest.mark.parametrize("name", _INSERTING)
@pytest.mark.parametrize("kind", _WRONG_NEW_AXES)
def test_wrong_new_axes_name_the_argument(ops_backend, name, kind):
    from lunarlearn.core.tensor import ops

    value = _WRONG_NEW_AXES[kind]
    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    for wrong in (value, ops_backend.xp.asarray(value)) if isinstance(value, np.ndarray) else (value,):
        with pytest.raises(TypeError, match=r"\baxis\b"):
            getattr(ops, name)(x, wrong)


@pytest.mark.parametrize("name", _INSERTING)
@pytest.mark.parametrize("axes", [4, -5, (0, 5), (1, 1), [0, -5]], ids=str)
def test_new_axes_out_of_range(ops_backend, name, axes):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    with pytest.raises((IndexError, ValueError)):
        getattr(ops, name)(x, axes)


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("kind", _WRONG_REPEATS)
def test_sections_must_be_integers(ops_backend, kind, requires_grad):
    """K-685: split rounded 2.7 down to two parts."""
    from lunarlearn.core.tensor import ops

    x = _lunar_tensor(ops_backend, _REDUCED, requires_grad=requires_grad)
    sections = _WRONG_REPEATS[kind]
    arrays = isinstance(sections, np.ndarray)
    for wrong in (sections, ops_backend.xp.asarray(sections)) if arrays else (sections,):
        with pytest.raises(TypeError, match=r"\bsections\b"):
            ops.split(x, wrong, axis=1)


def _section_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for sections in (3, (1, 3), (2, -1)):
            for kind in ("python", "list", "numpy", "numpy-numbers"):
                yield pytest.param(device, kind, sections, marks=marks, id=f"{device}-{kind}-{sections}")


@pytest.mark.parametrize(
    ("ops_backend", "kind", "sections"), list(_section_cases()), indirect=["ops_backend"]
)
def test_integer_sections(ops_backend, kind, sections):
    from lunarlearn.core.tensor import ops

    if isinstance(sections, int):
        # CuPy needs a number for the count of parts, so an array without axes works only on CPU.
        zero_dim = np.array(3) if ops_backend.get_device() == "cpu" else 3
        argument = {"numpy": zero_dim, "numpy-numbers": np.int64(3)}.get(kind, sections)
    elif kind == "numpy-numbers":
        argument = tuple(np.array(sections))
    else:
        argument = sections if kind == "python" else _sequence(kind, sections)
    x, = _lunar_args(ops_backend, (_REDUCED,), (0,))
    ref_x = to_torch(_REDUCED, requires_grad=True)
    outputs = ops.split(x, argument, axis=1)
    references = ref_x.tensor_split(sections, 1)
    assert len(outputs) == len(references) == 3
    upstreams = _upstreams(references, np.float64)
    _project(ops_backend, outputs, upstreams).backward()
    sum((ref * to_torch(g)).sum() for ref, g in zip(references, upstreams, strict=True)).backward()
    for out, ref in zip(outputs, references, strict=True):
        assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


# ======================================================
# Counts, widths and orders of axes (K-688, D-149)
# ======================================================
_FLAT_INPUT = np.random.default_rng(12).normal(size=(3, 4))
# Each operation with its argument, and wrong values of every shape that the argument can have.
_BOOL_SEQUENCES = {
    "true": True, "false": False, "numpy-true": np.True_, "bool-0d": np.array(True),
    "bools-in-tuple": (True, False), "bools-in-list": [True, False], "bool-in-list": [1, False],
    "numpy-bools": (np.True_, 0), "bool-array": np.array([True, False]),
}
_WRONG_COUNTS = {
    "tile": ("reps", lambda ops, x, v: ops.tile(x, v), _BOOL_SEQUENCES),
    "transpose": ("axes", lambda ops, x, v: ops.transpose(x, v), _BOOL_SEQUENCES),
    **{
        f"pad-{mode}": ("pad_width", lambda ops, x, v, mode=mode: ops.pad(x, v, mode=mode), _BOOL_SEQUENCES | {
            "nested-list": [[1, 1], [0, True]], "nested-tuple": ((False, 1), (0, 1)), "list-in-tuple": ([1, True], (0, 1)),
            "nested-numpy": [[np.True_, 1], [0, 1]], "nested-one": [[True], [1]],
            "nested-array": np.array([[True, False], [True, True]]),
        })
        for mode in ("constant", "reflect")
    },
}


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize(("name", "kind"), [(name, kind) for name, case in _WRONG_COUNTS.items() for kind in case[2]])
def test_counts_reject_bools_in_forward(ops_backend, name, kind, requires_grad):
    """K-688: True acted as 1 on one device, and failed on the other or only in backward."""
    from lunarlearn.core.tensor import ops

    argument, call, wrong = _WRONG_COUNTS[name]
    value = wrong[kind]
    x = _lunar_tensor(ops_backend, _FLAT_INPUT, requires_grad=requires_grad)
    for bad in (value, ops_backend.xp.asarray(value)) if isinstance(value, np.ndarray) else (value,):
        with pytest.raises(TypeError, match=rf"\b{argument}\b"):
            call(ops, x, bad)


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("value", [True, False, np.True_, 2.0, 0], ids=repr)
def test_upsample_rejects_wrong_scales_in_forward(ops_backend, value, mode):
    from lunarlearn.core.tensor import ops

    x = _lunar_tensor(ops_backend, _FLAT_INPUT[None, None], requires_grad=True)
    with pytest.raises(ValueError, match="scale_factor"):
        ops.upsample(x, scale_factor=value, mode=mode)


def _padded(x, widths, mode="constant"):
    return torch.nn.functional.pad(x, [w for pair in reversed(widths) for w in pair], mode=mode)


# Types that worked before D-149: the call, its reference and what the caller writes into an array.
_COUNTS = {
    "tile-number": (lambda ops, x, v: ops.tile(x, v), lambda x: x.tile(2), 2, ("python", "numpy", "numpy-0d", "cupy-0d")),
    "tile-sequence": (
        lambda ops, x, v: ops.tile(x, v), lambda x: x.tile(1, 2), (1, 2), ("tuple", "list", "range", "array", "numpy"),
    ),
    "tile-more-axes": (lambda ops, x, v: ops.tile(x, v), lambda x: x.tile(2, 1, 3), (2, 1, 3), ("tuple", "list", "array")),
    "pad-number": (
        lambda ops, x, v: ops.pad(x, v), lambda x: _padded(x, [(1, 1), (1, 1)]), 1, ("python", "numpy", "numpy-0d"),
    ),
    "pad-pair": (
        lambda ops, x, v: ops.pad(x, v), lambda x: _padded(x, [(1, 2), (1, 2)]), (1, 2),
        ("tuple", "list", "range", "array", "numpy"),
    ),
    "pad-nested": (
        lambda ops, x, v: ops.pad(x, v), lambda x: _padded(x, [(0, 2), (1, 0)]), ((0, 2), (1, 0)),
        ("tuple", "list", "array", "numpy"),
    ),
    "pad-nested-reflect": (
        lambda ops, x, v: ops.pad(x[None], [[0, 0], *v], mode="reflect"),
        lambda x: _padded(x[None], [(0, 2), (1, 0)], "reflect"), ((0, 2), (1, 0)), ("tuple", "list", "numpy"),
    ),
    "transpose": (
        lambda ops, x, v: ops.transpose(x, v), lambda x: x.permute(1, 0), (1, 0), ("tuple", "list", "array", "numpy"),
    ),
    "transpose-range": (lambda ops, x, v: ops.transpose(x, v), lambda x: x, (0, 1), ("range",)),
    "transpose-negative": (
        lambda ops, x, v: ops.transpose(x, v), lambda x: x.permute(-1, 0), (-1, 0), ("tuple", "list", "array", "numpy"),
    ),
    "transpose-none": (lambda ops, x, v: ops.transpose(x, v), lambda x: x.permute(1, 0), None, ("python",)),
}


def _count_argument(kind, value):
    """Write counts in another type. "numpy" replaces each number by a NumPy number, also in nested lists."""
    if kind == "cupy-0d":
        import cupy

        return cupy.array(value)
    if kind == "numpy":
        return [_count_argument(kind, v) for v in value] if isinstance(value, tuple) else np.int64(value)
    if kind == "list":
        return [list(v) if isinstance(v, tuple) else v for v in value]
    if kind == "range":
        return range(value[0], value[-1] + 1)
    return np.array(value) if kind in ("array", "numpy-0d") else value


def _count_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name, (*_, kinds) in _COUNTS.items():
            for kind in kinds:
                if kind != "cupy-0d" or device == "gpu":
                    yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize(("ops_backend", "name", "kind"), list(_count_cases()), indirect=["ops_backend"])
def test_counts_of_every_accepted_type(ops_backend, name, kind):
    from lunarlearn.core.tensor import ops

    call, reference, value, _ = _COUNTS[name]
    argument = _count_argument(kind, value)
    x, = _lunar_args(ops_backend, (_FLAT_INPUT,), (0,))
    ref_x = to_torch(_FLAT_INPUT, requires_grad=True)
    out, ref = call(ops, x, argument), reference(ref_x)
    if ops_backend.is_array(argument):
        argument[...] = 0  # Backward must not read the caller's array again.
    upstream = _upstreams((ref,), np.float64)[0]
    out.backward(ops_backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


def test_transpose_with_one_axis_number(ops_backend):
    from lunarlearn.core.tensor import ops

    x, = _lunar_args(ops_backend, (_FLAT_INPUT[0],), (0,))
    upstream = np.arange(4.0)
    for axes in (0, -1, (0,)):
        x.zero_grad()
        out = ops.transpose(x, axes)
        out.backward(ops_backend.xp.asarray(upstream))
        np.testing.assert_array_equal(out.numpy(), _FLAT_INPUT[0])
        np.testing.assert_array_equal(ops_backend.to_device(x.grad, "cpu"), upstream)
