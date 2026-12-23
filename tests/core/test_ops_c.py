"""Linear algebra, convolution windows, pooling and interpolation on CPU and GPU."""

import re
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, check_grad, to_torch

_SPECS = {spec.name: spec for spec in OPS if spec.group == "C"}
_CASES = [(spec, case) for spec in _SPECS.values() for case in spec.inputs()]
_HOOK_CASES = {spec.name: spec.inputs()[0].name for spec in _SPECS.values()}
# Use nearest so bilinear interpolation errors cannot mask the hook.
_HOOK_CASES["upsample"] = "nearest"


def _params(kind, *, typed=False):
    for spec, case in _CASES:
        if kind == "numeric" and not case.smooth:
            continue
        if kind == "hook" and case.name != _HOOK_CASES[spec.name]:
            continue
        for dtype in (np.float32, np.float64) if typed else (None,):
            args = (spec, case)
            test_id = f"{spec.name}-{case.name}"
            if typed:
                args += (dtype,)
                test_id += f"-{dtype.__name__}"
            yield pytest.param(*args, id=test_id)


def _tensor(backend, value, *, grad=False, order="C"):
    from lunarlearn.core.tensor.tensor import Tensor

    data = backend.xp.array(value, order=order)
    t = Tensor(data, requires_grad=grad, dtype=data.dtype)
    if order == "F":
        assert t.data.flags.f_contiguous
    return t


def _inputs(backend, spec, case, dtype, *, grad=False, order="C"):
    args = list(case.args)
    refs = list(case.args)
    for i in spec.grad_args:
        value = case.args[i].astype(dtype)
        args[i] = _tensor(backend, value, grad=grad, order=order)
        refs[i] = to_torch(value, requires_grad=grad)
    return args, refs


def _call(spec, case, args):
    from lunarlearn.core.tensor import ops

    return getattr(ops, spec.name)(*args, **case.kwargs)


def _window_grid(spatial, kernel, stride, dilation, padding=0):
    effective_kernel = (np.array(kernel) - 1) * dilation + 1
    available = np.array(spatial) + 2 * np.array(padding) - effective_kernel
    return tuple(map(int, available // stride + 1))


def _output_padding(grid, spatial, kernel, stride, dilation, padding):
    # LunarLearn takes the target shape, PyTorch takes its excess over the
    # smallest output of the transposed convolution on this input grid.
    extent = (np.array(grid) - 1) * stride + (np.array(kernel) - 1) * dilation + 1
    return tuple(map(int, np.array(spatial) + 2 * np.array(padding) - extent))


def _patch_reference(spec, args, kwargs):
    x = args[0]
    if spec.name == "im2col_transpose_flat":
        # Row c stores x[n, c, *position] with n changing fastest.
        return x.movedim(0, -1).reshape(x.shape[1], -1)

    fold = spec.name != "im2col"
    if fold:
        _, shape, kernel, stride, *output = args
        image = output[0] if output else shape
        # (C*K, L*N) -> (N, C*K, L)
        x = x.reshape(x.shape[0], -1, shape[0]).movedim(-1, 0)
    else:
        _, kernel, stride = args
        image = x.shape
    n, channels, *spatial = image
    options = dict(
        stride=stride,
        dilation=kwargs.get("dilation", 1),
        padding=kwargs.get("padding", 0),
    )
    if len(spatial) == 3:
        # F.unfold/fold are 2D only. One unit filter per channel and kernel
        # offset extracts individual voxels. Its transpose adds overlaps.
        kernel = tuple(map(int, np.broadcast_to(kernel, 3)))
        rows = channels * int(np.prod(kernel))
        filters = torch.eye(rows, dtype=x.dtype).reshape(rows, channels, *kernel)
        if fold:
            # With output_padding >= stride the output alone implies too
            # many windows. Use the original grid supplied to the gather.
            grid = shape[2:] if output else _window_grid(spatial, kernel, **options)
            extra = _output_padding(grid, spatial, kernel, **options)
            return F.conv_transpose3d(
                x.reshape(n, rows, *grid), filters, output_padding=extra, **options
            )
        patches = F.conv3d(x, filters, **options).flatten(2)
    else:
        if len(spatial) == 1:
            kernel = (1, int(np.prod(kernel)))
            options = {k: (0 if k == "padding" else 1, v) for k, v in options.items()}
            if fold:
                return spec.torch_op(x, (1, *spatial), kernel, **options).squeeze(2)
            x = x.unsqueeze(2)
        elif fold:
            return spec.torch_op(x, spatial, kernel, **options)
        patches = spec.torch_op(x, kernel, **options)
    return patches.permute(1, 2, 0).flatten(1)


def _reference(spec, case, args):
    op = spec.torch_op
    if spec.name in {
        "im2col",
        "col2im",
        "im2col_transpose_flat",
        "col2im_transpose_gather",
    }:
        return _patch_reference(spec, args, case.kwargs)
    if spec.name == "upsample":
        mode = case.kwargs.get("mode", "bilinear")
        align = case.kwargs.get("align_corners", True) if mode == "bilinear" else None
        return op(
            args[0],
            scale_factor=case.kwargs.get("scale_factor", 2),
            mode=mode,
            align_corners=align,
        )
    if spec.name == "dot" and case.name != "default":
        # NumPy dot contracts the last left axis with the penultimate right
        # axis and keeps both sets of batch axes. Scalars just multiply.
        a, b = args
        if a.ndim == 0 or b.ndim == 0:
            return a * b
        return torch.tensordot(a, b, dims=([-1], [-2 if b.ndim > 1 else 0]))
    if spec.name == "svd":
        return op(args[0], full_matrices=case.kwargs.get("full_matrices", False))
    if spec.name == "det" and case.name == "singular":
        # torch.linalg.det returns a zero gradient at diag(2, 0) on this CPU.
        # The determinant is a polynomial even here, with d(det)/dA[1,1] = 2.
        a = args[0]
        return a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    return op(*args, **case.kwargs)


def _assert_output(backend, actual, expected):
    if isinstance(expected, tuple):
        # Singular vectors are unique only up to simultaneous sign flips.
        # Compare magnitudes and each paired outer product to check signs.
        u, s, vh = actual
        ru, rs, rvh = expected
        _assert_output(backend, s, rs)
        _assert_output(backend, abs(u), ru.abs())
        _assert_output(backend, abs(vh), rvh.abs())
        k = rs.shape[-1]
        assert_close_torch(
            u.data[..., :, :k, None] * vh.data[..., None, :k, :],
            ru[..., :, :k, None] * rvh[..., None, :k, :],
        )
        return
    assert isinstance(actual.data, backend.xp.ndarray)
    assert actual.dtype == expected.detach().numpy().dtype
    assert_close_torch(actual, expected)


def _svd_projection(backend, result):
    # A sign-invariant scalar loss with nonuniform sensitivities to U, S and
    # Vh. Extra basis vectors in a full decomposition have no unique gradient.
    u, s, vh = result
    k = s.shape[-1]
    u, vh = u[..., :k], vh[..., :k, :]
    rng = np.random.default_rng(7)
    terms = []
    for value in (u * u, s, vh * vh):
        weights = rng.standard_normal(value.shape)
        if isinstance(value, torch.Tensor):
            weights = to_torch(weights, dtype=value.dtype)
        else:
            weights = _tensor(backend, weights.astype(value.dtype))
        terms.append((value * weights).sum())
    return sum(terms)


def _backward(backend, actual, expected, args, refs):
    if isinstance(expected, tuple):
        actual = _svd_projection(backend, actual)
        expected = _svd_projection(backend, expected)
    assert actual.requires_grad and expected.requires_grad
    upstream = np.random.default_rng(0).standard_normal(expected.shape)
    upstream = upstream.astype(expected.detach().numpy().dtype)
    expected.backward(to_torch(upstream))
    actual.backward(backend.xp.asarray(upstream))
    for arg, ref in zip(args, refs, strict=True):
        assert arg.grad is not None and ref.grad is not None
        assert arg.grad.dtype == ref.grad.numpy().dtype
        assert_close_torch(arg.grad, ref.grad)


@pytest.mark.parametrize(
    ("spec", "case", "dtype"), list(_params("forward", typed=True))
)
def test_forward(ops_backend, spec, case, dtype):
    args, refs = _inputs(ops_backend, spec, case, dtype)
    expected = _reference(spec, case, refs)
    _assert_output(ops_backend, _call(spec, case, args), expected)


def _assert_backward(backend, spec, case, dtype, *, order="C", hook=False):
    args, refs = _inputs(backend, spec, case, dtype, grad=True, order=order)
    expected = _reference(spec, case, refs)
    originals = []
    if hook:

        def replace(out):
            out.retain_grad()
            originals.append(out)
            return out * 0.7

        args[spec.grad_args[0]].register_activation_hook(replace)
        expected = (
            tuple(v * 0.7 for v in expected)
            if isinstance(expected, tuple)
            else expected * 0.7
        )
    actual = _call(spec, case, args)
    if hook:
        targets = expected if isinstance(expected, tuple) else (expected,)
        assert [out.shape for out in originals] == [ref.shape for ref in targets]
        _assert_output(backend, actual, expected)
    _backward(
        backend,
        actual,
        expected,
        [args[i] for i in spec.grad_args],
        [refs[i] for i in spec.grad_args],
    )
    # Even det, whose derivative happens to use the scaled value, must
    # propagate through the multiplication introduced by the hook.
    for original in originals:
        assert original.grad is not None


@pytest.mark.parametrize(
    ("spec", "case", "dtype"), list(_params("backward", typed=True))
)
def test_backward(ops_backend, spec, case, dtype):
    _assert_backward(ops_backend, spec, case, dtype)


@pytest.mark.parametrize(("spec", "case"), list(_params("fortran")))
def test_backward_fortran_layout(ops_backend, spec, case):
    _assert_backward(ops_backend, spec, case, np.float64, order="F")


@pytest.mark.parametrize(("spec", "case"), list(_params("hook")))
def test_activation_hook_replaces_output(ops_backend, spec, case):
    _assert_backward(ops_backend, spec, case, np.float64, hook=True)


@pytest.mark.parametrize(("spec", "case"), list(_params("numeric")))
def test_backward_finite_differences(ops_backend, spec, case):
    def fn(*variables):
        args = list(case.args)
        for i, var in zip(spec.grad_args, variables, strict=True):
            args[i] = var
        result = _call(spec, case, args)
        return _svd_projection(ops_backend, result) if spec.name == "svd" else result

    check_grad(fn, [case.args[i] for i in spec.grad_args])


# Kernels with a batched fallback in forward and backward, respectively.
_PATCH_FALLBACKS = {
    "im2col": ("im2col", "col2im"),
    "col2im": ("col2im", "im2col"),
    "im2col_transpose_flat": (None, None),
    "col2im_transpose_gather": ("col2im_transpose", "im2col"),
}
_PATCH_DIMENSIONS = ("1d", "2d", "3d")


def _patch_samples(spec, case, count):
    if count == 2:
        return case
    args = list(case.args)
    data = args[0]
    fold = spec.name.startswith("col2im")
    if fold:
        # Column storage has the sample index last: (rows, grid * N).
        data = np.moveaxis(data.reshape(data.shape[0], -1, args[1][0]), -1, 0)
        args[1] = (count, *args[1][1:])
    if "transpose" in spec.name:
        args[-1] = (count, *args[-1][1:])
    if count == 1:
        data = data[:1]
    else:
        extra = np.random.default_rng(59).standard_normal((count - 2, *data.shape[1:]))
        data = np.concatenate((data, extra), axis=0)
    args[0] = np.moveaxis(data, 0, -1).reshape(data.shape[1], -1) if fold else data
    return replace(case, args=tuple(args))


def _limit_patch_batches(monkeypatch, dim, limit):
    from lunarlearn.core.tensor import utils

    attempts = []

    def limit_vectorized(original, kernel):
        def vectorized(data, *args, **kwargs):
            samples = data.shape[0] if kernel == "im2col" else args[0][0]
            attempts.append((kernel, samples))
            if samples > limit:
                raise MemoryError("Simulated allocation failure for patch transform")
            return original(data, *args, **kwargs)

        return vectorized

    for kernel in ("im2col", "col2im", "col2im_transpose"):
        name = f"_{kernel}{dim}d_vectorized"
        monkeypatch.setattr(utils, name, limit_vectorized(getattr(utils, name), kernel))
    return attempts


def _patch_fallback_params():
    for spec, case in _CASES:
        if spec.name not in _PATCH_FALLBACKS:
            continue
        batches = [(2, 1), (3, 2), (4, 1)]
        if case.name in _PATCH_DIMENSIONS:
            batches += [(1, 1), (2, 2)]
        for count, limit in batches:
            resized = _patch_samples(spec, case, count)
            for check, kernel in zip(
                ("forward", "backward"), _PATCH_FALLBACKS[spec.name], strict=True
            ):
                yield pytest.param(
                    spec,
                    resized,
                    check,
                    kernel,
                    count,
                    limit,
                    id=f"{spec.name}-{case.name}-{check}-n{count}-batch{limit}",
                )


@pytest.mark.parametrize(
    ("spec", "case", "check", "kernel", "count", "limit"),
    list(_patch_fallback_params()),
)
def test_patch_fallback(
    ops_backend, monkeypatch, spec, case, check, kernel, count, limit
):
    backward = check == "backward"
    args, refs = _inputs(ops_backend, spec, case, np.float64, grad=backward)
    expected = _patch_reference(spec, refs, case.kwargs)
    shape = args[1] if spec.name.startswith("col2im") else args[0].shape
    if backward:
        actual = _call(spec, case, args)

    attempts = _limit_patch_batches(monkeypatch, len(shape) - 2, limit)
    expected_attempts = []
    if kernel is not None:
        sizes = {
            (1, 1): [1],
            (2, 2): [2],
            (2, 1): [2, 1, 1],
            (3, 2): [3, 2, 1],
            (4, 1): [4, 2, 1, 1, 1, 1],
        }
        groups = case.kwargs.get("groups", 1)
        expected_attempts = [(kernel, n) for n in sizes[count, limit]] * groups

    try:
        if backward:
            _backward(ops_backend, actual, expected, args[:1], refs[:1])
        else:
            _assert_output(ops_backend, _call(spec, case, args), expected)
    finally:
        # Check the failed attempt and all retries even when the values differ.
        if attempts != expected_attempts:
            pytest.fail(
                f"Expected vectorized batch attempts {expected_attempts}, got {attempts}"
            )


@pytest.mark.parametrize("dimension", _PATCH_DIMENSIONS)
def test_im2col_public_fallback_preserves_dtype(ops_backend, monkeypatch, dimension):
    spec = _SPECS["im2col"]
    case = next(case for case in spec.inputs() if case.name == dimension)
    args, refs = _inputs(ops_backend, spec, case, np.float32)
    attempts = _limit_patch_batches(monkeypatch, args[0].ndim - 2, 1)
    actual = _call(spec, case, args)
    assert attempts == [("im2col", n) for n in (2, 1, 1)] * case.kwargs["groups"]
    assert actual.dtype == args[0].dtype
    _assert_output(ops_backend, actual, _patch_reference(spec, refs, case.kwargs))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("name", ["col2im", "col2im_transpose_gather"])
@pytest.mark.parametrize("dimension", _PATCH_DIMENSIONS)
def test_folding_fallback_preserves_dtype_and_device(lunar, monkeypatch, device, name, dimension):
    from lunarlearn.core.backend import backend
    from lunarlearn.core.tensor import utils

    spec = _SPECS[name]
    case = next(case for case in spec.inputs() if case.name == dimension)
    values, *args = case.args
    values = values.astype(np.float32)
    cols = backend.to_device(values, device)
    kernel = _PATCH_FALLBACKS[name][0]
    options = dict(case.kwargs, groups=1)
    attempts = _limit_patch_batches(monkeypatch, len(args[0]) - 2, 1)

    actual = getattr(utils, kernel)(cols, *args, **options)

    assert attempts == [(kernel, n) for n in (2, 1, 1)]
    assert backend.device_of(actual) == device
    assert actual.dtype == np.float32
    assert_close_torch(actual, _patch_reference(spec, [to_torch(values), *args], options))


@pytest.mark.parametrize("name", ["im2col", "col2im", "col2im_transpose"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_patch_fallback_keeps_float16(ops_backend, monkeypatch, name, dim):
    # The operations cast their result, which would hide a retry that returns the master dtype.
    from lunarlearn.core.tensor import utils

    spec = _SPECS["col2im_transpose_gather" if name == "col2im_transpose" else name]
    case = ((3, 4, 2)[:dim], (2,) * dim, 1, 1, 1)
    shape, args, options, _ = _patch_call(name, case, 9)
    values = _small_integers(shape, 8)
    attempts = _limit_patch_batches(monkeypatch, dim, 4)
    out = getattr(utils, name)(ops_backend.xp.asarray(values.astype("float16")), *args, **options)
    assert attempts == [(name, samples) for samples in (9, 5, 3, 3, 3)]
    assert out.dtype == "float16"
    assert_close_torch(out, _patch_reference(spec, [to_torch(values), *args], options), rtol=0, atol=0)


@pytest.mark.parametrize("error,expected", [(ValueError, [3]), (MemoryError, [3, 2, 1])])
def test_patch_fallback_propagates_first_error(ops_backend, monkeypatch, error, expected):
    from lunarlearn.core.tensor import utils

    attempts = []
    errors = []

    def fail(data, *args):
        attempts.append(data.shape[0])
        errors.append(error(f"Failed on batch {data.shape[0]}"))
        raise errors[-1]

    monkeypatch.setattr(utils, "_im2col1d_vectorized", fail)
    with pytest.raises(error) as caught:
        utils.im2col(ops_backend.xp.zeros((3, 1, 4)), 2, 1)
    assert caught.value is errors[0]
    assert attempts == expected


@pytest.mark.gpu
def test_im2col_retries_under_cupy_memory_limit(gpu, monkeypatch):
    from lunarlearn.core.tensor import utils

    values = np.arange(16 * 8 * 64 * 64, dtype=np.float32).reshape(16, 8, 64, 64)
    data = gpu.asarray(values)
    vectorized = utils._im2col2d_vectorized
    attempts = []

    def record(batch, *args):
        attempts.append(batch.shape[0])
        # The kernel itself needs little more than its result, which always fits. Temporary
        # memory of 1 MiB per sample leaves too little for the result of the larger batches.
        scratch = gpu.empty(batch.shape[0] * 1024**2, dtype=gpu.uint8)
        cols = vectorized(batch, *args)
        del scratch
        return cols

    monkeypatch.setattr(utils, "_im2col2d_vectorized", record)
    pool = gpu.get_default_memory_pool()
    previous = pool.get_limit()
    try:
        pool.free_all_blocks()
        pool.set_limit(size=pool.used_bytes() + 30 * 1024**2)
        actual = utils.im2col(data, 3, 1)
    finally:
        pool.set_limit(size=previous)

    assert attempts[0] == 16 and attempts[-1] < 16
    windows = np.lib.stride_tricks.sliding_window_view(values, (3, 3), axis=(2, 3))
    expected = windows.transpose(1, 4, 5, 2, 3, 0).reshape(8 * 3 * 3, -1)
    np.testing.assert_array_equal(actual.get(), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["col2im", "col2im_transpose"])
def test_folding_retries_under_cupy_memory_limit(gpu, monkeypatch, name):
    from lunarlearn.core.tensor import utils

    # Windows of 2 with stride 2 tile the image, so folding only moves the pixels back.
    image, grid = (16, 8, 128, 128), (16, 8, 64, 64)
    values = np.arange(np.prod(image), dtype=np.float32).reshape(image)
    windows = values.reshape(16, 8, 64, 2, 64, 2).transpose(1, 3, 5, 2, 4, 0)
    cols = gpu.asarray(windows.reshape(8 * 2 * 2, -1))
    args = (image, 2, 2) if name == "col2im" else (grid, 2, 2, image)
    vectorized = getattr(utils, f"_{name}2d_vectorized")
    attempts = []

    def record(data, shape, *rest):
        attempts.append(shape[0])
        return vectorized(data, shape, *rest)

    monkeypatch.setattr(utils, f"_{name}2d_vectorized", record)
    pool = gpu.get_default_memory_pool()
    previous = pool.get_limit()
    try:
        pool.free_all_blocks()
        # The sum and the rearranged result take 8 MiB each. A retry adds its smaller
        # arrays to one full result, so it fits if every batch frees them.
        pool.set_limit(size=pool.total_bytes() + 12 * 1024**2)
        actual = getattr(utils, name)(cols, *args)
    finally:
        pool.set_limit(size=previous)

    assert attempts[0] == 16 and attempts[-1] < 16
    np.testing.assert_array_equal(actual.get(), values)


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (2,),
        (2, 2, 2),
        (2, 1, 2, 2),
    ],
)
def test_trace_rejects_non_matrix(ops_backend, shape):
    from lunarlearn.core.tensor import ops

    x = np.ones(shape)
    with pytest.raises(RuntimeError):
        torch.trace(to_torch(x))
    with pytest.raises(ValueError):
        ops.trace(_tensor(ops_backend, x))


@pytest.mark.parametrize(
    ("dtype", "value"), [(np.int32, 2**30), (np.uint8, 128), (np.bool_, True)]
)
def test_trace_integral(ops_backend, dtype, value):
    from lunarlearn.core.tensor import ops

    # Both integer sums exceed the input range. Off-diagonal ones must not count.
    x = np.array([[value, 1, 0], [0, 0, 1], [1, 0, value]], dtype=dtype)
    ref = to_torch(x)
    expected = ref.diagonal().sum() if dtype == np.bool_ else torch.trace(ref)
    actual = ops.trace(_tensor(ops_backend, x))
    assert actual.dtype == np.int64
    assert_close_torch(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("a_dtype", "b_dtype"),
    [
        (np.int64, np.int64),
        (np.int32, np.int64),
        (np.uint8, np.uint8),
        (np.bool_, np.bool_),
        (np.bool_, np.int32),
        (np.int32, np.bool_),
    ],
)
def test_solve_rejects_integral_inputs(ops_backend, a_dtype, b_dtype):
    from lunarlearn.core.tensor import ops

    # The matrix stays nonsingular even when converted to bool.
    a = np.array([[2, 1], [0, 3]], dtype=a_dtype)
    b = np.array([1, 2], dtype=b_dtype)
    left, right = to_torch(a), to_torch(b)
    common = torch.result_type(left, right)
    with pytest.raises(RuntimeError):
        torch.linalg.solve(left.to(common), right.to(common))
    with pytest.raises(TypeError) as error:
        ops.solve(_tensor(ops_backend, a), _tensor(ops_backend, b))
    assert a.dtype.name in str(error.value)
    assert b.dtype.name in str(error.value)


@pytest.mark.parametrize("float_arg", [0, 1], ids=["matrix", "rhs"])
def test_solve_mixed_types(ops_backend, float_arg):
    from lunarlearn.core.tensor import ops

    values = [
        np.array([[2, 1], [1, 3]], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
    ]
    values[float_arg] = values[float_arg].astype(np.float32) + 0.25
    args = [_tensor(ops_backend, v, grad=i == float_arg) for i, v in enumerate(values)]
    refs = [to_torch(v, requires_grad=i == float_arg) for i, v in enumerate(values)]
    # PyTorch requires matching solve inputs. Apply its promotion rule first.
    common = torch.result_type(*refs)
    expected = torch.linalg.solve(*(ref.to(common) for ref in refs))
    actual = ops.solve(*args)
    _assert_output(ops_backend, actual, expected)
    _backward(ops_backend, actual, expected, [args[float_arg]], [refs[float_arg]])


@pytest.mark.parametrize("name", ["im2col", "col2im"])
@pytest.mark.parametrize(
    ("spatial", "kernel", "dilation"),
    [
        pytest.param((6,), 3, 3, id="1d"),
        pytest.param((6, 6), 7, 1, id="2d-both"),
        pytest.param((6, 8), 3, 3, id="2d-height"),
        pytest.param((8, 6), 3, 3, id="2d-width"),
        pytest.param((6, 8, 9), 3, (3, 2, 1), id="3d-depth"),
        pytest.param((8, 4, 9), 3, (3, 2, 1), id="3d-height"),
        pytest.param((8, 9, 2), 3, (3, 2, 1), id="3d-width"),
    ],
)
def test_rejects_oversized_patch(ops_backend, name, spatial, kernel, dilation):
    from lunarlearn.core.tensor import ops

    dim = len(spatial)
    image = (1, 1, *spatial)
    # Both transforms require a valid convolution grid. PyTorch fold is 2D only.
    conv = getattr(F, f"conv{dim}d")
    with pytest.raises(RuntimeError):
        conv(torch.ones(image), torch.ones((1, 1) + (kernel,) * dim), dilation=dilation)
    # Supply a nonempty column so col2im cannot silently return an all-zero image.
    if name == "im2col":
        args = (_tensor(ops_backend, np.ones(image)), kernel, 1)
    else:
        args = (_tensor(ops_backend, np.ones((kernel**dim, 1))), image, kernel, 1)
    with pytest.raises(ValueError) as error:
        getattr(ops, name)(*args, dilation=dilation)
    effective = np.broadcast_to(dilation, dim) * (kernel - 1) + 1
    sizes = {int(number) for number in re.findall(r"\b\d+\b", str(error.value))}
    assert {*effective, *spatial} <= sizes


@pytest.mark.parametrize("name", ["im2col", "col2im"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dilation", [1, 3])
def test_patch_fits_exactly(ops_backend, name, dim, dilation):
    from lunarlearn.core.tensor import ops

    kernel = 3
    image = (2, 1) + (dilation * (kernel - 1) + 1,) * dim
    # One column per sample, including when dilation leaves gaps in the image.
    shape = image if name == "im2col" else (kernel**dim, image[0])
    x = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    params = (kernel, 1) if name == "im2col" else (image, kernel, 1)
    expected = _patch_reference(
        _SPECS[name], [to_torch(x), *params], {"dilation": dilation}
    )
    actual = getattr(ops, name)(_tensor(ops_backend, x), *params, dilation=dilation)
    _assert_output(ops_backend, actual, expected)


# Window grids that the registry does not reach: remainders, gaps between windows,
# four groups and windows as large as the image.
# name: (spatial, kernel, stride, dilation, groups, samples)
_WINDOW_EDGES = {
    "1d-remainder": ((8,), (3,), 2, 1, 1, 1),
    "1d-gaps": ((13,), (2,), 5, 1, 2, 3),
    "1d-full": ((5,), (5,), 1, 1, 4, 2),
    "1d-dilated-full": ((5,), (3,), 4, 2, 1, 1),
    "2d-remainder": ((8, 9), (3, 2), (2, 4), (1, 1), 1, 3),
    "2d-dilated-gaps": ((10, 12), (2, 3), (5, 6), (3, 2), 4, 2),
    "2d-mixed": ((7, 6), (1, 3), (3, 1), (1, 2), 1, 2),
    "2d-full": ((3, 4), (3, 4), (1, 1), (1, 1), 2, 1),
    "2d-pixel": ((1, 1), (1, 1), (3, 2), (2, 1), 4, 2),
    "3d-remainder": ((4, 6, 5), (2, 3, 1), (3, 2, 3), (1, 1, 1), 1, 2),
    "3d-dilated-gaps": ((5, 8, 8), (2, 2, 3), (3, 4, 4), (2, 2, 3), 4, 1),
    "3d-full": ((2, 3, 4), (2, 3, 4), (1, 1, 1), (1, 1, 1), 2, 3),
}

# The output shape is free, so the crop may discard every position of a kernel offset.
# name: (grid, kernel, stride, dilation, padding, output, groups, samples)
_CROPPED_WINDOWS = {
    "1d-offsets-outside": ((4,), (3,), (1,), (5,), (5,), (4,), 1, 3),
    "1d-right-crop": ((4,), (2,), (3,), (1,), (1,), (5,), 2, 1),
    "1d-uncovered-end": ((2,), (2,), (5,), (1,), (0,), (12,), 4, 2),
    "2d-padding-over-stride": ((3, 2), (2, 3), (3, 4), (2, 1), (4, 0), (4, 9), 2, 1),
    "2d-offsets-outside": ((1, 1), (3, 3), (1, 1), (1, 1), (1, 0), (1, 2), 1, 2),
    "2d-dilated-width": ((2, 3), (2, 3), (1, 2), (1, 3), (0, 2), (3, 8), 1, 2),
    "3d-crop": ((2, 1, 3), (2, 3, 2), (3, 1, 2), (2, 2, 3), (1, 2, 1), (4, 1, 6), 4, 2),
}


def _cropped_fold(cols, shape, kernel, stride, output_shape, *, dilation, padding):
    """Transposed convolution with one unit filter per row, cropped to any output shape."""
    rows, dim = cols.shape[0], len(kernel)
    filters = torch.eye(rows, dtype=cols.dtype).reshape(rows, -1, *kernel)
    # (rows, grid * N) -> (N, rows, *grid)
    x = cols.reshape(rows, *shape[2:], shape[0]).movedim(-1, 0)
    full = getattr(F, f"conv_transpose{dim}d")(x, filters, stride=stride, dilation=dilation)
    widths = []
    for axis in reversed(range(dim)):  # F.pad starts from the last axis, negative widths crop
        p = padding[axis]
        widths += [-p, output_shape[axis + 2] + p - full.shape[axis + 2]]
    return F.pad(full, widths)


def _check_patches(backend, monkeypatch, name, shape, args, options, groups, batched, reference):
    from lunarlearn.core.tensor import ops

    dtype = np.float64 if backend.get_device() == "cpu" else np.float32
    values = np.random.default_rng(71).standard_normal(shape).astype(dtype)
    x = _tensor(backend, values, grad=True)
    ref = to_torch(values, requires_grad=True)
    if batched:
        _limit_patch_batches(monkeypatch, len(args[0]) if name == "im2col" else len(args[0]) - 2, 1)
    expected = reference(ref)
    actual = getattr(ops, name)(x, *args, groups=groups, **options)
    _assert_output(backend, actual, expected)
    _backward(backend, actual, expected, [x], [ref])


@pytest.mark.parametrize("batched", [False, True], ids=["whole", "batched"])
@pytest.mark.parametrize("case", _WINDOW_EDGES.values(), ids=_WINDOW_EDGES)
@pytest.mark.parametrize("name", ["im2col", "col2im"])
def test_window_edges(ops_backend, monkeypatch, name, case, batched):
    spatial, kernel, stride, dilation, groups, samples = case
    image = (samples, 4, *spatial)
    grid = _window_grid(spatial, kernel, stride, dilation)
    shape, args = image, (kernel, stride)
    if name == "col2im":
        shape = (4 * int(np.prod(kernel)), int(np.prod(grid)) * samples)
        args = (image, *args)
    options = {"dilation": dilation}
    _check_patches(
        ops_backend, monkeypatch, name, shape, args, options, groups, batched,
        lambda x: _patch_reference(_SPECS[name], [x, *args], options),
    )


@pytest.mark.parametrize("batched", [False, True], ids=["whole", "batched"])
@pytest.mark.parametrize("case", _CROPPED_WINDOWS.values(), ids=_CROPPED_WINDOWS)
def test_cropped_windows(ops_backend, monkeypatch, case, batched):
    grid, kernel, stride, dilation, padding, output, groups, samples = case
    shape = (4 * int(np.prod(kernel)), int(np.prod(grid)) * samples)
    args = ((samples, 4, *grid), kernel, stride, (samples, 4, *output))
    options = {"dilation": dilation, "padding": padding}
    _check_patches(
        ops_backend, monkeypatch, "col2im_transpose_gather", shape, args, options, groups, batched,
        lambda x: _cropped_fold(x, *args, **options),
    )


# Whole batches are rearranged at once, on the CPU in blocks of 8 samples. The cases have
# different sizes, strides and dilations on every axis, so swapped axes change the result.
# name: (spatial, kernel, stride, dilation, groups)
_SAMPLE_BLOCKS = {
    "1d-pooling": ((10,), (2,), 2, 1, 1),
    "1d-overlap": ((7,), (3,), 1, 1, 2),
    "1d-dilated": ((11,), (3,), 2, 3, 1),
    "2d-pooling": ((6, 8), (2, 2), (2, 2), (1, 1), 1),
    "2d-overlap": ((5, 7), (3, 3), (1, 1), (1, 1), 1),
    "2d-dilated": ((8, 9), (3, 2), (1, 2), (2, 3), 2),
    "3d-pooling": ((4, 6, 2), (2, 2, 2), (2, 2, 2), (1, 1, 1), 1),
    "3d-overlap": ((3, 4, 5), (3, 3, 3), (1, 1, 1), (1, 1, 1), 2),
    "3d-dilated": ((5, 4, 6), (3, 2, 2), (1, 2, 1), (2, 1, 3), 1),
}


def _patch_call(name, case, samples):
    """Input shape, positional arguments and options of one patch transform."""
    spatial, kernel, stride, dilation, groups = case
    image = (samples, 4, *spatial)
    options = {"dilation": dilation}
    if name == "im2col":
        return image, (kernel, stride), options, groups
    padding = int(kernel[0] > 2) if name.startswith("col2im_transpose") else 0
    grid = _window_grid(spatial, kernel, stride, dilation, padding)
    shape = (4 * int(np.prod(kernel)), int(np.prod(grid)) * samples)
    if name == "col2im":
        return shape, (image, kernel, stride), options, groups
    options["padding"] = padding
    return shape, ((samples, 4, *grid), kernel, stride, image), options, groups


def _small_integers(shape, seed, dtype=np.float64):
    # Sums of a few small integers are exact in every dtype, also in float16.
    return np.random.default_rng(seed).integers(-9, 10, size=shape).astype(dtype)


@pytest.mark.parametrize("samples", [1, 7, 8, 9, 20])
@pytest.mark.parametrize("case", _SAMPLE_BLOCKS.values(), ids=_SAMPLE_BLOCKS)
@pytest.mark.parametrize("name", ["im2col", "col2im", "col2im_transpose_gather"])
def test_windows_of_sample_blocks(ops_backend, name, case, samples):
    from lunarlearn.core.tensor import ops

    shape, args, options, groups = _patch_call(name, case, samples)
    values = _small_integers(shape, 5)
    ref = to_torch(values, requires_grad=True)
    expected = _patch_reference(_SPECS[name], [ref, *args], options)
    upstream = _small_integers(expected.shape, 6)
    expected.backward(to_torch(upstream))
    for dtype in ("float16", "float32", "float64"):
        x = _tensor(ops_backend, values.astype(dtype), grad=True)
        actual = getattr(ops, name)(x, *args, groups=groups, **options)
        actual.backward(ops_backend.xp.asarray(upstream.astype(dtype)))
        assert actual.dtype == x.grad.dtype == dtype
        assert_close_torch(actual, expected, rtol=0, atol=0)
        assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


def _with_layout(xp, values, layout):
    """The same values with the axes stored in another order."""
    if layout == "C":
        return xp.array(values, order="C")
    if layout == "F":
        return xp.array(values, order="F")
    if layout == "first-axis-last":  # e.g. images stored as (C, *spatial, N)
        return xp.moveaxis(xp.array(np.moveaxis(values, 0, -1), order="C"), -1, 0)
    # An unused element between neighbors, so no axis is contiguous.
    return xp.repeat(xp.asarray(values), 2, axis=-1)[..., ::2]


@pytest.mark.parametrize("layout", ["C", "F", "first-axis-last", "gaps"])
@pytest.mark.parametrize("samples", [1, 9])
@pytest.mark.parametrize("kernel", [1, 2])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", ["im2col", "col2im", "col2im_transpose"])
def test_patch_array_layouts(ops_backend, name, dim, groups, kernel, samples, layout):
    # The operations may copy their result, which would hide its memory layout.
    from lunarlearn.core.tensor import utils

    xp = ops_backend.xp
    spec = _SPECS["col2im_transpose_gather" if name == "col2im_transpose" else name]
    case = ((3, 4, 2)[:dim], (kernel,) * dim, 1, 1, groups)
    shape, args, options, _ = _patch_call(name, case, samples)
    values = _small_integers(shape, 7)
    expected = _patch_reference(spec, [to_torch(values), *args], options)
    for dtype in ("float16", "float32"):
        x = _with_layout(xp, values.astype(dtype), layout)
        out = getattr(utils, name)(x, *args, groups=groups, **options)
        assert out.dtype == dtype
        assert out.flags.c_contiguous
        assert not xp.may_share_memory(out, x)
        assert_close_torch(out, expected, rtol=0, atol=0)
        assert_close_torch(x, values, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("name", ["im2col", "col2im", "im2col_transpose", "col2im_transpose"])
def test_patch_arrays_keep_their_dtype(ops_backend, name, dim, groups, dtype):
    # The operations cast their result, which would hide a sum left in the master dtype.
    from lunarlearn.core.tensor import utils

    image = (2, 2) + (3,) * dim
    shape = (2 * 2**dim, 2 * 2**dim) if name.startswith("col2im") else image
    grid = (2, 2) + (2,) * dim
    args = {
        "im2col": (2, 1),
        "col2im": (image, 2, 1),
        "im2col_transpose": (2, 1, grid),
        "col2im_transpose": (grid, 2, 1, image),
    }[name]
    out = getattr(utils, name)(ops_backend.xp.ones(shape, dtype=dtype), *args, groups=groups)
    assert out.dtype == dtype


@pytest.mark.parametrize(
    "name", ["im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather"]
)
@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(np.int64(2), id="numpy"),
        pytest.param(0, id="zero"),
        pytest.param(np.int64(0), id="numpy-zero"),
    ],
)
def test_patch_groups(ops_backend, name, groups):
    from lunarlearn.core.tensor import ops

    spec = _SPECS[name]
    case = next(case for case in spec.inputs() if case.name == "2d")
    args, refs = _inputs(ops_backend, spec, case, np.float64)
    kwargs = dict(case.kwargs, groups=groups)
    op = getattr(ops, name)
    if groups == 0:
        with pytest.raises(ValueError, match="groups"):
            op(*args, **kwargs)
        return
    expected = _reference(spec, case, refs)
    _assert_output(ops_backend, op(*args, **kwargs), expected)


@pytest.mark.parametrize("name", ["im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather"])
def test_patch_bool_groups(ops_backend, name):
    from lunarlearn.core.tensor import ops

    spec = _SPECS[name]
    case = next(case for case in spec.inputs() if case.name == "2d")
    args, _ = _inputs(ops_backend, spec, case, np.float64)
    with pytest.raises(ValueError, match="groups"):
        getattr(ops, name)(*args, **dict(case.kwargs, groups=True))


@pytest.mark.parametrize("name", ["im2col", "col2im", "col2im_transpose_gather"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("argument", ["kernel", "stride"])
def test_numpy_integer_window(ops_backend, name, dim, argument):
    from lunarlearn.core.tensor import ops

    # A kernel and stride of two tile each spatial axis with two windows.
    image = (2, 1) + (4,) * dim
    grid = (2, 1) + (2,) * dim
    values = np.arange(np.prod(image), dtype=np.float64)
    x = values.reshape(image if name == "im2col" else (2**dim, -1))

    def params(kernel, stride):
        if name == "im2col":
            return kernel, stride
        if name == "col2im":
            return image, kernel, stride
        return grid, kernel, stride, image

    expected = _patch_reference(_SPECS[name], [to_torch(x), *params(2, 2)], {})
    # Keep one argument a Python int so its validation cannot mask the other.
    kernel = np.int64(2) if argument == "kernel" else 2
    stride = np.int64(2) if argument == "stride" else 2
    actual = getattr(ops, name)(_tensor(ops_backend, x), *params(kernel, stride))
    _assert_output(ops_backend, actual, expected)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("image", [(2, 2), (2, 4), (4, 2)])
def test_avg_pool2d_rejects_oversized_window(ops_backend, image, stride, padding):
    from lunarlearn.core.tensor import ops

    # In the rectangular images the window exceeds just one spatial axis.
    x = np.ones((2, 1, *image))
    padded = [size + 2 * padding for size in image]
    kernel = min(padded) + 1
    with pytest.raises(RuntimeError):
        F.avg_pool2d(to_torch(x), kernel, stride, padding)
    # A failed reshape at stride two also raises ValueError. Check that the
    # message identifies the incompatible window and padded image sizes.
    with pytest.raises(ValueError) as error:
        ops.avg_pool2d(_tensor(ops_backend, x), kernel, stride, padding)
    # Match whole numbers, since the digit in "avg_pool2d" is not a size.
    sizes = {int(number) for number in re.findall(r"\b\d+\b", str(error.value))}
    assert {kernel, *padded} <= sizes


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            id=case.name,
        )
        for case in _SPECS["svd"].inputs()
    ],
)
def test_svd_singular_values(ops_backend, case):
    # Isolate dS from the two singular-vector derivatives.
    spec = _SPECS["svd"]
    args, refs = _inputs(ops_backend, spec, case, np.float64, grad=True)
    _backward(
        ops_backend,
        _call(spec, case, args)[1],
        _reference(spec, case, refs)[1],
        args,
        refs,
    )
    check_grad(lambda a: _call(spec, case, [a])[1], case.args)


def test_svd_retained_outputs(ops_backend):
    spec = _SPECS["svd"]
    case = spec.inputs()[0]
    args, refs = _inputs(ops_backend, spec, case, np.float64, grad=True)
    u, s, vh = _call(spec, case, args)
    s.retain_grad()
    # Zero vector sensitivities isolate any double counting of retained dS.
    loss = (u.sum() + vh.sum()) * 0 + s.sum()
    _backward(ops_backend, loss, _reference(spec, case, refs)[1].sum(), args, refs)


# ops.py exposes the column transforms, not standalone convolutions or
# max pooling. Exercise their composition without importing the layer classes.
def _channels_first(cols, n, spatial):
    return cols.reshape(cols.shape[0], *spatial, n).transpose(
        -1, 0, *range(1, len(spatial) + 1)
    )


def _convolution(case, transpose):
    from lunarlearn.core.tensor import ops

    grid, kernel, stride, image = case.args
    dim = grid.ndim - 2
    options = case.kwargs
    groups = options.get("groups", 1)
    padding = options.get("padding", 0)
    dilation = options.get("dilation", 1)
    rng = np.random.default_rng(23)
    x = grid if transpose else rng.standard_normal(image)
    # Non-square weights test the orientation of each group's matrix.
    output_channels = 2 * groups
    if transpose:
        weight_shape = (x.shape[1], output_channels // groups)
    else:
        weight_shape = (output_channels, x.shape[1] // groups)
    weight = rng.standard_normal((*weight_shape, *np.atleast_1d(kernel)))
    bias = rng.standard_normal(output_channels)
    output_shape = (image[0], output_channels, *image[2:])
    prefix = "conv_transpose" if transpose else "conv"
    torch_op = getattr(F, f"{prefix}{dim}d")

    def reference(x, w, b):
        if transpose:
            extra = _output_padding(
                grid.shape[2:], image[2:], kernel, stride, dilation, padding
            )
            return torch_op(x, w, b, stride=stride, output_padding=extra, **options)
        return torch_op(x, w, b, stride=stride, **options)

    def apply(x, w, b):
        if transpose:
            cols = ops.im2col_transpose_flat(x, kernel, stride, output_shape, **options)
        else:
            widths = ((0, 0), (0, 0)) + tuple(
                (p, p) for p in np.broadcast_to(padding, dim)
            )
            cols = ops.im2col(ops.pad(x, widths), kernel, stride, dilation, groups)
        # Each group multiplies its own rows. For the transpose, expand each
        # input location into a weighted patch before summing overlaps.
        products = []
        for weights, block in zip(
            ops.split(w, groups), ops.split(cols, groups), strict=True
        ):
            matrix = weights.reshape(weights.shape[0], -1)
            products.append(ops.matmul(matrix.T if transpose else matrix, block))
        result = ops.concatenate(products)
        if transpose:
            out = ops.col2im_transpose_gather(
                result, x.shape, kernel, stride, output_shape, **options
            )
        else:
            out = _channels_first(result, x.shape[0], grid.shape[2:])
        return out + b.reshape(1, output_channels, *([1] * dim))

    return apply, reference, (x, weight, bias)


def _pooling(case, maximum):
    from lunarlearn.core.tensor import ops

    x, kernel, stride = case.args
    n, channels, *spatial = x.shape
    dim = len(spatial)
    padding = tuple(int(k) // 2 for k in np.atleast_1d(kernel))
    dilation = case.kwargs.get("dilation", 1) if maximum else 1
    size = _window_grid(spatial, kernel, stride, dilation, padding)
    prefix = "max_pool" if maximum else "avg_pool"
    torch_op = getattr(F, f"{prefix}{dim}d")

    def reference(x):
        if maximum:
            return torch_op(x, kernel, stride, padding, dilation=dilation)
        return torch_op(x, kernel, stride, padding, count_include_pad=True)

    def apply(x):
        widths = ((0, 0), (0, 0)) + tuple((p, p) for p in padding)
        padded = ops.pad(x, widths, constant_values=-np.inf if maximum else 0)
        cols = ops.im2col(padded, kernel, stride, dilation)
        windows = cols.reshape(channels, int(np.prod(kernel)), -1)
        if maximum:
            # F.max_pool selects the first maximum, including for ties.
            index = ops.unsqueeze(ops.argmax(windows, axis=1), 1)
            result = ops.squeeze(ops.gather(windows, 1, index), axis=1)
        else:
            result = ops.mean(windows, axis=1)
        return _channels_first(result, n, size)

    return apply, reference, (x,)


def _compositions():
    for spec, case in _CASES:
        if spec.name == "im2col_transpose_flat":
            names = (
                ("conv_transpose",)
                if case.name.startswith("output-padding")
                else ("conv", "conv_transpose")
            )
        elif spec.name == "im2col":
            names = ("avg_pool", "max_pool")
        else:
            continue
        for name in names:
            for check in ("forward", "backward", "numeric"):
                # The max is nonsmooth at ties. PyTorch defines the subgradient.
                if name == "max_pool" and case.name == "ties" and check == "numeric":
                    continue
                yield pytest.param(
                    name,
                    case,
                    check,
                    id=f"{check}-{name}-{case.name}",
                )


@pytest.mark.parametrize(("name", "case", "check"), list(_compositions()))
def test_window_composition(ops_backend, name, case, check):
    if name.startswith("conv"):
        apply, reference, values = _convolution(case, name == "conv_transpose")
    else:
        apply, reference, values = _pooling(case, name == "max_pool")
    if check == "numeric":
        check_grad(apply, values)
        return
    args = [_tensor(ops_backend, v, grad=True) for v in values]
    refs = [to_torch(v, requires_grad=True) for v in values]
    expected = reference(*refs)
    actual = apply(*args)
    if check == "forward":
        _assert_output(ops_backend, actual, expected)
    else:
        _backward(ops_backend, actual, expected, args, refs)
