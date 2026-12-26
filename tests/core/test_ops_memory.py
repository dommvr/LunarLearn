"""Memory ownership of tensors and operation results (Z-166, D-138).

A result never shares memory with an operand or with an array owned by the user.
Changing a weight in place therefore leaves earlier results and `y.data` alone.
"""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, to_torch

_SPECS = {spec.name: spec for spec in OPS}


@pytest.fixture(
    params=[
        "cpu-float64",
        "cpu-float32",
        pytest.param("gpu-float32", marks=pytest.mark.gpu),
        pytest.param("gpu-amp", marks=pytest.mark.gpu),
    ]
)
def precision(request, lunar, monkeypatch):
    """Select the device and default dtype. Yield the dtypes of the operands to test."""
    from lunarlearn.amp import amp

    device, name = request.param.split("-")
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32" if name == "amp" else name)
    if name != "amp":
        yield (np.dtype(name),)
        return
    lunar.set_mixed_precision(True)
    with amp.autocast():
        # AMP casts one of these operands and passes the other one straight to the kernel.
        yield np.dtype("float32"), np.dtype("float16")


def _overlap(a, b):
    """Whether two arrays use the same memory. Separate allocations never have overlapping bounds."""
    from lunarlearn.core.backend import backend

    if a is b:
        return True
    if backend.device_of(a) != backend.device_of(b):
        return False
    # cupy.shares_memory reports every pair of scalars as shared, so compare the bounds.
    return bool(backend.get_array_module(a).may_share_memory(a, b))


def _flat(values):
    """List the tensors in a possibly nested argument or result."""
    if isinstance(values, (tuple, list)):
        return [tensor for value in values for tensor in _flat(value)]
    return [values] if hasattr(values, "requires_grad") else []


def _operands(lunar, args, dtype, grad_args=()):
    """Copy the arrays of a registry case into tensors of the given floating dtype."""

    def convert(value, grad):
        if isinstance(value, (tuple, list)):
            return type(value)(convert(item, grad) for item in value)
        if not isinstance(value, np.ndarray):
            return value
        kept = dtype if value.dtype.kind == "f" else value.dtype
        return lunar.Tensor(value, dtype=kept, requires_grad=grad)

    return [convert(value, i in grad_args) for i, value in enumerate(args)]


def _assert_independent(lunar, call, args, *, may_return_input=False):
    """Run forward and backward, checking that no array of an operand or result is shared or changed."""
    operands = _flat(args)
    before = [t.numpy().copy() for t in operands]
    results = _flat(call(*args))
    assert results
    for i, out in enumerate(results):
        assert out.dtype == out.data.dtype
        if may_return_input and any(out is t for t in operands):
            continue
        for other in (*operands, *results[:i]):
            assert not _overlap(out.data, other.data)

    values = [out.numpy().copy() for out in results]
    for out in results:
        if out.requires_grad:
            xp = lunar.backend.backend.get_array_module(out.data)
            out.backward(xp.ones_like(out.data), retain_graph=True)
    # Backward rules may keep the result's array. They must only read it.
    for tensor, value in zip((*operands, *results), (*before, *values), strict=True):
        np.testing.assert_array_equal(tensor.numpy(), value)


@pytest.mark.parametrize("name", _SPECS)
def test_result_does_not_share_memory(lunar, precision, name):
    spec = _SPECS[name]
    for case in spec.inputs():
        for dtype in precision:
            args = _operands(lunar, case.args, dtype, spec.grad_args)
            _assert_independent(
                lunar,
                lambda *args, case=case: getattr(lunar.ops, name)(*args, **case.kwargs),
                args,
                # Documented: without active dropout the input itself is returned.
                may_return_input=name == "dropout",
            )


# Arguments for which an operation keeps every value in place, so an array library
# could return a view of the input or the input itself.
_IDENTITIES = {
    "slice": lambda ops, x: x[...],
    "slice_range": lambda ops, x: x[1:],
    "reshape": lambda ops, x: x.reshape(x.shape),
    "transpose": lambda ops, x: x.transpose(0, 1),
    "transpose_swap": lambda ops, x: x.T,
    "squeeze": lambda ops, x: ops.squeeze(x),
    "expand": lambda ops, x: x.expand(x.shape),
    "split": lambda ops, x: ops.split(x, 1),
    "flip": lambda ops, x: ops.flip(x, axis=()),
    "clip": lambda ops, x: ops.clip(x, -100, 100),
    "sum": lambda ops, x: x.sum(axis=()),
    "mean": lambda ops, x: x.mean(axis=()),
    "max": lambda ops, x: x.max(axis=()),
    "concatenate": lambda ops, x: ops.concatenate([x]),
    "stack": lambda ops, x: ops.stack([x]),
    "repeat": lambda ops, x: ops.repeat(x, 1, axis=0),
    "tile": lambda ops, x: ops.tile(x, (1, 1)),
    "tile_empty": lambda ops, x: ops.tile(x, ()),
    "pad": lambda ops, x: ops.pad(x, 0),
    "pad_edge": lambda ops, x: ops.pad(x, 0, mode="edge"),
    "roll": lambda ops, x: ops.roll(x, 0),
    "roll_axis": lambda ops, x: ops.roll(x, 0, axis=0),
    "tril": lambda ops, x: ops.tril(x, k=10),
    "where": lambda ops, x: ops.where(np.array(True), x, x),
    "einsum": lambda ops, x: ops.einsum("ij->ij", x),
    "einsum_transpose": lambda ops, x: ops.einsum("ij->ji", x),
    "einsum_diagonal": lambda ops, x: ops.einsum("ii->i", x),
    "relu": lambda ops, x: ops.relu(x),
    "abs": lambda ops, x: abs(x),
}


@pytest.mark.parametrize("operation", _IDENTITIES.values(), ids=_IDENTITIES)
def test_identity_does_not_share_memory(lunar, precision, operation):
    for dtype in precision:
        x = lunar.Tensor(np.arange(1, 10).reshape(3, 3), dtype=dtype, requires_grad=True)
        _assert_independent(lunar, lambda x: operation(lunar.ops, x), [x])


# Here the values stay in place only for some shapes. The operand has such a shape from the
# start: a reshape inside the operation would copy it and hide a view of the operand.
_SHAPED_IDENTITIES = {
    "flatten": ((3,), lambda ops, x: x.flatten()),
    "min_single": ((3, 1), lambda ops, x: x.min(axis=1)),
    "im2col": ((1, 3, 3), lambda ops, x: ops.im2col(x, 1, 1)),
    "im2col_transpose_flat": ((1, 3, 3), lambda ops, x: ops.im2col_transpose_flat(x, 1, 1, (1, 3, 3))),
    "upsample": ((1, 1, 3, 3), lambda ops, x: ops.upsample(x, 1, mode="nearest")),
    "upsample_bilinear": ((1, 1, 3, 3), lambda ops, x: ops.upsample(x, 1)),
}


@pytest.mark.parametrize(("shape", "operation"), _SHAPED_IDENTITIES.values(), ids=_SHAPED_IDENTITIES)
def test_identity_of_a_special_shape_does_not_share_memory(lunar, precision, shape, operation):
    for dtype in precision:
        x = lunar.Tensor(np.arange(1, 1 + np.prod(shape)).reshape(shape), dtype=dtype, requires_grad=True)
        _assert_independent(lunar, lambda x: operation(lunar.ops, x), [x])


@pytest.mark.parametrize(
    "name", ["sum", "mean", "max", "min", "cumsum", "exp", "relu", "norm", "softmax", "log_softmax"]
)
def test_scalar_result_does_not_share_memory(lunar, precision, name):
    # softmax needs an axis, so its smallest input is a vector with one element.
    value = [2.0] if "softmax" in name else 2.0
    for dtype in precision:
        x = lunar.Tensor(value, dtype=dtype, requires_grad=True)
        _assert_independent(lunar, getattr(lunar.ops, name), [x])


@pytest.mark.parametrize(
    "op",
    [lambda x: x, lambda x: x[...], lambda x: x[::-1]],
    ids=["input", "view", "reversed"],
)
def test_unary_callback_returning_its_input(lunar, precision, op):
    for dtype in precision:
        x = lunar.Tensor([1.0, 2.0, 3.0], dtype=dtype, requires_grad=True)
        _assert_independent(
            lunar, lambda x: lunar.ops.unary_op(x, op, lambda grad, _: op(grad), "callback"), [x]
        )


@pytest.mark.parametrize("position", [0, 1])
def test_binary_callback_returning_its_input(lunar, precision, position):
    for dtype in precision:
        a, b = (lunar.Tensor([v, 2.0], dtype=dtype, requires_grad=True) for v in (1.0, 3.0))

        def call(a, b):
            return lunar.ops.elementwise_op(
                a, b, lambda *data: data[position], lambda grad, *data: (grad, 0 * grad), "callback"
            )

        _assert_independent(lunar, call, [a, b])


def test_callback_returning_a_captured_array(lunar, precision):
    xp = lunar.backend.backend.xp
    for dtype in precision:
        table = xp.asarray([4.0, 5.0], dtype=dtype)
        x = lunar.Tensor([1.0, 2.0], dtype=dtype)
        out = lunar.ops.unary_op(x, lambda data, table=table: table, None, "lookup")
        assert not _overlap(out.data, table)


# ======================================================
# Copies and constructors
# ======================================================
_COPIES = {
    "clone": lambda x: x.clone(),
    "detach": lambda x: x.detach(),
    "astype": lambda x: x.astype(x.dtype),
    "astype_without_copy": lambda x: x.astype(x.dtype, copy=False),
    "astype_float64": lambda x: x.astype("float64"),
    "astype_int": lambda x: x.astype("int32"),
    "to_float16": lambda x: x.to(dtype="float16") if x.dtype != "float16" else x.clone(),
    "constructor": lambda x: type(x)(x),
}


@pytest.mark.parametrize("copy", _COPIES.values(), ids=_COPIES)
@pytest.mark.parametrize("shape", [(), (3,), (3, 1), (0, 2)], ids=str)
def test_copies_do_not_share_memory(lunar, precision, copy, shape):
    for dtype in precision:
        x = lunar.Tensor(np.ones(shape), dtype=dtype, requires_grad=True)
        _assert_independent(lunar, copy, [x])


def test_to_same_device_and_dtype_returns_the_tensor(lunar, precision):
    for dtype in precision:
        x = lunar.Tensor([1.0, 2.0], dtype=dtype)
        assert x.to(x.device) is x
        assert x.to(x.device, dtype) is x


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_transfer_keeps_source_independent(lunar, gpu, device):
    source = lunar.Tensor([1.0, 2.0], device=device)
    other = source.to("gpu" if device == "cpu" else "cpu")
    back = other.to(device)
    other.data[...] = 7
    np.testing.assert_array_equal(source.numpy(), [1, 2])
    np.testing.assert_array_equal(back.numpy(), [1, 2])


@pytest.mark.parametrize("name", ["Tensor", "Parameter"])
def test_constructor_copies_a_user_array(lunar, precision, name):
    xp = lunar.backend.backend.xp
    # A Parameter stores master weights, so only this dtype could skip its copy.
    dtype = precision[0]
    for array in (xp.ones((2, 3), dtype=dtype), xp.ones((3, 2), dtype=dtype).T, xp.ones((), dtype=dtype)):
        tensor = lunar.Tensor(array, dtype=dtype) if name == "Tensor" else lunar.Parameter(array)
        assert not _overlap(tensor.data, array)
        array[...] = 5
        np.testing.assert_array_equal(tensor.numpy() if name == "Tensor" else tensor.master.numpy(), 1)
        tensor.data[...] = 9
        np.testing.assert_array_equal(lunar.Tensor(array).numpy(), 5)


def test_constructor_copies_a_result(lunar, precision):
    x = lunar.Tensor([1.0, 2.0], dtype=precision[0])
    y = x * 2
    for copy in (lunar.Tensor(y), lunar.Tensor(y.data, dtype=y.dtype), lunar.Parameter(y).master):
        assert not _overlap(copy.data, y.data)


# ======================================================
# Repeated operands and changes in place
# ======================================================
_REPEATED = {
    "multiply": lambda ops, x: x * x,
    "add": lambda ops, x: x + x,
    "subtract": lambda ops, x: x - x,
    "divide": lambda ops, x: x / x,
    "power": lambda ops, x: x**2,
    "cube": lambda ops, x: x**3,
    "maximum": lambda ops, x: ops.maximum(x, x),
    "where": lambda ops, x: ops.where(x > 2, x, x),
    "matmul": lambda ops, x: x @ x,
    "gram": lambda ops, x: x @ x.T,
    "dot": lambda ops, x: ops.dot(x, x),
    "einsum": lambda ops, x: ops.einsum("ij,jk->ik", x, x),
    "concatenate": lambda ops, x: ops.concatenate([x, x]),
}


@pytest.mark.parametrize("name", _REPEATED)
def test_repeated_operand(lunar, precision, name):
    operation = _REPEATED[name]
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    ref = to_torch(values, requires_grad=True)
    expected = {
        "maximum": lambda: torch.maximum(ref, ref),
        "where": lambda: torch.where(ref > 2, ref, ref),
        "dot": lambda: ref @ ref,
        "einsum": lambda: ref @ ref,
        "concatenate": lambda: torch.cat([ref, ref]),
    }.get(name, lambda: operation(None, ref))()
    expected.sum().backward()
    for dtype in precision:
        x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
        _assert_independent(lunar, lambda x: operation(lunar.ops, x), [x])
        # float16 represents these small integers exactly, but not every quotient.
        rtol = 2e-3 if len(precision) == 2 else 1e-6
        np.testing.assert_allclose(operation(lunar.ops, x).numpy(), expected.detach().numpy(), rtol=rtol)
        np.testing.assert_allclose(lunar.backend.backend.to_device(x.grad, "cpu"), ref.grad.numpy(), rtol=rtol)


_FORWARDS = {
    "matmul": lambda ops, x, w: x @ w,
    "add": lambda ops, x, w: x + w,
    "clone": lambda ops, x, w: w.clone(),
    "cast": lambda ops, x, w: w.astype("float16"),
    "reshape": lambda ops, x, w: w.reshape(-1),
    "transpose": lambda ops, x, w: w.T,
    "slice": lambda ops, x, w: w[0],
    "expand": lambda ops, x, w: w.expand((2, 2, 2)),
    "exp": lambda ops, x, w: ops.exp(w),
    "relu": lambda ops, x, w: ops.relu(w),
    "max": lambda ops, x, w: w.max(axis=0),
    "softmax": lambda ops, x, w: ops.softmax(w),
}


@pytest.mark.parametrize("forward", _FORWARDS.values(), ids=_FORWARDS)
def test_weight_update_keeps_earlier_results(lunar, precision, forward):
    """An optimizer changes weights in place, so earlier outputs must hold their own values."""
    x = lunar.Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=precision[0])
    weight = lunar.Parameter(np.array([[0.5, -1.0], [2.0, 0.25]]))
    results, kept, copies, compute = [], [], [], []
    for _ in range(3):
        w = weight.to_compute()
        y = forward(lunar.ops, x, w)
        y.backward(y.data * 0 + 1)
        compute.append((w, w.numpy().copy()))
        results.append(y)
        kept.append(y.data)
        copies.append(y.numpy().copy())
        # Different steps per weight, as softmax ignores a common shift.
        weight.data -= 0.5 * weight.grad + weight.data**2
    for y, array, expected in zip(results, kept, copies, strict=True):
        assert y.data is array
        np.testing.assert_array_equal(y.numpy(), expected)
    for w, expected in compute:
        np.testing.assert_array_equal(w.numpy(), expected)
    assert not np.array_equal(copies[0], copies[-1])


# ======================================================
# Fields, checkpoint and hooks
# ======================================================
def test_results_have_the_fields_of_a_tensor(lunar, precision):
    x = lunar.Tensor([[1.0, 2.0]], dtype=precision[0])
    new = vars(lunar.Tensor([1.0]))
    for y in (x + 1, x.sum(), x @ x.T, x.reshape(-1), x.clone(), lunar.ops.exp(x), x > 1, lunar.ops.zeros((2,))):
        assert vars(y).keys() == new.keys()
        assert isinstance(y.data, lunar.backend.backend.xp.ndarray)
        assert y.data.flags.owndata or y.data.base.size == y.size
        for name in ("requires_grad", "grad", "_retain_grad", "_graph_released", "_prev"):
            assert getattr(y, name) == getattr(lunar.Tensor([1.0]), name)
        assert y._activation_hooks == y._grad_hooks == []
        assert y._activation_hooks is not x._activation_hooks


@pytest.mark.parametrize(
    ("operation", "kind", "dtype"),
    [
        pytest.param(lambda ops, x: x.sum(axis=0), "bool", "int64", id="sum-bool"),
        pytest.param(lambda ops, x: x.mean(axis=0), "bool", "float32", id="mean-bool"),
        pytest.param(lambda ops, x: x.mean(), "int32", "float32", id="mean-int"),
        pytest.param(lambda ops, x: ops.softmax(x), "int32", "float32", id="softmax-int"),
        pytest.param(lambda ops, x: ops.random_normal((2, 3)), "int32", "float32", id="random"),
        pytest.param(lambda ops, x: x == x, "float32", "bool", id="eq"),
        pytest.param(lambda ops, x: ops.argmax(x, axis=0), "float32", "int64", id="argmax"),
        pytest.param(
            lambda ops, x: ops.unary_op(x, lambda a: a.astype("float64"), None, "wide"),
            "float32", "float32", id="callback",
        ),
    ],
)
def test_result_dtype_differs_from_computed_array(lunar, ops_device, operation, kind, dtype):
    lunar.set_dtype("float32")
    out = operation(lunar.ops, lunar.Tensor([[1, 0, 1], [1, 1, 0]], dtype=kind))
    assert out.dtype == out.data.dtype == dtype


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def ops_device(request, lunar):
    if request.param == "gpu":
        lunar.use_gpu(warmup=False)
    return request.param


@pytest.mark.gpu
@pytest.mark.parametrize("operation", [lambda w: w * w, lambda w: w.clone(), lambda w: w.sum()], ids=["mul", "clone", "sum"])
def test_first_gpu_result_applies_the_pending_seed(lunar, gpu, operation):
    # The backend stays on the CPU, so the seed for CuPy waits for the first use of the GPU.
    w = lunar.Tensor([1.0, 2.0], device="gpu", requires_grad=True)
    gpu.random.seed(17)
    expected = gpu.random.rand(4)
    lunar.set_seed(17)
    operation(w)
    np.testing.assert_array_equal(gpu.random.rand(4).get(), expected.get())


@pytest.mark.gpu
def test_checkpoint_replays_a_draw_after_the_first_gpu_result(lunar, gpu):
    from lunarlearn.core.tensor.utils import checkpoint

    w = lunar.Tensor([1.0, 2.0], device="gpu", requires_grad=True)
    draws = []

    def segment(x):
        y = w * w
        draws.append(gpu.random.rand(2))
        return (y * lunar.Tensor(draws[-1], device="gpu")).sum().to("cpu") * x

    lunar.set_seed(17)
    checkpoint(segment, lunar.Tensor(1.0, requires_grad=True)).backward()
    assert len(draws) == 2
    np.testing.assert_array_equal(draws[0].get(), draws[1].get())


# The backward rules of these operations read arrays computed in the forward pass,
# in some cases the array of the result itself.
_SAVED = {
    "exp": (lambda ops, x: ops.exp(x), torch.exp),
    "sin": (lambda ops, x: ops.sin(x), torch.sin),
    "cos": (lambda ops, x: ops.cos(x), torch.cos),
    "sigmoid": (lambda ops, x: ops.sigmoid(x), torch.sigmoid),
    "softmax": (lambda ops, x: ops.softmax(x), lambda x: torch.softmax(x, dim=-1)),
    "log_softmax": (lambda ops, x: ops.log_softmax(x), lambda x: torch.log_softmax(x, dim=-1)),
    "max": (lambda ops, x: x.max(axis=1), lambda x: x.amax(dim=1)),
    "norm": (lambda ops, x: ops.norm(x, axis=1, eps=0), lambda x: x.norm(dim=1)),
    "normalize": (
        lambda ops, x: ops.normalize(x, axis=1, epsilon=0),
        lambda x: x / x.norm(dim=1, keepdim=True),
    ),
    "inv": (lambda ops, x: ops.inv(x), torch.linalg.inv),
    "det": (lambda ops, x: ops.det(x), torch.linalg.det),
    "matmul": (lambda ops, x: x @ x, lambda x: x @ x),
}


@pytest.mark.parametrize("mode", ["plain", "retain", "hook", "checkpoint", "no_grad"])
@pytest.mark.parametrize("name", _SAVED)
def test_autograd_features_on_results(lunar, ops_device, name, mode):
    from lunarlearn.core.backend.backend import no_grad
    from lunarlearn.core.tensor import checkpoint

    operation, reference = _SAVED[name]
    values = np.array([[1.5, 0.5], [-0.25, 2.0]])
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    ref = reference(ref_x)

    if mode == "no_grad":
        with no_grad():
            y = operation(lunar.ops, x)
        assert not y.requires_grad and y._prev == ()
        assert_close_torch(y, ref)
        return

    seen = []

    def segment(x):
        y = operation(lunar.ops, x)
        return y * y.sum()

    if mode == "hook":
        # The hook keeps the original result and replaces it with a new one.
        x.register_activation_hook(lambda out: seen.append((out, out.numpy().copy())) or out * 0.7)
        # Only the first operation uses x, and a repeated operand calls the hook once.
        ref = ref * 0.7
    if mode == "checkpoint":
        loss = checkpoint(segment, x)
    else:
        y = operation(lunar.ops, x)
        if mode == "retain":
            y.retain_grad()
            ref.retain_grad()
        loss = y * y.sum()
    ref_loss = ref * ref.sum()
    assert_close_torch(loss, ref_loss)
    loss.sum().backward()
    ref_loss.sum().backward()
    assert_close_torch(x.grad, ref_x.grad)
    if mode == "retain":
        assert_close_torch(y.grad, ref.grad)
        assert not _overlap(y.grad, y.data)
    for out, before in seen:
        np.testing.assert_array_equal(out.numpy(), before)
    if mode == "hook":
        assert len(seen) == 1


# ======================================================
# Ties in the backward pass of max, min, norm and log_softmax
# ======================================================
_TIES = {
    "one_and_three": [[2.0, 2.0, 2.0, 1.0], [0.0, 3.0, 1.0, 2.0]],
    "two_and_four": [[2.0, 1.0, 2.0, -1.0], [1.0, 1.0, 1.0, 1.0]],
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("values", _TIES.values(), ids=_TIES)
@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)], ids=str)
@pytest.mark.parametrize("name", ["max", "min", "norm"])
def test_tied_extrema_share_the_gradient(lunar, ops_device, name, axis, values, dtype):
    # The number of ties differs between rows and columns, so it must be counted per slice.
    values = np.array(values, dtype=dtype) * (-1 if name == "min" else 1)
    x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    dims = (0, 1) if axis is None else axis
    if name == "norm":
        out = lunar.ops.norm(x, ord=np.inf, axis=axis)
        # The largest magnitudes can tie with opposite signs, as 1 and -1 do in the last column.
        ref = ref_x.abs().amax(dim=dims)
    else:
        out = getattr(x, name)(axis=axis)
        ref = getattr(torch, f"a{name}")(ref_x, dim=dims)
    upstream = np.random.default_rng(3).standard_normal(ref.shape).astype(dtype)
    out.backward(lunar.Tensor(upstream, dtype=dtype))
    ref.backward(to_torch(upstream))
    assert out.dtype == x.grad.dtype == dtype
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad, rtol=1e-6 if dtype == "float32" else 1e-14)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("values", _TIES.values(), ids=_TIES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("epsilon", [0.125, 1e-15, 0.0])
def test_tied_log_softmax_peaks_share_the_gradient(lunar, ops_device, values, axis, epsilon, dtype):
    values = np.array(values, dtype=dtype)
    x = lunar.Tensor(values, dtype=dtype, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    # The definition from the docstring. amax splits the gradient of the shift between ties.
    shifted = ref_x - ref_x.amax(dim=axis, keepdim=True)
    ref = shifted - (shifted.exp() + epsilon).sum(dim=axis, keepdim=True).log()
    out = lunar.ops.log_softmax(x, axis=axis, epsilon=epsilon)
    upstream = np.random.default_rng(3).standard_normal(ref.shape).astype(dtype)
    out.backward(lunar.Tensor(upstream, dtype=dtype))
    ref.backward(to_torch(upstream))
    assert out.dtype == x.grad.dtype == dtype
    assert_close_torch(out, ref)
    tolerance = 1e-6 if dtype == "float32" else 1e-14
    assert_close_torch(x.grad, ref_x.grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("name", ["max", "min"])
@pytest.mark.parametrize("count", [3, 2049, 4099, 70000])
def test_float16_ties_are_counted_exactly(lunar, ops_device, name, count):
    # float16 rounds 2049 to 2048, 4099 to 4100 and 70000 to infinity.
    lunar.set_dtype("float32")
    values = np.zeros((2, count), dtype=np.float16)
    values[1, 1:] = -1 if name == "max" else 1
    x = lunar.Tensor(values, dtype="float16", requires_grad=True)
    upstream = np.array([3.0, 0.5], dtype=np.float16)
    getattr(x, name)(axis=1).backward(lunar.Tensor(upstream, dtype="float16"))
    assert x.grad.dtype == np.float16
    grad = lunar.backend.backend.to_device(x.grad, "cpu")
    np.testing.assert_array_equal(grad[0], np.float16(3.0 / count))
    np.testing.assert_array_equal(grad[1], [0.5] + [0] * (count - 1))


# With a window of one element and stride 1 every patch is one input element, and for a batch
# of one also the memory order stays the same. A faster kernel could return a reshaped input.
_WINDOWS = {
    f"{name}-{dim}d-groups{groups}": (name, dim, groups)
    for name in ("im2col", "col2im", "im2col_transpose_flat", "col2im_transpose_gather")
    for dim in (1, 2, 3)
    for groups in (1, 2)
}


@pytest.mark.parametrize(("name", "dim", "groups"), _WINDOWS.values(), ids=_WINDOWS)
def test_window_of_one_element_does_not_share_memory(lunar, precision, name, dim, groups):
    image = (1, 2, *(2, 3, 2)[:dim])
    columns = (2, int(np.prod(image[2:])))
    values = np.arange(1.0, 1 + np.prod(image))
    calls = {
        "im2col": (image, columns, (1, 1)),
        "col2im": (columns, image, (image, 1, 1)),
        "im2col_transpose_flat": (image, columns, (1, 1, image)),
        "col2im_transpose_gather": (columns, image, (image, 1, 1, image)),
    }
    shape, result_shape, arguments = calls[name]
    for dtype in precision:
        x = lunar.Tensor(values.reshape(shape), dtype=dtype, requires_grad=True)

        def call(x):
            return getattr(lunar.ops, name)(x, *arguments, groups=groups)

        _assert_independent(lunar, call, [x])
        # The operation only changes the shape.
        np.testing.assert_array_equal(call(x).numpy(), values.reshape(result_shape))


def test_operations_do_not_copy_without_need(lunar, precision):
    """Z-166: an operand of the right dtype reaches the kernel as is, and a new result is only wrapped."""
    for dtype in precision:
        a, b = (lunar.Tensor([v, 2.0], dtype=dtype) for v in (1.0, 3.0))
        seen = []

        def add(*arrays, seen=seen):
            seen.extend(arrays)
            return sum(arrays)

        lunar.ops.unary_op(a, add, None, "unary")
        lunar.ops.elementwise_op(a, b, add, None, "binary")
        assert [any(x is t.data for t in (a, b)) for x in seen] == [True] * 3
        array = a.data + 1
        assert lunar.Tensor._from_result(array, dtype).data is array


@pytest.mark.parametrize("name", ["gather", "scatter", "nll_loss", "cross_entropy"])
def test_index_array_is_copied(lunar, ops_device, name):
    """A data loader may reuse the array of labels between the forward and the backward pass."""
    values = [[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]]
    calls = {
        "gather": lambda ops, x, index: ops.gather(x, 1, index[:, None]),
        "scatter": lambda ops, x, index: ops.scatter(x * 0, 1, index[:, None], x[:, :1]),
        "nll_loss": lambda ops, x, index: ops.nll_loss(x, index),
        "cross_entropy": lambda ops, x, index: ops.cross_entropy(x, index),
    }
    grads = []
    for reuse in (False, True):
        x = lunar.Tensor(values, requires_grad=True)
        index = lunar.backend.backend.xp.asarray([0, 2])
        out = calls[name](lunar.ops, x, index).sum()
        if reuse:
            index[...] = 1
        out.backward()
        grads.append(lunar.backend.backend.to_device(x.grad, "cpu"))
    assert np.any(grads[0])
    np.testing.assert_array_equal(grads[1], grads[0])


# Arguments that a backward rule reads again: the call, the values and what the caller writes
# over them before backward. The values repeat an index, so gradients also add up.
_ARGUMENTS = {
    "slice-int": (lambda ops, x, i: x[i], [2, 0, 2], [1, 1, 1]),
    "slice-0d": (lambda ops, x, i: x[i], 2, 0),
    "slice-bool": (lambda ops, x, i: x[i], [True, False, True], [False, True, True]),
    "slice-array-range": (lambda ops, x, i: x[i, 1:], [2, 0, 2], [1, 1, 1]),
    "slice-range-array": (lambda ops, x, i: x[1:, i], [3, 0, 3], [1, 1, 1]),
    "slice-bool-range": (lambda ops, x, i: x[i, ::2], [True, False, True], [False, True, True]),
    "slice-two-arrays": (lambda ops, x, i: x[i, i], [2, 0, 2], [1, 1, 1]),
    "slice-list": (lambda ops, x, i: x[[i, i]], [2, 0, 2], [1, 1, 1]),
    "where": (lambda ops, x, i: ops.where(i, x, x * 3), [[True], [False], [True]], [[False], [True], [False]]),
    "where-a": (lambda ops, x, i: ops.where(i, x, 0.0), [True, False, True, True], [False, True, False, False]),
    "where-b": (lambda ops, x, i: ops.where(i, 0.0, x), [True, False, True, True], [False, True, False, False]),
    "clip-min": (lambda ops, x, i: ops.clip(x, i, None), [0.0, 0.5, -9.0, 9.0], [9.0, 9.0, 9.0, -9.0]),
    "clip-max": (lambda ops, x, i: ops.clip(x, None, i), [0.0, 0.5, -9.0, 9.0], [9.0, 9.0, 9.0, -9.0]),
    "repeat": (lambda ops, x, i: ops.repeat(x, i, axis=0), [2, 0, 1], [1, 1, 1]),
    "repeat-last": (lambda ops, x, i: ops.repeat(x, i, axis=1), [0, 2, 1, 1], [1, 1, 1, 1]),
}
_TENSOR_ARGUMENTS = [name for name in _ARGUMENTS if name.startswith(("slice", "where"))]


def _gradient_after_reuse(lunar, call, argument, change):
    """Return the result and the input gradient if `change` runs between forward and backward."""
    x = lunar.Tensor(np.random.default_rng(3).normal(size=(3, 4)), requires_grad=True)
    out = call(lunar.ops, x, argument)
    change()
    out.backward(lunar.backend.backend.xp.arange(1, 1 + out.size, dtype=out.dtype).reshape(out.shape))
    return out.numpy(), lunar.backend.backend.to_device(x.grad, "cpu")


@pytest.mark.parametrize(
    ("name", "kind"),
    [(name, "array") for name in _ARGUMENTS] + [(name, "tensor") for name in _TENSOR_ARGUMENTS if name != "slice-0d"],
)
def test_changed_argument_keeps_the_gradient(lunar, ops_device, name, kind):
    """K-649: the caller may reuse an index, mask, bound or repeat array after the forward pass."""
    call, values, changed = _ARGUMENTS[name]
    xp = lunar.backend.backend.xp

    def argument():
        array = xp.asarray(values)
        return lunar.Tensor(array, dtype=array.dtype) if kind == "tensor" else array

    kept, reused = argument(), argument()

    def overwrite():
        (reused.data if kind == "tensor" else reused)[...] = xp.asarray(changed)

    expected = _gradient_after_reuse(lunar, call, kept, lambda: None)
    actual = _gradient_after_reuse(lunar, call, reused, overwrite)
    assert np.any(expected[1])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.gpu
@pytest.mark.parametrize("name", [name for name in _ARGUMENTS if "repeat" not in name])
def test_changed_host_argument_keeps_the_gradient(lunar, gpu, name):
    """An array that the operation converts anyway, here to the GPU, is already independent."""
    lunar.use_gpu(warmup=False)
    call, values, changed = _ARGUMENTS[name]
    reused = np.asarray(values)

    def overwrite():
        reused[...] = changed

    expected = _gradient_after_reuse(lunar, call, np.asarray(values), lambda: None)
    actual = _gradient_after_reuse(lunar, call, reused, overwrite)
    assert np.any(expected[1])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("name", ["clip-min", "clip-max", "repeat", "repeat-last"])
def test_changed_list_keeps_the_gradient(lunar, name):
    """K-649 for a list of bounds or repeats, which NumPy accepts like an array."""
    call, values, changed = _ARGUMENTS[name]
    reused = list(values)

    def overwrite():
        reused[:] = changed

    expected = _gradient_after_reuse(lunar, call, values, lambda: None)
    actual = _gradient_after_reuse(lunar, call, reused, overwrite)
    assert np.any(expected[1])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def test_arguments_are_copied_only_for_backward(lunar, ops_device, monkeypatch):
    """K-649 needs one copy per array argument with gradients and none without them."""
    from lunarlearn.core.tensor import ops

    xp = lunar.backend.backend.xp
    index, mask, bound = xp.asarray([2, 0]), xp.asarray([True, False, True, True]), xp.asarray(0.25)
    kept = []
    original = ops._own_argument

    def record(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        kept.append(not _overlap(value, result))
        return result

    monkeypatch.setattr(ops, "_own_argument", record)
    for tracked in (False, True):
        x = lunar.Tensor(np.ones((3, 4)), requires_grad=tracked)
        for grad_mode in (lunar.backend.backend.no_grad, lunar.backend.backend.enabled_grad):
            with grad_mode():
                kept.clear()
                for out in (x[index], x[index, 1:], ops.where(mask, x, 0.0), ops.clip(x, bound, None)):
                    assert out.requires_grad == (tracked and grad_mode is lunar.backend.backend.enabled_grad)
                assert kept == [out.requires_grad] * 4
                # Numbers and plain slices are immutable.
                x[1], x[1:, ::2], ops.clip(x, 0, 2)
                assert len(kept) == 4


def test_repeats_are_copied_only_for_backward(lunar, ops_device):
    """K-649 for repeat: one copy of the repeats with gradients and none without them."""
    copies = []

    class Repeats(list):
        def copy(self):
            copies.append(1)
            return super().copy()

    for tracked in (False, True):
        x = lunar.Tensor(np.ones((3, 4)), requires_grad=tracked)
        for grad_mode in (lunar.backend.backend.no_grad, lunar.backend.backend.enabled_grad):
            copies.clear()
            with grad_mode():
                out = lunar.ops.repeat(x, Repeats([2, 0, 1]), axis=0)
            assert out.shape == (3, 4)
            assert out.requires_grad == (tracked and grad_mode is lunar.backend.backend.enabled_grad)
            assert len(copies) == out.requires_grad


def test_embedding_ids_can_change_after_forward(lunar, ops_device):
    """A data loader may fill the same array of IDs again before backward."""
    from lunarlearn.nn.layers import Embedding

    grads = []
    for reuse in (False, True):
        layer = Embedding(5, 2)
        ids = lunar.Tensor([[4, 0, 4], [2, 2, 2]], dtype="int64")
        out = layer(ids)
        if reuse:
            ids.data[...] = 1
        out.sum().backward()
        grads.append(lunar.backend.backend.to_device(layer.W.grad, "cpu"))
    np.testing.assert_array_equal(grads[0], np.array([1, 0, 3, 0, 2])[:, None] * [1.0, 1.0])
    np.testing.assert_array_equal(grads[1], grads[0])


@pytest.mark.parametrize("changed", [0, 1, 2], ids=["U", "S", "Vh"])
def test_svd_outputs_do_not_affect_each_other(lunar, ops_device, changed):
    # The gradient of every factor reads all three of them.
    grads = []
    for change in (False, True):
        x = lunar.Tensor([[2.0, 1.0], [0.5, 3.0], [1.0, -1.0]], requires_grad=True)
        outputs = lunar.ops.svd(x)
        if change:
            outputs[changed].data[...] = 7
        for i, out in enumerate(outputs):
            if i != changed:
                out.backward(out.data * 0 + 1, retain_graph=True)
        grads.append(lunar.backend.backend.to_device(x.grad, "cpu"))
    np.testing.assert_array_equal(grads[1], grads[0])


@pytest.mark.parametrize("order", [np.inf, -np.inf], ids=["max", "min"])
@pytest.mark.parametrize("count", [3, 2049, 4099, 70000])
def test_float16_norm_ties_are_counted_exactly(lunar, ops_device, order, count):
    lunar.set_dtype("float32")
    # |x| = 1 everywhere, so every element of the first row is an extremum.
    values = np.where(np.arange(count) % 2, -1.0, 1.0)
    single = np.full(count, 0.5 if order > 0 else 2.0)
    single[0] = 1.0
    x = lunar.Tensor(np.stack([values, single]), dtype="float16", requires_grad=True)
    lunar.ops.norm(x, ord=order, axis=1).backward(lunar.Tensor([4.0, 0.5], dtype="float16"))
    assert x.grad.dtype == np.float16
    grad = lunar.backend.backend.to_device(x.grad, "cpu")
    # d||x||/dx_i = sign(x_i) / k for k tied elements.
    np.testing.assert_array_equal(grad[0], (values * 4 / count).astype("float16"))
    np.testing.assert_array_equal(grad[1], [0.5] + [0] * (count - 1))


@pytest.mark.parametrize("name", ["norm", "log_softmax"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_tie_counts_do_not_promote_the_gradient(lunar, ops_device, name, dtype):
    """An int64 count would move the backward pass to float64, which is slow on a GPU."""
    lunar.set_dtype("float32")
    x = lunar.Tensor([[2.0, 2.0, 1.0]], dtype=dtype, requires_grad=True)
    out = lunar.ops.norm(x, ord=np.inf) if name == "norm" else lunar.ops.log_softmax(x)
    # Call the rule itself, because the graph traversal casts its result to the dtype of x.
    out._backward(out.data * 0 + 1)
    assert x.grad.dtype == np.float32


@pytest.mark.parametrize("samples", [0, 1, 7, 8, 9, 20])
@pytest.mark.parametrize("layout", ["contiguous", "samples_last", "fortran", "reversed", "vector"])
def test_layouts_do_not_share_memory(lunar, precision, layout, samples):
    """reshape and transpose copy views in several ways, depending on the strides (Z-168, Z-171)."""
    for dtype in precision:
        array = lunar.backend.backend.xp.arange(6 * samples, dtype=dtype).reshape(samples, 3, 2)
        view = {
            "contiguous": array,
            "samples_last": array.transpose(1, 2, 0),
            "fortran": array.T,
            "reversed": array[::-1, :, ::-1].transpose(1, 2, 0),
            "vector": array[:, 1, 1],
        }[layout]
        for operation in (
            lambda x: x.reshape(x.shape), lambda x: x.reshape(-1, 1), lambda x: x.T, lambda x: x.T.reshape(-1)
        ):
            # The constructor would copy the view, so wrap it directly.
            x = lunar.Tensor._from_result(view)
            x.requires_grad = True
            _assert_independent(lunar, operation, [x])


# ======================================================
# Lists of axes and widths, index tensors (K-650, K-651)
# ======================================================
# Lists that a backward rule reads again: the call, the input shape, the values and what the
# caller writes over them before backward. A new value of the same length changes the gradient.
_SEQUENCES = {
    "transpose": (lambda ops, x, v: ops.transpose(x, v), (2, 3, 4), [1, 2, 0], [0, 1, 2]),
    "pad": (lambda ops, x, v: ops.pad(x, v), (2, 3), [1, 2], [2, 1]),
    "pad-nested": (lambda ops, x, v: ops.pad(x, v), (2, 3), [[1, 2], [0, 3]], [[2, 1], [3, 0]]),
    "pad-reflect": (lambda ops, x, v: ops.pad(x, v, mode="reflect"), (3, 4), [[1, 2], [0, 3]], [[2, 1], [3, 0]]),
    "pad-list-in-tuple": (lambda ops, x, v: ops.pad(x, (v, (0, 1))), (2, 3), [1, 2], [2, 1]),
    "flip": (lambda ops, x, v: ops.flip(x, v), (3, 3), [0], [1]),
    "roll-shift": (lambda ops, x, v: ops.roll(x, v, (0, 1)), (3, 4), [1, 2], [2, 1]),
    "roll-axis": (lambda ops, x, v: ops.roll(x, (1, 2), v), (3, 4), [0, 1], [1, 0]),
    "tile": (lambda ops, x, v: ops.tile(x, v), (2, 3), [2, 3], [3, 2]),
    "im2col-kernel": (lambda ops, x, v: ops.im2col(x, v, 1), (2, 2, 4, 5), [2, 3], [3, 2]),
    "im2col-stride": (lambda ops, x, v: ops.im2col(x, 2, v), (2, 2, 4, 5), [1, 2], [2, 1]),
    "im2col-dilation": (lambda ops, x, v: ops.im2col(x, 2, 1, dilation=v), (2, 2, 4, 5), [1, 2], [2, 1]),
    "col2im-kernel": (lambda ops, x, v: ops.col2im(x, (2, 2, 4, 5), v, 1), (12, 18), [2, 3], [3, 2]),
    "col2im-stride": (lambda ops, x, v: ops.col2im(x, (2, 2, 4, 4), 2, v), (8, 12), [1, 2], [2, 1]),
    "col2im-dilation": (lambda ops, x, v: ops.col2im(x, (2, 2, 4, 4), 2, 1, dilation=v), (8, 12), [1, 2], [2, 1]),
    "transposed-shape": (
        lambda ops, x, v: ops.col2im_transpose_gather(x, v, 2, 1, (2, 2, 3, 4)), (8, 12), [2, 3, 2, 3], [2, 3, 3, 2],
    ),
    "transposed-kernel": (
        lambda ops, x, v: ops.col2im_transpose_gather(x, (2, 3, 2, 3), v, 1, (2, 2, 3, 5)), (12, 12), [2, 3], [3, 2],
    ),
    "transposed-stride": (
        lambda ops, x, v: ops.col2im_transpose_gather(x, (2, 3, 2, 3), 2, v, (2, 2, 4, 4)), (8, 12), [2, 1], [1, 2],
    ),
    "transposed-padding": (
        lambda ops, x, v: ops.col2im_transpose_gather(x, (2, 3, 2, 3), 2, 1, (2, 2, 3, 2), padding=v),
        (8, 12), [0, 1], [1, 0],
    ),
    "transposed-dilation": (
        lambda ops, x, v: ops.col2im_transpose_gather(x, (2, 3, 2, 3), 2, 1, (2, 2, 3, 5), dilation=v),
        (8, 12), [1, 2], [2, 1],
    ),
    "normalize": (lambda ops, x, v: ops.normalize(x, axis=v), (3, 3), [0], [1]),
    "l2_normalize": (lambda ops, x, v: ops.l2_normalize(x, axis=v), (3, 3), [0], [1]),
    # A large epsilon and an infinite order make the count of ties change the gradient.
    "softmax": (lambda ops, x, v: ops.softmax(x, axis=v), (3, 3), [0], [1]),
    "log_softmax": (lambda ops, x, v: ops.log_softmax(x, axis=v, epsilon=0.125), (3, 3), [0], [1]),
    "renorm": (lambda ops, x, v: ops.renorm(x, dim=v, maxnorm=0.5), (3, 3), [0], [1]),
    "renorm-inf": (lambda ops, x, v: ops.renorm(x, p=np.inf, dim=v, maxnorm=0.1), (3, 3), [0], [1]),
    "squeeze": (lambda ops, x, v: ops.squeeze(x, axis=v), (1, 3, 1), [0], [2]),
}
_WINDOW_NAMES = ("im2col", "col2im", "transposed")


def _sequence_cases():
    """Combine the operations with the devices and argument types that their forward pass accepts."""
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _SEQUENCES:
            # Window functions take a list but no array, except for the shape of the input.
            only_list = name.startswith(_WINDOW_NAMES) and name != "transposed-shape"
            for kind in ("list",) if only_list else ("list", "array"):
                yield pytest.param(device, name, kind, marks=marks)


def _overwrite(value, changed):
    """Write new values into a list, a nested list or an array that an operation has read."""
    if isinstance(value, list) and isinstance(value[0], list):
        for inner, new in zip(value, changed, strict=True):
            inner[:] = new
    else:
        value[:] = changed


@pytest.mark.parametrize(("device", "name", "kind"), _sequence_cases())
def test_changed_sequence_keeps_the_gradient(lunar, device, name, kind):
    """K-650: the caller may reuse a list of axes, widths, shifts or repeats after the forward pass."""
    call, shape, values, changed = _SEQUENCES[name]
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    grads = []
    for reuse in (False, True):
        x = lunar.Tensor(np.random.default_rng(3).normal(size=shape), requires_grad=True)
        value = deepcopy(values) if kind == "list" else np.array(values)
        out = call(lunar.ops, x, value)
        if reuse:
            _overwrite(value, changed)
        out.backward(lunar.backend.backend.xp.arange(1, 1 + out.size, dtype=out.dtype).reshape(out.shape))
        grads.append(lunar.backend.backend.to_device(x.grad, "cpu"))
    assert np.any(grads[0])
    np.testing.assert_array_equal(grads[1], grads[0])


# Extrema with ties: the call and its PyTorch counterpart. The rule counts ties along the axes.
_EXTREMA = {
    "max": (lambda ops, x, **kwargs: ops.max(x, **kwargs), lambda x, **kwargs: x.amax(**kwargs)),
    "min": (lambda ops, x, **kwargs: ops.min(x, **kwargs), lambda x, **kwargs: x.amin(**kwargs)),
    "norm-inf": (
        lambda ops, x, **kwargs: ops.norm(x, ord=np.inf, **kwargs), lambda x, **kwargs: x.abs().amax(**kwargs),
    ),
    "norm--inf": (
        lambda ops, x, **kwargs: ops.norm(x, ord=-np.inf, **kwargs), lambda x, **kwargs: x.abs().amin(**kwargs),
    ),
}


def _extremum_axis_cases():
    """The axes as a list, as an array and as an array without axes, which holds one number."""
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _EXTREMA:
            for kind in ("list", "numpy", "numpy-0d") + (("cupy", "cupy-0d") if device == "gpu" else ()):
                for keepdims in (False, True):
                    yield pytest.param(
                        device, name, kind, keepdims, marks=marks, id=f"{device}-{name}-{kind}-{keepdims}"
                    )


@pytest.mark.parametrize(("device", "name", "kind", "keepdims"), list(_extremum_axis_cases()))
def test_changed_axes_keep_the_gradient_of_ties(lunar, device, name, kind, keepdims):
    """K-655: the number of ties must follow the axes of the forward pass."""
    call, reference = _EXTREMA[name]
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    # Few distinct magnitudes, so most slices have ties, and their number depends on the axes.
    values = np.random.default_rng(3).choice([-2.0, -1.0, 1.0, 2.0], size=(3, 3, 3))
    single = kind.endswith("0d")
    axes, changed = (0, 1) if single else ([0, 1], [1, 2])
    if kind == "list":
        axis = list(axes)
    else:
        axis = (lunar.backend.backend.xp if "cupy" in kind else np).array(axes)
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    out = call(lunar.ops, x, axis=axis, keepdims=keepdims)
    ref = reference(ref_x, dim=axes if single else tuple(axes), keepdim=keepdims)
    if kind == "list":
        axis[:] = changed
    else:
        axis[...] = lunar.backend.backend.xp.asarray(changed) if "cupy" in kind else changed
    upstream = np.random.default_rng(4).normal(size=ref.shape)
    out.backward(lunar.backend.backend.xp.asarray(upstream))
    # amax and amin split the gradient equally between ties.
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


# A 0-d array holds one axis or shift, which the caller can still change.
_NUMBERS = {
    "sum": lambda ops, x, v: ops.sum(x, axis=v),
    "mean": lambda ops, x, v: ops.mean(x, axis=v),
    "cumsum": lambda ops, x, v: ops.cumsum(x, axis=v),
    "roll-shift": lambda ops, x, v: ops.roll(x, v, 1),
    "roll-axis": lambda ops, x, v: ops.roll(x, 1, v),
    "softmax": lambda ops, x, v: ops.softmax(x, axis=v),
    "log_softmax": lambda ops, x, v: ops.log_softmax(x, axis=v, epsilon=0.125),
    "renorm": lambda ops, x, v: ops.renorm(x, dim=v, maxnorm=0.5),
    "renorm-inf": lambda ops, x, v: ops.renorm(x, p=np.inf, dim=v, maxnorm=0.1),
    "flip": lambda ops, x, v: ops.flip(x, axis=v),
    "stack": lambda ops, x, v: ops.stack([x, x * 2, x * 3], axis=v),
    "concatenate": lambda ops, x, v: ops.concatenate([x, x * 2], axis=v),
    "repeat": lambda ops, x, v: ops.repeat(x, 2, axis=v),
    "split": lambda ops, x, v: ops.split(x, 2, axis=v)[0],
    "sort": lambda ops, x, v: ops.sort(x, dim=v)[0],
    "gather": lambda ops, x, v: ops.gather(x, v, type(x)([[0, 2, 1], [2, 2, 0], [1, 0, 0]], dtype="int64")),
    "tril": lambda ops, x, v: ops.tril(x, k=v),
    "flatten-start": lambda ops, x, v: ops.flatten(x, start_dim=v),
    "flatten-end": lambda ops, x, v: ops.flatten(x, end_dim=v),
}


def _number_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _NUMBERS:
            for kind in ("numpy",) if device == "cpu" else ("numpy", "cupy"):
                yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize(("ops_device", "name", "kind"), list(_number_cases()), indirect=["ops_device"])
def test_changed_number_keeps_the_gradient(lunar, ops_device, name, kind):
    """K-655, K-681: the caller may write another axis into the array after the forward pass."""
    axis = (np if kind == "numpy" else lunar.backend.backend.xp).array(0)
    grads = []
    for value in (0, axis):
        x = lunar.Tensor(np.random.default_rng(3).normal(size=(3, 3)), requires_grad=True)
        out = _NUMBERS[name](lunar.ops, x, value)
        axis[...] = 1
        out.backward(lunar.backend.backend.xp.arange(1, 1 + out.size, dtype=out.dtype).reshape(out.shape))
        grads.append(lunar.backend.backend.to_device(x.grad, "cpu"))
        axis[...] = 0
    assert np.any(grads[0])
    np.testing.assert_array_equal(grads[1], grads[0])


def _cross_entropy_layer(ops, x, index):
    from lunarlearn.nn.loss import CrossEntropy

    return CrossEntropy()(x, index)


# Operations that read integer indices in backward: the call and the shape of the index.
_INDEXED = {
    "gather": (lambda ops, x, index: ops.gather(x, 1, index), (3, 1)),
    "gather-flat": (lambda ops, x, index: ops.gather(x, None, index), (3,)),
    "scatter": (lambda ops, x, index: ops.scatter(ops.zeros((3, 4)), 1, index, x[:, :1]), (3, 1)),
    "scatter-flat": (lambda ops, x, index: ops.scatter(ops.zeros((3, 4)), None, index, x[0, :3]), (3,)),
    "nll_loss": (lambda ops, x, index: ops.nll_loss(x, index), (3,)),
    "cross_entropy": (lambda ops, x, index: ops.cross_entropy(x, index), (3,)),
    "cross_entropy-axis": (lambda ops, x, index: ops.cross_entropy(x.transpose(1, 0), index, axis=0), (3,)),
    "CrossEntropy": (_cross_entropy_layer, (3,)),
}


@pytest.mark.parametrize("dtype", ["int64", "int32"])
@pytest.mark.parametrize("name", _INDEXED)
def test_changed_index_tensor_keeps_the_gradient(lunar, ops_device, name, dtype):
    """K-651: the caller may fill the tensor of labels with the next batch before backward."""
    call, shape = _INDEXED[name]

    def index():
        return lunar.Tensor(np.reshape([0, 2, 3], shape), dtype=dtype)

    kept, reused = index(), index()

    def overwrite():
        reused.data[...] = 1

    expected = _gradient_after_reuse(lunar, call, kept, lambda: None)
    actual = _gradient_after_reuse(lunar, call, reused, overwrite)
    assert np.any(expected[1])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)
    # The operation neither replaces nor changes the caller's tensor.
    assert reused.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(lunar.backend.backend.to_device(kept.data, "cpu").ravel(), [0, 2, 3])


@pytest.mark.parametrize("kind", ["tensor", "array", "host"])
@pytest.mark.parametrize("name", _INDEXED)
def test_index_is_copied_once_only_for_backward(lunar, ops_device, monkeypatch, name, kind):
    """K-651 needs one copy of the indices with gradients and none without them."""
    from lunarlearn.core.tensor import ops

    call, shape = _INDEXED[name]
    values = np.reshape([0, 2, 3], shape)
    index = values if kind == "host" else lunar.backend.backend.xp.asarray(values)
    if kind == "tensor":
        index = lunar.Tensor(index, dtype=index.dtype)
    source = index.data if kind == "tensor" else index
    copied, wrapped = [], []
    own_argument, constructor = ops._own_argument, lunar.Tensor.__init__

    def record(value, *args, **kwargs):
        result = own_argument(value, *args, **kwargs)
        copied.append(not _overlap(source, result))
        return result

    def construct(tensor, data, *args, **kwargs):
        constructor(tensor, data, *args, **kwargs)
        wrapped.append(tensor.dtype.kind)

    monkeypatch.setattr(ops, "_own_argument", record)
    monkeypatch.setattr(lunar.Tensor, "__init__", construct)
    # A NumPy index always moves to the GPU, which is the only copy that it needs.
    moved = kind == "host" and ops_device == "gpu"
    for tracked in (False, True):
        x = lunar.Tensor(np.ones((3, 4)), requires_grad=tracked)
        for grad_mode in (lunar.backend.backend.no_grad, lunar.backend.backend.enabled_grad):
            copied.clear()
            wrapped.clear()
            with grad_mode():
                out = call(lunar.ops, x, index)
            assert out.requires_grad == (tracked and grad_mode is lunar.backend.backend.enabled_grad)
            assert copied == [out.requires_grad or moved]
            # The constructor would copy the indices once more.
            assert "i" not in wrapped


def test_scatter_copies_the_index_only_for_the_source(lunar, ops_device, monkeypatch):
    """The gradient of the base tensor needs only the mask of overwritten elements."""
    from lunarlearn.core.tensor import ops

    copied = []
    original = ops._own_argument

    def record(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        copied.append(not _overlap(value, result))
        return result

    monkeypatch.setattr(ops, "_own_argument", record)
    base = lunar.Tensor(np.ones((3, 4)), requires_grad=True)
    index = lunar.Tensor([[0], [2], [3]], dtype="int64")
    out = lunar.ops.scatter(base, 1, index, lunar.Tensor(np.zeros((3, 1))))
    assert copied == [False]
    index.data[...] = 1
    out.sum().backward()
    np.testing.assert_array_equal(
        lunar.backend.backend.to_device(base.grad, "cpu"), [[0, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],
    )


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("name", _INDEXED)
def test_index_tensor_hook_runs_once(lunar, ops_device, name, tracked):
    """The copy for backward must not replace the tensor that holds the activation hooks."""
    call, shape = _INDEXED[name]
    x = lunar.Tensor(np.random.default_rng(3).normal(size=(3, 4)), requires_grad=tracked)
    index = lunar.Tensor(np.reshape([0, 2, 3], shape), dtype="int64")
    expected = call(lunar.ops, x, index)
    if tracked:
        expected.sum().backward()
        expected_grad, x.grad = x.grad, None
    seen = []
    index.register_activation_hook(lambda out: seen.append(out) or out * 0.5)
    out = call(lunar.ops, x, index)
    assert len(seen) == 1
    np.testing.assert_array_equal(out.numpy(), 0.5 * expected.numpy())
    if tracked:
        out.sum().backward()
        assert_close_torch(x.grad, to_torch(0.5 * expected_grad))


@pytest.mark.parametrize("name", ["transpose", "pad-nested", "pad-list-in-tuple", "roll-shift", "tile"])
def test_sequence_arguments_are_not_changed(lunar, ops_device, name):
    """K-650: the operation works on a copy, and a tuple gives the same result as a list."""
    call, shape, values, _ = _SEQUENCES[name]
    x = lunar.Tensor(np.random.default_rng(3).normal(size=shape), requires_grad=True)
    value = deepcopy(values)
    results = []
    for argument in (value, tuple(tuple(v) if isinstance(v, list) else v for v in values)):
        x.zero_grad()
        out = call(lunar.ops, x, argument)
        out.backward(lunar.backend.backend.xp.arange(1, 1 + out.size, dtype=out.dtype).reshape(out.shape))
        results.append((out.numpy(), lunar.backend.backend.to_device(x.grad, "cpu")))
    assert value == values
    for actual, expected in zip(*results, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", ["float64", "bool"])
@pytest.mark.parametrize("name", ["gather", "scatter", "nll_loss", "cross_entropy", "CrossEntropy"])
def test_index_array_must_have_an_integer_dtype(lunar, ops_device, name, dtype):
    """Converting an index array for backward must not turn 1.5 or True into the index 1."""
    call, shape = _INDEXED[name]
    x = lunar.Tensor(np.ones((3, 4)), requires_grad=True)
    index = lunar.backend.backend.xp.asarray(np.reshape([0, 1.5, 1], shape), dtype=dtype)
    errors = (IndexError, TypeError)
    if dtype == "float64" and name in ("cross_entropy", "CrossEntropy"):
        errors = ValueError  # floats are class probabilities, here in the wrong shape (D-189)
    with pytest.raises(errors, match="integer"):
        call(lunar.ops, x, index)


@pytest.mark.parametrize("mode", ["no_grad", "checkpoint", "nested-checkpoint"])
@pytest.mark.parametrize("name", _INDEXED)
def test_index_tensor_hook_without_a_graph(lunar, ops_device, name, mode):
    """The hook runs once per forward pass, so once more in each recomputation of a checkpoint."""
    from lunarlearn.core.tensor.utils import checkpoint

    call, shape = _INDEXED[name]
    values = np.random.default_rng(3).normal(size=(3, 4))
    index = lunar.Tensor(np.reshape([0, 2, 3], shape), dtype="int64")
    x = lunar.Tensor(values, requires_grad=True)
    expected = call(lunar.ops, x, index)
    expected.sum().backward()
    expected_grad, x.grad = x.grad, None

    seen = []
    index.register_activation_hook(lambda out: seen.append(out) or out * 0.5)

    def segment(x):
        return call(lunar.ops, x, index)

    if mode == "no_grad":
        with lunar.backend.backend.no_grad():
            out = segment(x)
        recomputations = 0
    elif mode == "checkpoint":
        out = checkpoint(segment, x)
        recomputations = 1
    else:
        # The inner segment runs without a graph and once more to build it.
        out = checkpoint(lambda x: checkpoint(segment, x), x)
        recomputations = 2
    assert len(seen) == 1
    np.testing.assert_array_equal(out.numpy(), 0.5 * expected.numpy())
    assert out.requires_grad is (mode != "no_grad")
    if out.requires_grad:
        out.sum().backward()
        assert_close_torch(x.grad, to_torch(0.5 * expected_grad))
    assert len(seen) == 1 + recomputations


# ======================================================
# Coefficients, repeats and slice bounds read again in backward (K-686, K-687, D-149)
# ======================================================
_COEFFICIENT_INPUT = np.array([[0.5, -2.0, 1.5, -0.25], [-1.0, 3.0, 0.75, 2.0], [0.1, 0.2, -0.3, 0.4]])
_FOCAL_TARGET = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])


def _torch_renorm(x, order):
    norms = torch.linalg.vector_norm(x, order, dim=1, keepdim=True)
    return torch.where(norms > 0.5, x * 0.5 / norms, x)


def _torch_log_softmax(x, epsilon):
    shifted = x - x.amax(1, keepdim=True)
    return shifted - (shifted.exp() + epsilon).sum(1, keepdim=True).log()


def _torch_focal(x, gamma):
    losses = torch.nn.functional.binary_cross_entropy_with_logits(x, to_torch(_FOCAL_TARGET, dtype=x.dtype), reduction="none")
    return ((1 - torch.exp(-losses)) ** gamma * losses).mean()


def _focal_of(ops, x, gamma):
    return ops.focal(x, type(x)(_FOCAL_TARGET), gamma=gamma)


# A coefficient that backward needs: the call, its reference and pairs of a value and its replacement.
# The orders 1, 2, 3 and inf and a zero epsilon have branches of their own in backward.
_ORDERS = [(1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (3.0, 2.0), (3.0, np.inf), (np.inf, 3.0), (np.inf, 1.0), (1.0, np.inf)]
_COEFFICIENTS = {
    "norm": (
        lambda ops, x, v: ops.norm(x, ord=v, axis=1, eps=0), lambda x, v: torch.linalg.vector_norm(x, v, dim=1), _ORDERS,
    ),
    "renorm": (lambda ops, x, v: ops.renorm(x, p=v, dim=1, maxnorm=0.5), _torch_renorm, _ORDERS),
    "log_softmax": (
        lambda ops, x, v: ops.log_softmax(x, axis=1, epsilon=v), _torch_log_softmax, [(0.5, 0.0), (0.0, 0.5)],
    ),
    "elu": (lambda ops, x, v: ops.elu(x, alpha=v), torch.nn.functional.elu, [(0.5, 2.0), (2.0, 0.0)]),
    "focal": (_focal_of, _torch_focal, [(2.0, 0.5), (0.5, 3.0)]),
}


def _coefficient_cases(kinds):
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name, (_, _, values) in _COEFFICIENTS.items():
            for kind in kinds + (("cupy",) if device == "gpu" else ()):
                for value, changed in values:
                    yield pytest.param(
                        device, name, kind, value, changed, marks=marks, id=f"{device}-{name}-{kind}-{value}-{changed}"
                    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("ops_device", "name", "kind", "value", "changed"),
    list(_coefficient_cases(("number", "numpy"))), indirect=["ops_device"],
)
def test_coefficient_of_any_type_is_read_once(lunar, ops_device, name, kind, value, changed, dtype):
    """K-686: a NumPy number or an array without axes acts like the Python number it holds in forward."""
    from lunarlearn.core.backend import backend

    call, reference, _ = _COEFFICIENTS[name]
    lunar.set_dtype(dtype)
    ref_x = to_torch(_COEFFICIENT_INPUT.astype(dtype), requires_grad=True)
    ref = reference(ref_x, value)
    upstream = np.random.default_rng(4).normal(size=ref.shape).astype(dtype)
    ref.backward(to_torch(upstream))
    argument = np.float64(value) if kind == "number" else (np if kind == "numpy" else backend.xp).array(value)
    results = []
    for coefficient in (value, argument):
        x = lunar.Tensor(_COEFFICIENT_INPUT, dtype=dtype, requires_grad=True)
        out = call(lunar.ops, x, coefficient)
        if backend.is_array(coefficient):
            coefficient[...] = changed
        out.backward(backend.xp.asarray(upstream))
        assert out.dtype == x.grad.dtype == dtype
        results.append((out.numpy(), backend.to_device(x.grad, "cpu")))
    for actual, expected, oracle in zip(results[1], results[0], (ref, ref_x.grad), strict=True):
        assert_close_torch(expected, oracle)
        np.testing.assert_array_equal(actual, expected)


def _torch_elu(x, alpha):
    return torch.where(x > 0, x, alpha * torch.expm1(x))


@pytest.mark.parametrize("shape", [(4,), (3, 1), (3, 4)], ids=str)
@pytest.mark.parametrize(("name", "reference"), [("elu", _torch_elu), ("focal", _torch_focal)])
def test_coefficients_with_axes_can_change(lunar, ops_device, name, reference, shape):
    """One alpha or gamma for each column, row or element."""
    from lunarlearn.core.backend import backend

    call = _COEFFICIENTS[name][0]
    values = np.random.default_rng(6).uniform(0.5, 2.5, size=shape)
    ref_x = to_torch(_COEFFICIENT_INPUT, requires_grad=True)
    ref = reference(ref_x, to_torch(values))
    upstream = np.random.default_rng(4).normal(size=ref.shape)
    ref.backward(to_torch(upstream))
    x = lunar.Tensor(_COEFFICIENT_INPUT, requires_grad=True)
    coefficient = backend.xp.array(values)
    out = call(lunar.ops, x, coefficient)
    np.testing.assert_array_equal(backend.to_device(coefficient, "cpu"), values)
    coefficient[...] = 7
    out.backward(backend.xp.asarray(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("shape", [(4,), (3, 4)], ids=str)
def test_changed_gamma_keeps_the_gradient_of_the_target(lunar, ops_device, shape):
    """Backward reads gamma again also when only the target of focal needs a gradient."""
    from lunarlearn.core.backend import backend

    values = np.random.default_rng(6).uniform(0.5, 2.5, size=shape)
    ref_target = to_torch(_FOCAL_TARGET, requires_grad=True)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        to_torch(_COEFFICIENT_INPUT), ref_target, reduction="none"
    )
    ((1 - torch.exp(-losses)) ** to_torch(values) * losses).mean().backward()
    target = lunar.Tensor(_FOCAL_TARGET, requires_grad=True)
    gamma = backend.xp.array(values)
    out = lunar.ops.focal(lunar.Tensor(_COEFFICIENT_INPUT), target, gamma=gamma)
    gamma[...] = 7
    out.backward()
    assert_close_torch(target.grad, ref_target.grad)


@pytest.mark.parametrize("convert", [np.ndarray.tolist, np.array], ids=["list", "array"])
def test_elu_accepts_input_that_is_not_a_tensor(lunar, ops_device, convert):
    """The check whether alpha must be copied runs before the elementwise operation creates a tensor."""
    alpha = np.array([0.5, 1.0, 2.0, 3.0])
    out = lunar.ops.elu(convert(_COEFFICIENT_INPUT), lunar.backend.backend.xp.asarray(alpha))
    assert_close_torch(out, _torch_elu(to_torch(_COEFFICIENT_INPUT), to_torch(alpha)))


@pytest.mark.parametrize("name", ["elu", "focal"])
def test_coefficients_are_copied_only_for_backward(lunar, name):
    """K-649 for alpha and gamma: one copy of an array with gradients and none without them."""
    from lunarlearn.core.backend import backend

    copies = []

    class Coefficients(np.ndarray):
        def copy(self, *args, **kwargs):
            copies.append(1)
            return np.array(self, *args, **kwargs)

    call = _COEFFICIENTS[name][0]
    for tracked in (False, True):
        x = lunar.Tensor(_COEFFICIENT_INPUT, requires_grad=tracked)
        for grad_mode in (backend.no_grad, backend.enabled_grad):
            copies.clear()
            with grad_mode():
                out = call(lunar.ops, x, np.array([0.5, 1.0, 2.0, 3.0]).view(Coefficients))
            assert out.requires_grad == (tracked and grad_mode is backend.enabled_grad)
            assert len(copies) == out.requires_grad


@pytest.mark.parametrize("changed", [(3, 1, 2), (1, 1, 1), (4, 4, 0)], ids=str)
@pytest.mark.parametrize("container", [list, tuple])
def test_changed_repeats_in_a_sequence_keep_the_gradient(lunar, ops_device, container, changed):
    """K-687: a copy of the list still holds the arrays of the caller."""
    counts = (1, 3, 2)
    arrays = [np.array(count) for count in counts]
    x = lunar.Tensor(_COEFFICIENT_INPUT, requires_grad=True)
    ref_x = to_torch(_COEFFICIENT_INPUT, requires_grad=True)
    out = lunar.ops.repeat(x, container(arrays), axis=0)
    ref = ref_x.repeat_interleave(torch.tensor(counts), 0)
    for array, value in zip(arrays, changed, strict=True):
        array[...] = value
    upstream = np.random.default_rng(4).normal(size=ref.shape)
    out.backward(lunar.backend.backend.xp.asarray(upstream))
    ref.backward(to_torch(upstream))
    assert_close_torch(out, ref)
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("kind", ["python", "numpy", "numpy-0d", "numpy-1d", "device-0d", "device-1d"])
def test_repeats_have_the_same_types_with_and_without_gradient(lunar, ops_device, container, kind):
    xp = lunar.backend.backend.xp
    convert = {
        "python": int, "numpy": np.int64, "numpy-0d": np.array, "numpy-1d": lambda v: np.array([v]),
        "device-0d": xp.array, "device-1d": lambda v: xp.array([v]),
    }[kind]
    results = []
    for requires_grad in (False, True):
        x = lunar.Tensor(_COEFFICIENT_INPUT, requires_grad=requires_grad)
        try:
            results.append(lunar.ops.repeat(x, container(map(convert, (1, 3, 2))), axis=0).shape)
        except (TypeError, ValueError) as exc:
            results.append(type(exc))
    assert results[0] == results[1]
    if kind in ("python", "numpy", "numpy-0d"):
        assert results[0] == (6, 4)


# The index built from the bounds, and the bounds. Each case changes one part of the slice.
_SLICED = np.random.default_rng(8).normal(size=(7, 6))
_SLICES = {
    "start": (lambda a: slice(a, None), (2,), (3,)),
    "stop": (lambda b: slice(None, b), (4,), (3,)),
    "step": (lambda c: slice(None, None, c), (2,), (3,)),
    "both": (lambda a, b: slice(a, b), (1, 4), (2, 5)),
    "negative": (lambda a, b: slice(a, b), (-4, -1), (-5, -2)),
    "all": (lambda a, b, c: slice(a, b, c), (1, 6, 2), (2, 7, 2)),
    "reversed": (lambda a, c: slice(a, None, c), (5, -2), (4, -2)),
    "column": (lambda a, b: (slice(None), slice(a, b)), (1, 4), (2, 5)),
    "after-ellipsis": (lambda a, b: (Ellipsis, slice(a, b)), (1, 4), (2, 5)),
    "with-integer": (lambda a, b: (1, slice(a, b)), (1, 4), (2, 5)),
    "with-array": (lambda a, b: (slice(a, b), np.array([0, 2, 0])), (1, 4), (2, 5)),
}


def _slice_cases():
    for device, marks in (("cpu", []), ("gpu", [pytest.mark.gpu])):
        for name in _SLICES:
            for kind in ("numpy",) if device == "cpu" else ("numpy", "cupy"):
                yield pytest.param(device, name, kind, marks=marks, id=f"{device}-{name}-{kind}")


@pytest.mark.parametrize(("ops_device", "name", "kind"), list(_slice_cases()), indirect=["ops_device"])
def test_changed_slice_bounds_keep_the_gradient(lunar, ops_device, name, kind):
    """K-687: moving both bounds keeps the shape, so the gradient went to other elements without an error."""
    from lunarlearn.core.backend import backend

    build, values, changed = _SLICES[name]
    expected = _SLICED[build(*values)]
    upstream = np.random.default_rng(4).normal(size=expected.shape)
    gradient = np.zeros_like(_SLICED)
    np.add.at(gradient, build(*values), upstream)
    bounds = [(np if kind == "numpy" else backend.xp).array(value) for value in values]
    x = lunar.Tensor(_SLICED, requires_grad=True)
    out = x[build(*bounds)]
    for bound, value in zip(bounds, changed, strict=True):
        bound[...] = value
    out.backward(backend.xp.asarray(upstream))
    np.testing.assert_array_equal(out.numpy(), expected)
    np.testing.assert_allclose(backend.to_device(x.grad, "cpu"), gradient, rtol=1e-15)


@pytest.mark.parametrize("bound", [np.array(1.0), np.array(True), np.array([1])], ids=["float", "bool", "with-axis"])
def test_array_as_slice_bound_holds_one_integer(lunar, ops_device, bound):
    x = lunar.Tensor(_SLICED, requires_grad=True)
    for index in (slice(bound, None), slice(None, bound), slice(None, None, bound)):
        with pytest.raises(TypeError):
            x[index]


# ======================================================
# Epsilon with axes and types of slice bounds (K-690, K-691, D-151)
# ======================================================
_EPSILON_LABELS = np.array([2, 1, 3])
_EPSILON_CALLS = {
    "log_softmax": _COEFFICIENTS["log_softmax"][:2],
    "cross_entropy": (
        lambda ops, x, v: ops.cross_entropy(x, ops._array_module(x).asarray(_EPSILON_LABELS), epsilon=v),
        lambda x, v: -_torch_log_softmax(x, v)[torch.arange(3), torch.tensor(_EPSILON_LABELS)].mean(),
    ),
}


# With epsilon 0 the probabilities sum to 1, so the additional term of the peak is zero up to
# rounding. Reading a positive value too late is therefore harmless, but zero loses that term.
@pytest.mark.parametrize(
    ("value", "changed"),
    [(0.5, 0.0), (0.0, 0.5)],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(1,), (1, 1)], ids=str)
@pytest.mark.parametrize("name", _EPSILON_CALLS)
def test_changed_epsilon_with_axes_keeps_the_gradient(lunar, ops_device, name, shape, dtype, value, changed):
    """K-691: backward chose its formula by the value that epsilon had after the change."""
    from lunarlearn.core.backend import backend

    call, reference = _EPSILON_CALLS[name]
    lunar.set_dtype(dtype)
    ref_x = to_torch(_COEFFICIENT_INPUT.astype(dtype), requires_grad=True)
    ref = reference(ref_x, value)
    upstream = np.asarray(np.random.default_rng(4).normal(size=ref.shape), dtype=dtype)
    ref.backward(to_torch(upstream))
    results = []
    for epsilon in (value, backend.xp.full(shape, value, dtype=dtype)):
        x = lunar.Tensor(_COEFFICIENT_INPUT, dtype=dtype, requires_grad=True)
        out = call(lunar.ops, x, epsilon)
        if backend.is_array(epsilon):
            epsilon[...] = changed
        out.backward(backend.xp.asarray(upstream))
        results.append((out, x.grad))
    for actual, expected, oracle in zip(results[1], results[0], (ref, ref_x.grad), strict=True):
        assert_close_torch(expected, oracle)
        assert_close_torch(actual, oracle)


@pytest.mark.parametrize("name", _EPSILON_CALLS)
def test_epsilon_is_copied_only_for_backward(lunar, name):
    from lunarlearn.core.backend import backend

    copies = []

    class Epsilon(np.ndarray):
        def copy(self, *args, **kwargs):
            copies.append(1)
            return np.array(self, *args, **kwargs)

    for tracked in (False, True):
        x = lunar.Tensor(_COEFFICIENT_INPUT, requires_grad=tracked)
        for grad_mode in (backend.no_grad, backend.enabled_grad):
            copies.clear()
            with grad_mode():
                out = _EPSILON_CALLS[name][0](lunar.ops, x, np.array([0.5]).view(Epsilon))
            assert out.requires_grad == (tracked and grad_mode is backend.enabled_grad)
            assert len(copies) == out.requires_grad


# One wrong bound next to correct ones, so a check that skips one position is found.
_BOUND_POSITIONS = {
    "start": lambda v: slice(v, 5, 2), "stop": lambda v: slice(0, v, 1), "step": lambda v: slice(0, 5, v),
    "only-start": lambda v: slice(v, None), "only-stop": lambda v: slice(None, v), "only-step": lambda v: slice(None, None, v),
}
_BOUND_PLACES = {
    "alone": lambda index: index,
    "tuple": lambda index: (slice(None), index),
    "after-ellipsis": lambda index: (Ellipsis, index),
    "with-array": lambda index: (index, np.array([0, 2, 0])),
}


@pytest.mark.parametrize("bound", [1.7, 1.0, np.float64(1.7), np.True_], ids=["1.7", "1.0", "float64", "numpy-bool"])
@pytest.mark.parametrize("place", _BOUND_PLACES)
@pytest.mark.parametrize("position", _BOUND_POSITIONS)
def test_slice_bounds_must_be_integers(lunar, ops_device, position, place, bound):
    """K-690: CuPy cut the fraction, so x[1.7:] was x[1:] on the GPU and an error on the CPU."""
    index = _BOUND_PLACES[place](_BOUND_POSITIONS[position](bound))
    for requires_grad in (False, True):
        with pytest.raises(TypeError):
            lunar.Tensor(_SLICED, requires_grad=requires_grad)[index]


# Accepted bounds and the same slice written with Python integers.
_ACCEPTED_BOUNDS = {
    "numpy": (slice(np.int64(1), np.int8(6), np.uint8(2)), slice(1, 6, 2)),
    "numpy-negative": (slice(np.int64(-2), np.int32(-7), np.int8(-2)), slice(-2, -7, -2)),
    "numpy-0d": (slice(np.array(1), np.array(6), np.array(2)), slice(1, 6, 2)),
    "mixed": (slice(1, np.array(6), np.int64(2)), slice(1, 6, 2)),
    "none": (slice(None, None, None), slice(0, 7, 1)),
    "none-reversed": (slice(None, None, np.int64(-1)), slice(6, -8, -1)),
    "true-start": (slice(True, None), slice(1, None)),
    "true-stop": (slice(None, True), slice(None, 1)),
    "true-step": (slice(None, None, True), slice(None, None, 1)),
    "false-start": (slice(False, 4), slice(0, 4)),
    "false-stop": (slice(None, False), slice(None, 0)),
}


@pytest.mark.parametrize("place", _BOUND_PLACES)
@pytest.mark.parametrize("name", _ACCEPTED_BOUNDS)
def test_accepted_slice_bounds_equal_python_integers(lunar, ops_device, name, place):
    from lunarlearn.core.backend import backend

    given, plain = map(_BOUND_PLACES[place], _ACCEPTED_BOUNDS[name])
    expected = _SLICED[plain]
    upstream = np.random.default_rng(4).normal(size=expected.shape)
    gradient = np.zeros_like(_SLICED)
    np.add.at(gradient, plain, upstream)
    x = lunar.Tensor(_SLICED, requires_grad=True)
    out = x[given]
    out.backward(backend.xp.asarray(upstream))
    np.testing.assert_array_equal(out.numpy(), expected)
    np.testing.assert_allclose(backend.to_device(x.grad, "cpu"), gradient, rtol=1e-15)
