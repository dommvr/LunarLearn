import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import BytesIO, TextIOWrapper
from operator import add, mul, neg
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch


@pytest.mark.parametrize(
    ("data", "dtype", "torch_dtype"),
    [
        (0.1, None, torch.float64),
        ([[0.1, -0.3]], None, torch.float64),
        (np.array([0.1, 0.3], dtype=np.float32), None, torch.float64),
        ([], None, torch.float64),
        ([0.1, -0.3], "float32", torch.float32),
        ([-2, 100001], np.dtype("int32"), torch.int32),
    ],
    ids=["scalar", "list", "numpy", "empty", "float32", "int32"],
)
def test_tensor_creation(lunar, data, dtype, torch_dtype):
    actual = lunar.Tensor(data, dtype=dtype)
    expected = torch.tensor(data, dtype=torch_dtype)

    assert actual.dtype == expected.numpy().dtype
    assert actual.shape == tuple(expected.shape)
    assert actual.ndim == expected.ndim
    assert actual.size == expected.numel()
    assert actual.requires_grad is expected.requires_grad
    assert actual.grad is None
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("dtype", [">f4", ">i8", ">c8"])
@pytest.mark.parametrize("explicit", [False, True])
def test_tensor_foreign_byte_order(ops_backend, dtype, explicit):
    from lunarlearn.core import Tensor

    values = [[1 + 2j, -7j]] if dtype == ">c8" else [[1, -7]]
    source = np.array(values, dtype=dtype)
    original = source.tobytes()
    native = source.astype(source.dtype.newbyteorder("="))
    # The default real dtype discards imaginary parts, just as for native arrays.
    actual = Tensor(source, dtype=source.dtype if explicit else None)
    expected = native if explicit else native.real.astype(ops_backend.DTYPE)
    assert source.tobytes() == original
    assert source.dtype == np.dtype(dtype)
    assert actual.device == ops_backend.get_device()
    assert actual.dtype.isnative
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("data", ["array", "list", "scalar"])
@pytest.mark.parametrize("dtype", [">f4", ">i8"])
def test_tensor_foreign_byte_order_string(ops_backend, data, dtype):
    from lunarlearn.core import Tensor

    # The dtype may also arrive as a string, e.g. from a config file.
    values = {"array": np.array([1, -7], dtype=dtype), "list": [1, -7], "scalar": -7}[data]
    actual = Tensor(values, dtype=dtype)
    assert actual.dtype.isnative
    assert actual.dtype == np.dtype(dtype).newbyteorder("=")
    np.testing.assert_array_equal(actual.numpy(), np.asarray(values, dtype=dtype))


def test_complex_tensor_rejects_tracking_state(ops_backend):
    from lunarlearn.core import Tensor

    x = Tensor([1 + 2j, -3j], dtype="complex128")
    with pytest.raises(ValueError, match="(?i)complex"):
        x.load_state_dict({"data": np.array([5j, 6.0]), "requires_grad": True})
    assert x.requires_grad is False
    np.testing.assert_array_equal(x.numpy(), [1 + 2j, -3j])


@pytest.mark.parametrize(
    "value,dtype,error",
    [(300, "uint8", OverflowError), (2**40, "int32", OverflowError), (1 + 2j, "float64", TypeError)],
)
def test_invalid_scalar_casts(lunar, value, dtype, error):
    from lunarlearn.core.tensor.utils import ensure_tensor

    with pytest.raises((RuntimeError, TypeError)):
        torch.tensor(value, dtype=getattr(torch, dtype))
    like = lunar.Tensor(0, dtype=dtype)
    with pytest.raises(error):
        lunar.Tensor(value, dtype=dtype)
    with pytest.raises(error):
        ensure_tensor(value, dtype=dtype)
    with pytest.raises(error):
        ensure_tensor(value, dtype=dtype, like=like)


@pytest.mark.parametrize(
    "value,dtype",
    [
        (np.int64(300), "uint8"),
        ([300], "uint8"),
        ([[0, 255], [3, 300]], "uint8"),
        ([0, 2**40], "int32"),
    ],
)
def test_integer_constructor_overflow(lunar, value, dtype):
    with pytest.raises(RuntimeError, match="overflow"):
        torch.tensor(value, dtype=getattr(torch, dtype))
    with pytest.raises(OverflowError):
        lunar.Tensor(value, dtype=dtype)


@pytest.mark.parametrize(
    "value",
    [
        -1,
        pytest.param(np.int64(-1)),
        pytest.param([-1]),
    ],
    ids=["python", "numpy", "list"],
)
def test_uint8_rejects_negative_input(lunar, value):
    # K-213 requires a strict range check even though torch wraps -1 to 255.
    with pytest.raises(OverflowError):
        lunar.Tensor(value, dtype="uint8")


@pytest.mark.parametrize("value", [np.array(300), np.array([[-1, 0], [255, 300]])])
def test_explicit_array_cast_wraps(lunar, value):
    actual = lunar.Tensor(value, dtype="uint8")
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual.data, value.astype(np.uint8))


@pytest.mark.parametrize(
    "values", [[2, 1 + 2j], (2, 1 + 2j), [[2, 3], [4, 1 + 2j]]],
    ids=["list", "tuple", "nested"],
)
@pytest.mark.parametrize(
    "dtype",
    [
        "complex64",
        None,
        "float32",
        "float64",
        "int64",
    ],
)
def test_complex_sequence_constructor(lunar, values, dtype):
    if dtype == "complex64":
        actual = lunar.Tensor(values, dtype=dtype)
        assert actual.dtype == np.complex64
        assert_close_torch(actual, torch.tensor(values, dtype=torch.complex64))
        return

    # LunarLearn defaults to the real backend dtype, whereas torch infers complex.
    if dtype is not None:
        with pytest.raises(TypeError):
            torch.tensor(values, dtype=getattr(torch, dtype))
    with pytest.raises(TypeError):
        lunar.Tensor(values, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_complex_array_cast_warns(lunar, dtype):
    data = np.array([1 + 2j, -3j])
    with pytest.warns(np.exceptions.ComplexWarning):
        actual = lunar.Tensor(data, dtype=dtype)
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual.data, data.real.astype(dtype))


@pytest.mark.parametrize("entry", ["constructor", "method", "assignment"])
def test_complex_tensor_rejects_grad_tracking(lunar, entry):
    values = [0.3 + 0.7j]
    if entry == "constructor":
        with pytest.raises(ValueError, match="(?i)complex"):
            lunar.Tensor(values, dtype="complex64", requires_grad=True)
        return

    x = lunar.Tensor(values, dtype="complex64")
    with pytest.raises(ValueError, match="(?i)complex"):
        if entry == "method":
            x.requires_grad_()
        else:
            x.requires_grad = True
    assert not x.requires_grad


@pytest.mark.parametrize("intermediate", [False, True], ids=["output", "intermediate"])
def test_backward_rejects_complex_path(lunar, intermediate):
    values = np.array([0.25, 2.0])
    x = lunar.Tensor(values, requires_grad=True)
    z = x * lunar.Tensor(1j, dtype="complex128")
    assert_close_torch(z, to_torch(values) * 1j)
    out = lunar.ops.abs(z).sum() if intermediate else z
    with pytest.raises(RuntimeError, match="(?i)complex"):
        out.backward(np.ones_like(out.data))


def test_complex_scalar_in_real_loss(lunar):
    # Once the scalar is promoted, K-109 must still reject the complex intermediate.
    values = np.array([0.25, 2.0])
    x = lunar.Tensor(values, requires_grad=True)
    loss = lunar.ops.abs(x * 1j).sum()
    assert_close_torch(loss, torch.abs(to_torch(values) * 1j).sum())
    with pytest.raises(RuntimeError, match="(?i)complex"):
        loss.backward()


@pytest.mark.parametrize("field", ["data", "grad"])
def test_tracked_tensor_rejects_complex_state(lunar, field):
    x = lunar.Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError, match="(?i)complex"):
        x.load_state_dict({field: np.array([1j, 2.0])})
    np.testing.assert_array_equal(x.data, [1.0, 2.0])
    assert x.grad is None


@pytest.mark.parametrize(
    "path", ["astype", "to", "concatenate", "checkpoint", "upstream", "leaf", "assigned data"]
)
@pytest.mark.filterwarnings("ignore:Casting complex values")
def test_backward_rejects_every_complex_path(lunar, path):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([0.25, 2.0], requires_grad=True)
    other = lunar.Tensor([1.0, 3.0], requires_grad=True)
    upstream = np.array([1j, 2.0])
    factor = lunar.Tensor(upstream, dtype="complex128")
    with pytest.raises(RuntimeError, match="(?i)complex"):
        if path == "upstream":
            (x * other).backward(upstream)
        elif path == "leaf":
            x.backward(upstream)
        else:
            if path == "astype":
                # The result is real again, so only the intermediate tensors are complex.
                out = lunar.ops.abs(x.astype("complex128") * factor)
            elif path == "to":
                out = lunar.ops.abs(x.to(dtype="complex128") * factor)
            elif path == "concatenate":
                out = lunar.ops.abs(lunar.ops.concatenate([x, factor]))[:2]
            elif path == "checkpoint":
                out = checkpoint(lambda value: lunar.ops.abs(value * factor), x)
            else:
                x.data = upstream
                out = lunar.ops.abs(x)
            (out * 2.0).backward(np.ones(2))
    assert x.grad is None


@pytest.mark.parametrize("site", ["leaf", "intermediate", "parameter", "checkpoint"])
@pytest.mark.parametrize(
    "result", ["none", "real", "complex"]
)
def test_gradient_hook_result(lunar, ops_backend, site, result):
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.core.tensor import checkpoint

    values = np.array([0.5, 2.0])
    ref = to_torch(values, requires_grad=True)
    if site == "parameter":
        x = lunar.Parameter(values)
        ref = torch.nn.Parameter(ref)
    else:
        x = lunar.Tensor(values, requires_grad=True)

    calls = []

    def hook(grad):
        calls.append(grad)
        if result == "none":
            return None
        return grad * (1j if result == "complex" else -3)

    def segment(value, register):
        hidden = value * 2
        if site in ("intermediate", "checkpoint"):
            register(hidden, hook)
        return hidden * hidden

    if site in ("leaf", "parameter"):
        x.register_grad_hook(hook)
        ref.register_hook(hook)
    if site == "checkpoint":
        actual = checkpoint(segment, x, lunar.Tensor.register_grad_hook)
        expected = torch_checkpoint(segment, ref, torch.Tensor.register_hook, use_reentrant=False)
    else:
        actual = segment(x.to_compute() if site == "parameter" else x, lunar.Tensor.register_grad_hook)
        expected = segment(ref, torch.Tensor.register_hook)
    assert_close_torch(actual, expected)
    if result == "complex":
        with pytest.raises(RuntimeError, match="changed the type"):
            expected.sum().backward()
        with pytest.raises(RuntimeError):
            actual.sum().backward()
        assert x.grad is ref.grad is None
    else:
        expected.sum().backward()
        actual.sum().backward()
        assert_close_torch(x.grad, ref.grad)
    assert len(calls) == 2
    assert_close_torch(calls[1], calls[0])


@pytest.mark.parametrize("real_first", [False, True], ids=["first", "middle"])
def test_gradient_hook_rejects_complex_before_next_hook(lunar, ops_backend, real_first):
    x = lunar.Tensor([0.5, 2.0], requires_grad=True)
    ref = to_torch(x, requires_grad=True)
    calls = []

    def restore_real(grad):
        calls.append(grad)
        return abs(grad)

    for register in (ref.register_hook, x.register_grad_hook):
        if real_first:
            register(lambda grad: grad * 3)
        register(lambda grad: grad * 1j)
        register(restore_real)

    with pytest.raises(RuntimeError, match="changed the type"):
        (ref * 2).sum().backward()
    with pytest.raises(RuntimeError, match="complex"):
        (x * 2).sum().backward()
    assert not calls
    assert x.grad is ref.grad is None


def test_complex_list_to_bool(lunar, ops_backend):
    values = [1j, 0]
    actual = lunar.Tensor(values, dtype="bool")
    assert actual.dtype == np.bool_
    assert_close_torch(actual, torch.tensor(values, dtype=torch.bool))


def test_complex_unsigned_sequence(lunar, ops_backend):
    values = [2, 1j]
    with pytest.raises(TypeError):
        torch.tensor(values, dtype=torch.uint8)
    with pytest.raises(TypeError):
        lunar.Tensor(values, dtype="uint8")


def test_rejected_complex_pass_changes_no_gradient(lunar):
    x = lunar.Tensor([0.25, 2.0], requires_grad=True)
    other = lunar.Tensor([1.0, 3.0], requires_grad=True)
    calls = []
    other.register_grad_hook(calls.append)
    for parts in ([lunar.ops.abs(x * 1j), other * 2.0], [other * 2.0, lunar.ops.abs(x * 1j)]):
        with pytest.raises(RuntimeError, match="(?i)complex"):
            (parts[0] + parts[1]).sum().backward()
        assert x.grad is None and other.grad is None and not calls


@pytest.mark.parametrize(
    "value,dtype",
    [
        ([-129, 0], "int8"),
        ((np.int64(300), 0), "uint8"),
        # NumPy infers float64 for this mix, which cannot hold 2**64 - 1 exactly.
        ([np.uint64(2**64 - 1), np.int64(-1)], "int64"),
        ([0.5, np.int64(300)], "uint8"),
    ],
    ids=["lower bound", "tuple", "mixed integers", "float"],
)
def test_integer_sequence_overflow(lunar, value, dtype):
    with pytest.raises((RuntimeError, ValueError), match="(?i)overflow"):
        torch.tensor(value, dtype=getattr(torch, dtype))
    with pytest.raises(OverflowError):
        lunar.Tensor(value, dtype=dtype)


@pytest.mark.parametrize(
    "value,dtype",
    [
        ([np.uint64(2**53 + 1), np.int64(-1)], "int64"),
        ([-128, 127], "int8"),
        ([[], []], "int64"),
        ([0.5, -2.7], "int32"),
    ],
    ids=["mixed integers", "bounds", "empty", "float"],
)
def test_integer_sequence_matches_torch(lunar, value, dtype):
    expected = torch.tensor(value, dtype=getattr(torch, dtype)).numpy()
    actual = lunar.Tensor(value, dtype=dtype)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual.data, expected)


@pytest.mark.parametrize(
    "encoding",
    [
        pytest.param("cp1250"),
        pytest.param("cp1252"),
        "utf-8",
    ],
)
def test_visualize_shared_subgraph(lunar, encoding):
    x = lunar.Tensor([1.0, 2.0], requires_grad=True)
    shared = x * x
    root = shared + (-shared)
    with TextIOWrapper(BytesIO(), encoding=encoding, errors="strict") as stream:
        with redirect_stdout(stream):
            root.visualize(mode="text")
        stream.flush()
        tree = stream.buffer.getvalue().decode(encoding)

    lines = tree.splitlines()
    assert lines[0].startswith("Tensor(") and "<- add" in lines[0]
    assert sum("<- multiply" in line for line in lines) == 2
    assert any(line.startswith("    Tensor(") for line in lines)
    assert "(already visited)" in tree
    if encoding == "utf-8":
        assert "↳ (already visited)" in tree


@pytest.mark.parametrize("requires_grad", [False, True])
def test_tensor_creation_obeys_no_grad(lunar, requires_grad):
    from lunarlearn.core.backend.backend import no_grad

    tracked = lunar.Tensor(0.1, requires_grad=requires_grad)
    assert tracked.requires_grad is requires_grad

    with no_grad():
        untracked = lunar.Tensor(0.1, requires_grad=requires_grad)
        assert not untracked.requires_grad
        assert_close_torch(untracked, torch.tensor(0.1, dtype=torch.float64))

    assert lunar.Tensor(0.1, requires_grad=True).requires_grad


def test_tensor_default_dtype_follows_runtime_setting(lunar):
    lunar.set_dtype("float32")

    assert lunar.Tensor(0.1).dtype == np.float32


@pytest.mark.gpu
@pytest.mark.parametrize("current", ["cpu", "gpu"])
def test_tensor_device_follows_input_or_current_backend(lunar, gpu, current):
    from lunarlearn.core.tensor.utils import ensure_tensor

    host = np.array([3.0])
    cuda = gpu.asarray(host)
    if current == "gpu":
        lunar.use_gpu(warmup=False)
    for data in (3.0, [3.0], host):
        x = lunar.Tensor(data)
        assert x.device == current
        assert x.item() == 3.0
    assert lunar.Tensor(cuda).device == "gpu"
    for device, source, module in (("cpu", cuda, np), ("gpu", host, gpu)):
        x = lunar.Tensor(source, dtype="float32", device=device)
        np.testing.assert_array_equal(x.numpy(), host)
        for result in (x, lunar.Tensor(x), x.clone(), x.detach(), x.all(), x.any()):
            assert result.device == device
            assert isinstance(result.data, module.ndarray)
            assert result.item()
        assert lunar.Tensor(x).dtype == np.float32
        assert ensure_tensor(host, like=x).device == device
        assert ensure_tensor(1, device=device).device == device
    assert lunar.get_device() == current


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_backward_rejects_gradient_from_another_device(lunar, gpu, device):
    x = lunar.Tensor([1.0], requires_grad=True, device=device)
    other = lunar.Tensor([2.0], device="gpu" if device == "cpu" else "cpu")
    for grad in (other, other.data):
        with pytest.raises(RuntimeError, match="same device.*cpu and gpu.*Tensor.to"):
            x.backward(grad)
        assert x.grad is None


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_transfer_keeps_gradient_path(lunar, device, checkpointed):
    from lunarlearn.core.tensor.utils import checkpoint

    def transfer(t):
        y = (t * 2).to(device=device, dtype="float32")
        assert y.device == device
        assert y.dtype == np.float32
        if device == "gpu":
            assert y.cuda() is y
        return y.cpu()

    values = np.array([[0.1, -2.0], [1.5, 0.3]])
    upstream = np.array([[0.3, -1.7], [2.4, 0.1]], dtype=np.float32)
    x = lunar.Tensor(values, requires_grad=True)
    ref = to_torch(values, requires_grad=True)
    # The reference runs on CPU. Device copies have the identity derivative.
    expected = (ref * 2).to(torch.float32).to("cpu", copy=True)
    actual = checkpoint(transfer, x) if checkpointed else transfer(x)
    assert actual.device == lunar.get_device() == "cpu"
    assert actual.requires_grad and not actual.is_leaf
    assert_close_torch(actual, expected)
    actual.backward(upstream)
    expected.backward(to_torch(upstream))
    assert isinstance(x.grad, np.ndarray)
    assert x.grad.dtype == x.dtype == np.float64
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.gpu
@pytest.mark.parametrize("source,other", [("cpu", "gpu"), ("gpu", "cpu")])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_gradient_through_operation_between_transfers(lunar, gpu, source, other, checkpointed):
    from lunarlearn.core.tensor.utils import checkpoint

    def round_trip(t):
        # Multiplication on the other device needs its upstream gradient there.
        return ((t * 2).to(other) * 3).to(source)

    values = np.array([0.75, -1.25, 2.5])
    upstream = np.array([1.5, 0.25, -0.5])
    xp = np if source == "cpu" else gpu
    x = lunar.Tensor(values, requires_grad=True, device=source)
    ref = to_torch(values, requires_grad=True)
    expected = (ref * 2).clone().mul(3).clone()
    actual = checkpoint(round_trip, x) if checkpointed else round_trip(x)
    assert actual.device == source
    assert_close_torch(actual, expected)
    actual.backward(xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert isinstance(x.grad, xp.ndarray)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.gpu
def test_cpu_copy_returns_gradient_to_gpu_source(lunar, gpu):
    values = np.array([3.0, -0.5])
    upstream = np.array([0.75, -1.25])
    x = lunar.Tensor(values, requires_grad=True)
    y = (x * 2).cuda().retain_grad()
    assert y.device == "gpu" and y.to("gpu") is y and y.to("CUDA") is y
    y.cpu().backward(upstream)

    ref = to_torch(values, requires_grad=True)
    expected = (ref * 2).to("cpu", copy=True)
    expected.retain_grad()
    expected.to("cpu", copy=True).backward(to_torch(upstream))
    assert isinstance(y.grad, gpu.ndarray)
    assert_close_torch(y.grad, expected.grad)
    assert_close_torch(x.grad, ref.grad)


@pytest.mark.parametrize("dtype", [np.int64, np.bool_])
def test_transfer_to_nondifferentiable_dtype_detaches(lunar, dtype):
    x = lunar.Tensor([1.5, -0.5, 0.0], requires_grad=True)
    actual = (x * 2).to(dtype=dtype)
    expected = (to_torch(x, requires_grad=True) * 2).to(torch.int64 if dtype is np.int64 else torch.bool)
    assert actual.dtype == dtype
    assert not actual.requires_grad and not actual._prev
    assert_close_torch(actual, expected)


def test_transfer_identity_and_invalid_device(lunar):
    x = lunar.Tensor([1.0], requires_grad=True)
    assert x.to() is x
    assert x.cpu() is x
    assert x.to("CPU", dtype="float64") is x
    with pytest.raises(ValueError, match="tpu"):
        x.to("tpu")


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
    assert set(actual._prev) == {left, right}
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


def test_check_grad_on_sum_of_squares(lunar):
    check_grad(_sum_of_squares, (np.array([2.0, -3.0, 0.5]),))


def test_tensor_helpers_on_negation(lunar):
    values = np.array([2.0, -3.0, 0.5])

    assert_close_torch(-lunar.Tensor(values), -to_torch(values))
    check_grad(neg, (values,))


@pytest.mark.parametrize("values", [0.1, [0.1, -0.3]])
def test_backward_with_explicit_gradient(lunar, values):
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    actual, expected = -x, -ref_x
    upstream = np.array(0.3 if x.ndim == 0 else [0.3, -0.7])

    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))

    assert_close_torch(x.grad, ref_x.grad)


def test_backward_requires_gradient_for_non_scalar_output(lunar):
    x = lunar.Tensor([0.1, -0.3], requires_grad=True)

    with pytest.raises(RuntimeError):
        (-x).backward()
    assert x.grad is None


def test_backward_rejects_mismatched_gradient_shape(lunar):
    x = lunar.Tensor([0.1, -0.3], requires_grad=True)
    ref_x = torch.tensor([0.1, -0.3], dtype=torch.float64, requires_grad=True)
    upstream = np.array([0.7])

    with pytest.raises(RuntimeError):
        (ref_x * ref_x).backward(to_torch(upstream))
    with pytest.raises((RuntimeError, ValueError)):
        (x * x).backward(upstream)
    assert x.grad is None


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param(lambda x: x + x, id="x-plus-x"),
        pytest.param(lambda x: x * x, id="x-times-x"),
        pytest.param(
            lambda x: x + x + x,
            id="x-plus-x-plus-x",
        ),
        pytest.param(
            lambda x: x.sum() + x.sum(),
            id="two-sums",
        ),
        pytest.param(
            lambda x: x.mean() + x.mean(),
            id="two-means",
        ),
        pytest.param(lambda x: (x * 0.3) - (x ** 2.1), id="shared-leaf-in-two-branches"),
    ],
)
def test_backward_accumulates_shared_leaf_contributions(lunar, expression):
    values = np.array([0.1, 0.3, 0.7])
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    actual, expected = expression(x), expression(ref_x)
    upstream = np.array([-0.3, 0.7, 1.1]) if expected.ndim else np.array(0.3)
    assert_close_torch(actual, expected)

    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref_x.grad)


def test_backward_accumulates_direct_and_indirect_paths(lunar):
    a = lunar.Tensor([0.1, -0.3], requires_grad=True)
    b = lunar.Tensor([0.7, 1.1], requires_grad=True)
    ref_a = to_torch([0.1, -0.3], requires_grad=True)
    ref_b = to_torch([0.7, 1.1], requires_grad=True)
    y = a + b
    ref_y = ref_a + ref_b
    upstream = np.array([0.3, -0.7])

    (y + a).backward(upstream.copy())
    (ref_y + ref_a).backward(to_torch(upstream))

    assert_close_torch(a.grad, ref_a.grad)
    assert_close_torch(b.grad, ref_b.grad)


def test_backward_does_not_share_gradients_between_tensors(lunar):
    a = lunar.Tensor([0.1, 0.3], requires_grad=True)
    b = lunar.Tensor([0.7, 1.1], requires_grad=True)
    upstream = np.array([0.3, -0.7])
    out = a + b
    out.retain_grad()
    out.backward(upstream)

    a.grad[0] = 9.1

    expected = np.array([0.3, -0.7])
    np.testing.assert_array_equal(b.grad, expected)
    np.testing.assert_array_equal(out.grad, expected)
    np.testing.assert_array_equal(upstream, expected)


def test_backward_does_not_mutate_shared_output_gradient(lunar):
    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    ref_x = to_torch([0.1, 0.3], requires_grad=True)
    out, ref_out = x + x, ref_x + ref_x
    out.retain_grad()
    ref_out.retain_grad()
    upstream = np.array([0.3, -0.7])
    ref_upstream = to_torch(upstream)

    out.backward(upstream)
    ref_out.backward(ref_upstream)

    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(out.grad, ref_out.grad)
    assert_close_torch(upstream, ref_upstream)


@pytest.mark.slow
def test_accumulation_order_is_deterministic_across_processes(lunar):
    # Cancellation makes different accumulation orders observable at float64 precision.
    script = """
import numpy as np
from lunarlearn.core import Tensor
from lunarlearn.core.tensor.ops import stack

graphs = []
for _ in range(4):
    x = Tensor([0.1, 0.3], requires_grad=True)
    weights = (1e16, -1e16, 0.1, 0.2, 0.3, -0.7, 1.1, 0.9)
    out = stack([x * weight for weight in weights])
    out.backward(np.ones(out.shape, dtype=np.float64))
    graphs.append(out)
    print(",".join(float(value).hex() for value in x.grad))
"""

    def run(_):
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.splitlines()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, range(8)))

    if any(len(lines) != 4 for lines in results):
        pytest.fail(f"Expected four gradient lines from each subprocess, got {results}")
    gradients = {line for lines in results for line in lines}
    assert len(gradients) == 1, sorted(gradients)


def test_backward_through_5000_operations(lunar):
    x = lunar.Tensor(0.1, requires_grad=True)
    ref_x = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    actual, expected = x, ref_x
    for _ in range(5000):
        actual = actual + 0.1
        expected = expected + 0.1

    assert_close_torch(actual, expected)
    expected.backward()
    actual.backward()

    assert_close_torch(x.grad, ref_x.grad)


def test_backward_broadcasts_across_leading_and_singleton_dimensions(lunar):
    a = np.array([[0.1], [0.3]])
    b = np.array([[[0.7, 1.1, 1.3]], [[-0.1, -0.3, -0.7]]])
    left = lunar.Tensor(a, requires_grad=True)
    right = lunar.Tensor(b, requires_grad=True)
    ref_left = to_torch(a, requires_grad=True)
    ref_right = to_torch(b, requires_grad=True)
    actual, expected = left * right, ref_left * ref_right
    upstream = np.arange(1, 13, dtype=np.float64).reshape(2, 2, 3) / 10

    assert_close_torch(actual, expected)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    assert_close_torch(left.grad, ref_left.grad)
    assert_close_torch(right.grad, ref_right.grad)
    check_grad(mul, (a, b))


@pytest.mark.parametrize("values", [0.1, [0.1, -0.3]])
def test_leaf_backward_accumulates_across_calls(lunar, values):
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    for weight in (0.3, 0.7):
        upstream = np.full(x.shape, weight)
        x.backward(upstream.copy())
        ref_x.backward(to_torch(upstream))

    assert_close_torch(x.grad, ref_x.grad)


def test_zero_grad_clears_accumulated_gradient(lunar):
    values = [0.1, 0.3]
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)

    for weight in (0.3, 0.7):
        (x * weight).sum().backward()
        (ref_x * weight).sum().backward()
    assert_close_torch(x.grad, ref_x.grad)

    x.zero_grad()
    ref_x.grad = None
    assert x.grad is None
    (x * 1.1).sum().backward()
    (ref_x * 1.1).sum().backward()
    assert_close_torch(x.grad, ref_x.grad)


def test_retain_grad_preserves_only_requested_intermediate_gradients(lunar):
    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    ref_x = to_torch([0.1, 0.3], requires_grad=True)
    kept, ref_kept = x * 0.3, ref_x * 0.3
    temporary, ref_temporary = -kept, -ref_kept
    kept.retain_grad()
    ref_kept.retain_grad()

    (temporary * 1.1).sum().backward()
    (ref_temporary * 1.1).sum().backward()

    assert_close_torch(kept.grad, ref_kept.grad)
    assert_close_torch(x.grad, ref_x.grad)
    assert temporary.grad is None
    with pytest.raises(RuntimeError):
        lunar.Tensor(0.1).retain_grad()


@pytest.mark.parametrize("left_requires_grad", [False, True])
@pytest.mark.parametrize("right_requires_grad", [False, True])
def test_requires_grad_toggle_and_propagation(lunar, left_requires_grad, right_requires_grad):
    from lunarlearn.core.backend.backend import no_grad

    a = lunar.Tensor(0.1)
    b = lunar.Tensor(0.3, requires_grad=True)
    ref_a = torch.tensor(0.1, dtype=torch.float64)
    ref_b = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    assert a.requires_grad_(left_requires_grad) is a
    assert b.requires_grad_(right_requires_grad) is b
    ref_a.requires_grad_(left_requires_grad)
    ref_b.requires_grad_(right_requires_grad)

    actual, expected = a * b, ref_a * ref_b
    assert actual.requires_grad is expected.requires_grad
    with no_grad(), torch.no_grad():
        assert (a * b).requires_grad is (ref_a * ref_b).requires_grad
    if expected.requires_grad:
        actual.backward()
        expected.backward()

    for tensor, ref in ((a, ref_a), (b, ref_b)):
        if ref.requires_grad:
            assert_close_torch(tensor.grad, ref.grad)
        else:
            assert tensor.grad is None


def test_detach_stops_gradient_to_original_graph(lunar):
    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    ref_x = to_torch([0.1, 0.3], requires_grad=True)
    out, ref_out = (x * 0.7).detach(), (ref_x * 0.7).detach()
    assert out.requires_grad is ref_out.requires_grad
    assert_close_torch(out, ref_out)

    (out.requires_grad_() * 1.1).sum().backward()
    (ref_out.requires_grad_() * 1.1).sum().backward()
    assert_close_torch(out.grad, ref_out.grad)
    assert x.grad is None


@pytest.mark.parametrize(
    "values", [np.array([0.1, -0.3], dtype=np.float32), np.array([1, -3], dtype=np.int32)]
)
def test_detach_preserves_non_default_dtype(lunar, values):
    original = lunar.Tensor(values, dtype=values.dtype)
    detached = original.detach()
    expected = to_torch(values).detach()

    assert detached.dtype == expected.numpy().dtype
    assert_close_torch(detached, expected)


def test_clone_copies_storage_and_preserves_dtype(lunar):
    values = np.array([0.1, -0.3], dtype=np.float32)
    x = lunar.Tensor(values, dtype=values.dtype, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    clone, ref_clone = x.clone(), ref_x.clone()

    assert clone.requires_grad is ref_clone.requires_grad
    assert clone.dtype == ref_clone.detach().numpy().dtype
    assert_close_torch(clone, ref_clone)
    clone.data[0] = 1.1
    assert_close_torch(x, ref_x)


def test_clone_preserves_gradient_path(lunar):
    values = [0.1, 0.3]
    x = lunar.Tensor(values, requires_grad=True)
    ref_x = to_torch(values, requires_grad=True)
    actual, expected = (x * 0.7).clone(), (ref_x * 0.7).clone()

    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref_x.grad)


def test_activation_hooks_observe_and_replace_operation_output(lunar):
    x = lunar.Tensor([0.1, -0.3], requires_grad=True)
    ref_x = to_torch([0.1, -0.3], requires_grad=True)
    seen = []

    def observe(output):
        seen.append(output.data.copy())

    def replace(output):
        return output * 0.7

    assert x.register_activation_hook(observe) is observe
    assert x.register_activation_hook(replace) is replace
    actual, expected = -x, -ref_x * 0.7

    assert len(seen) == 1
    assert_close_torch(seen[0], -ref_x)
    assert_close_torch(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param(lambda x: x * 0.7, id="single-use"),
        pytest.param(
            lambda x: x * x, id="shared-leaf"
        ),
    ],
)
def test_grad_hook_receives_total_contribution_and_can_replace_it(lunar, expression):
    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    ref_x = to_torch([0.1, 0.3], requires_grad=True)
    seen, ref_seen = [], []

    def record_and_scale(log):
        def hook(gradient):
            log.append(gradient * 1)
            return gradient * 0.3
        return hook

    hook = record_and_scale(seen)
    assert x.register_grad_hook(hook) is hook
    ref_x.register_hook(record_and_scale(ref_seen))
    expression(x).sum().backward()
    expression(ref_x).sum().backward()

    assert len(seen) == len(ref_seen) == 1
    assert_close_torch(seen[0], ref_seen[0])
    assert_close_torch(x.grad, ref_x.grad)


@pytest.mark.parametrize(
    "with_grad", [True, False]
)
def test_tensor_state_roundtrip_over_existing_tensor(lunar, with_grad):
    source = lunar.Tensor([0.1, -0.3], requires_grad=with_grad)
    target = lunar.Tensor([1.1, 1.3], requires_grad=True)
    if with_grad:
        (source * 0.3).sum().backward()
    (target * 1.1).sum().backward()

    target.load_state_dict(source.state_dict())

    assert_close_torch(target, np.array([0.1, -0.3]))
    assert target.requires_grad is with_grad
    if with_grad:
        reference = to_torch([0.1, -0.3], requires_grad=True)
        (reference * 0.3).sum().backward()
        assert_close_torch(target.grad, reference.grad)
    else:
        assert target.grad is None


@pytest.mark.parametrize("field", ["data", "grad"])
@pytest.mark.parametrize("saved", [(1,), (2, 3)])
def test_tensor_load_shape_mismatch(lunar, field, saved):
    target = lunar.Tensor(np.arange(3.), requires_grad=True)
    target.grad = np.full(3, 2.)
    state = {"data": np.full(3, 7.), field: np.ones(saved)}
    with pytest.raises(ValueError) as error:
        target.load_state_dict(state)
    message = str(error.value)
    assert field in message and str(saved) in message and "(3,)" in message
    np.testing.assert_array_equal(target.data, np.arange(3.))
    np.testing.assert_array_equal(target.grad, np.full(3, 2.))
