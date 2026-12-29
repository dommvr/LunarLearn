import weakref
from contextlib import contextmanager, nullcontext
from itertools import product
from operator import matmul

import numpy as np
import pytest

from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch

_DTYPES = ("bool", "int32", "int64", "float16", "float32", "float64")


@pytest.mark.parametrize("mixed,dtype", [(False, np.float32), (True, np.float32)])
def test_recurrent_dropout_uses_current_precision(lunar, mixed, dtype):
    from lunarlearn.core.tensor.utils import RecurrentDropout

    lunar.set_dtype("float32")
    lunar.set_mixed_precision(mixed)
    dropout = RecurrentDropout((2, 3), keep_prob=0.5)
    assert dropout.mask.dtype == dropout.scale.dtype == dtype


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


def test_debug_topo_through_5000_operations(lunar, capsys):
    from lunarlearn.core.tensor.utils import debug_topo

    result = lunar.Tensor([0.1], requires_grad=True)
    for _ in range(5000):
        result = -result

    debug_topo(result)

    assert len(capsys.readouterr().out.splitlines()) == 5001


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


def test_checkpoint_preserves_int32_output(lunar):
    from lunarlearn.core.tensor.utils import checkpoint

    values = np.array([1, 100001], dtype=np.int32)
    indices = lunar.Tensor(values, dtype=values.dtype)
    # A tracked input should not make an integer output differentiable.
    tracked = lunar.Tensor(0.1, requires_grad=True)
    actual = checkpoint(lambda idx, _: idx + idx, indices, tracked)
    expected = to_torch(values) + to_torch(values)

    assert actual.dtype == expected.numpy().dtype
    np.testing.assert_array_equal(actual.data, expected.numpy())
    assert not actual.requires_grad


def test_checkpoint_preserves_gradient_path_from_nonleaf_input(lunar):
    from lunarlearn.core.tensor.utils import checkpoint

    check_grad(
        lambda tensor: checkpoint(lambda value: value * value, tensor * 0.7),
        (np.array([0.1, -0.3]),),
    )


@pytest.mark.parametrize("dependency", ["keyword", "keyword-only", "closure", "parameter", "nested"])
def test_checkpoint_joins_gradient_contributions_before_hooks(lunar, dependency):
    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.core.tensor import checkpoint

    values = np.array([0.3, -0.7])
    recorded, ref_recorded, grad_modes = [], [], []

    def hook(grad, history):
        history.append(grad.tolist())
        return grad + 1

    if dependency == "parameter":
        parameter = lunar.Parameter(values)
        reference = torch.nn.Parameter(to_torch(values))
        target = parameter.master

        def square_weight():
            grad_modes.append(lunar.is_grad_enabled())
            weight = parameter.to_compute()
            return weight * weight

        output = checkpoint(square_weight)
        expected = torch_checkpoint(lambda: reference * reference, use_reentrant=False)
    else:
        target = lunar.Tensor(values, requires_grad=True)
        reference = to_torch(values, requires_grad=True)

        def loss(checkpoint_fn, value):
            if dependency == "keyword":
                return checkpoint_fn(lambda x, *, weight: x * weight, value * 3, weight=value)
            if dependency == "keyword-only":
                return checkpoint_fn(lambda *, weight: weight * weight, weight=value)
            if dependency == "nested":
                return checkpoint_fn(lambda: checkpoint_fn(lambda x: x * value, value * 3))
            return checkpoint_fn(lambda x: x * value, value * 3)

        output = loss(checkpoint, target)
        expected = loss(lambda fn, *a, **kw: torch_checkpoint(fn, *a, use_reentrant=False, **kw), reference)

    target.register_grad_hook(lambda grad: hook(grad, recorded))
    reference.register_hook(lambda grad: hook(grad, ref_recorded))
    loss = (output + target * 2).sum()
    ref_loss = (expected + reference * 2).sum()
    assert_close_torch(loss, ref_loss)
    for pass_num in (1, 2):
        loss.backward(retain_graph=pass_num == 1)
        ref_loss.backward(retain_graph=True)
        assert len(recorded) == len(ref_recorded) == pass_num
        np.testing.assert_allclose(recorded, ref_recorded)
        assert_close_torch(target.grad, reference.grad)
    if dependency == "parameter":
        assert grad_modes == [False, True, True]


@pytest.mark.parametrize("kind", ["layer", "op", "random"])
def test_checkpoint_preserves_rng(lunar, ops_backend, kind):
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers.dropout import Dropout

    xp = ops_backend.xp
    values = np.linspace(0.1, 1.5, 15).reshape(3, 5)
    dropout = Dropout(keep_prob=0.5)

    def segment(x):
        if kind == "layer":
            return dropout(x)
        if kind == "op":
            return lunar.ops.dropout(x, keep_prob=0.5)
        return x * lunar.Tensor(xp.random.random((1, 5)))

    # Torch and xp have different generators. Draw the reference multiplier
    # independently from the backend's seeded stream and let torch compute dx.
    lunar.set_seed(42)
    xp.random.random(3)
    if kind == "random":
        multiplier = xp.random.random((1, 5))
    else:
        multiplier = (xp.random.rand(*values.shape) < 0.5) * 2.0
    ref_x = to_torch(values, requires_grad=True)
    expected = torch_checkpoint(
        lambda x, m: x * m, ref_x, to_torch(multiplier), use_reentrant=False, preserve_rng_state=True
    )
    expected.sum().backward()
    between = xp.random.random(7)
    after = xp.random.random(9)

    for checkpointed in (False, True):
        lunar.set_seed(42)
        xp.random.random(3)  # Replaying from the seed alone would use the wrong mask.
        x = lunar.Tensor(values, requires_grad=True)
        out = checkpoint(segment, x) if checkpointed else segment(x)
        assert out.device == ops_backend.get_device()
        assert_close_torch(out, expected)
        # Backward must preserve draws made since the original forward.
        xp.testing.assert_array_equal(xp.random.random(7), between)
        out.sum().backward()
        assert_close_torch(x.grad, ref_x.grad)
        xp.testing.assert_array_equal(xp.random.random(9), after)


@pytest.mark.parametrize("preserve", [True, False])
def test_checkpoint_explicit_rng_policy(lunar, ops_backend, preserve):
    from lunarlearn.core.tensor import checkpoint

    xp = ops_backend.xp
    lunar.set_seed(71)
    first = xp.random.random(5)
    # For y = x * r, the gradient of sum(y) is the replayed multiplier r.
    replay = first if preserve else xp.random.random(5)
    after = xp.random.random(5)
    lunar.set_seed(71)
    x = lunar.Tensor(xp.ones(5), requires_grad=True)
    out = checkpoint(lambda z: z * lunar.Tensor(xp.random.random(5)), x, preserve_rng_state=preserve)
    xp.testing.assert_array_equal(out.data, first)
    out.sum().backward()
    xp.testing.assert_array_equal(x.grad, replay)
    xp.testing.assert_array_equal(xp.random.random(5), after)


@pytest.mark.parametrize("policy", ["forward", "backward", "override", "nested"])
def test_checkpoint_replays_autocast(lunar, ops_backend, monkeypatch, policy):
    from contextlib import nullcontext

    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.amp import amp
    from lunarlearn.core.tensor import checkpoint

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if not ops_backend.is_gpu():
        # Exercise the actual dispatch policy on NumPy even on CPU-only hosts.
        monkeypatch.setattr(ops_backend, "gpu_available", lambda: True)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    values = np.array([0.3333, -1.2345, 0.7001], dtype=np.float32)
    dtype, torch_dtype = {
        "backward": (np.float32, torch.float32),
        "override": (np.float64, torch.float64),
    }.get(policy, (np.float16, torch.float16))
    override = np.float64 if policy == "override" else None
    observed = []

    def segment(x):
        square = x * x
        if policy == "nested":
            with amp.autocast(enabled=False):
                inner = x * x
            result = square + inner
            observed.append((square.dtype, inner.dtype, result.dtype))
            return result
        observed.append((square.dtype,))
        return square

    def ref_segment(x):
        # Torch CPU autocast has a different multiply policy. Cast explicitly.
        compute = x.to(torch_dtype)
        square = compute * compute
        if policy == "nested":
            return square + (x * x).to(compute.dtype)
        return square

    ref_x = to_torch(values, requires_grad=True)
    expected = torch_checkpoint(ref_segment, ref_x, use_reentrant=False)
    expected.sum().backward()
    expected_types = (dtype, np.float32, dtype) if policy == "nested" else (dtype,)
    for checkpointed in (False, True):
        observed.clear()
        x = lunar.Tensor(values, requires_grad=True)
        with amp.autocast(dtype=override) if policy != "backward" else nullcontext():
            out = checkpoint(segment, x) if checkpointed else segment(x)
        assert out.dtype == dtype
        assert_close_torch(out, expected)
        loss = out.sum()
        with amp.autocast() if policy == "backward" else nullcontext():
            loss.backward()
            assert amp.STATE.enabled == (policy == "backward")
        assert observed == [expected_types] * (2 if checkpointed else 1)
        assert_close_torch(x.grad, ref_x.grad, rtol=0, atol=0)


@pytest.mark.parametrize("scope", ["double", "mixed", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("inside", ["forward", "backward"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "exception"])
def test_checkpoint_backend_scope(lunar, monkeypatch, scope, inside, fail):
    import torch

    from lunarlearn.amp import amp
    from lunarlearn.core.backend import backend
    from lunarlearn.core.tensor import checkpoint

    lunar.set_dtype("float32")
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if scope == "mixed":
        # Use the same casting policy on hosts without CUDA.
        monkeypatch.setattr(backend, "gpu_available", lambda: True)

    @contextmanager
    def settings():
        if scope == "mixed":
            with lunar.mixed_precision(), amp.autocast():
                yield
        else:
            with lunar.gpu_scope() if scope == "gpu" else lunar.precision_scope("float64"):
                yield

    def state():
        return (
            backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE, backend.GLOBAL_DTYPE,
            backend.MIXED_PRECISION, amp.STATE.enabled, amp.STATE.compute_dtype,
        )

    observed = []

    def segment(x):
        array = backend.xp.full((1,), 0.1)
        weight = lunar.Tensor(array)
        result = x * weight
        observed.append((state(), type(array), weight.device, weight.dtype, result.device, result.dtype))
        if fail and len(observed) == 2:
            raise ValueError("replay interrupted")
        return result

    # Explicit casts model LunarLearn's multiplication policy on torch CPU.
    policy = scope if inside == "forward" else None
    device = "gpu" if policy == "gpu" else "cpu"
    master = torch.float64 if policy == "double" else torch.float32
    compute = torch.float16 if policy == "mixed" else master
    values = [0.3333, -1.2345]
    ref = torch.tensor(values, dtype=master, requires_grad=True)
    expected = ref.to(compute) * torch.tensor([0.1], dtype=master).to(compute)
    expected.sum().backward()
    with settings() if inside == "forward" else nullcontext():
        x = lunar.Tensor(values, requires_grad=True)
        out = checkpoint(segment, x)
        forward = (
            state(), backend.xp.ndarray, device, ref.detach().numpy().dtype,
            device, expected.detach().numpy().dtype,
        )
    assert observed == [forward]
    assert out.device == device and out.dtype == expected.detach().numpy().dtype
    assert_close_torch(out, expected, rtol=0, atol=0)
    loss = out.sum()
    with settings() if inside == "backward" else nullcontext():
        before = state()
        with pytest.raises(ValueError, match="replay interrupted") if fail else nullcontext():
            loss.backward()
        assert state() == before
    assert observed == [forward, forward]
    if not fail:
        assert backend.device_of(x.grad) == device
        assert x.grad.dtype == ref.grad.numpy().dtype
        assert_close_torch(x.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("entry", ["closure", "transfer", "scope"])
def test_checkpoint_first_gpu_use(lunar, gpu, entry):
    from lunarlearn.core.tensor import checkpoint

    def run(wrapped):
        x = lunar.Tensor(np.ones(50), device="gpu" if entry == "closure" else "cpu", requires_grad=True)
        lunar.use_cpu()
        lunar.set_seed(333)

        def segment(value):
            if entry == "scope":
                with lunar.gpu_scope():
                    # The first draw precedes any transfer or GPU tensor creation.
                    scale = lunar.Tensor(gpu.random.rand(*value.shape))
                    return value.to("gpu") * scale
            return lunar.ops.dropout(value.to("gpu"), keep_prob=0.5)

        if not wrapped:
            out = segment(x)
        elif entry == "closure":
            out = checkpoint(lambda: lunar.ops.dropout(x, keep_prob=0.5))
        else:
            out = checkpoint(segment, x)
        assert out.device == "gpu"
        between = gpu.random.rand(5)
        out.sum().backward()
        return out.data, x.grad, between, gpu.random.rand(11)

    # For all-ones input, y = x * r equals the derivative of sum(y).
    expected, _, between, after = run(False)
    output, grad, actual_between, actual_after = run(True)
    gpu.testing.assert_array_equal(output, expected)
    gpu.testing.assert_array_equal(actual_between, between)
    assert_close_torch(grad, to_torch(expected), rtol=0, atol=0)
    gpu.testing.assert_array_equal(actual_after, after)


@pytest.mark.gpu
@pytest.mark.parametrize("fail", [False, True], ids=["success", "exception"])
def test_checkpoint_stops_recording_after_forward(lunar, gpu, fail):
    from lunarlearn.core.tensor import checkpoint

    def segment(value):
        if fail:
            raise ValueError("forward interrupted")
        return value * value

    lunar.set_seed(333)
    generator = gpu.random.get_random_state()
    with pytest.raises(ValueError, match="forward interrupted") if fail else nullcontext():
        checkpoint(segment, lunar.Tensor([1.0, 2.0], requires_grad=True))
    # The first GPU use comes after the segment, so its draws must not be logged.
    lunar.use_gpu(warmup=False)
    assert gpu.random.get_random_state() is generator


def test_checkpoint_cpu_keeps_gpu_seed_pending(lunar, monkeypatch):
    import sys
    from types import SimpleNamespace

    from lunarlearn.core.backend import backend
    from lunarlearn.core.tensor import checkpoint

    def unexpected(*args, **kwargs):
        pytest.fail("A CPU-only checkpoint accessed CUDA")

    random = SimpleNamespace(seed=unexpected, get_random_state=unexpected, set_random_state=unexpected)
    cupy = SimpleNamespace(ndarray=type("GPUArray", (), {}), random=random)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(backend, "_cp", cupy)
    monkeypatch.setattr(backend, "_CUPY_AVAILABLE", True)
    monkeypatch.setattr(backend, "gpu_available", unexpected)
    lunar.set_seed(333)
    x = lunar.Tensor([1.0, 2.0], requires_grad=True)
    out = checkpoint(lambda v: v * v, x)
    assert backend._CUPY_SEED_PENDING
    out.sum().backward()
    assert backend.SEED == 333 and backend._CUPY_SEED_PENDING
    np.testing.assert_array_equal(x.grad, 2 * x.data)


@pytest.mark.parametrize("fail", [False, True], ids=["success", "exception"])
@pytest.mark.parametrize(
    "stream",
    [
        "cpu",
        pytest.param("pending", marks=pytest.mark.gpu),
        pytest.param("applied", marks=pytest.mark.gpu),
        pytest.param("gpu-segment", marks=pytest.mark.gpu),
    ],
)
def test_checkpoint_segment_seed(lunar, request, stream, fail):
    from lunarlearn.core.backend import backend
    from lunarlearn.core.tensor import checkpoint

    gpu = request.getfixturevalue("gpu") if stream != "cpu" else None

    def run(wrapped):
        lunar.use_cpu()
        lunar.set_seed(42)
        if stream == "gpu-segment":
            lunar.use_gpu(warmup=False)
        x = lunar.Tensor(np.ones(16), requires_grad=True)
        calls = 0

        def segment(value):
            nonlocal calls
            calls += 1
            lunar.set_seed(71)
            out = lunar.ops.dropout(value, keep_prob=0.5)
            if fail and calls == 2:
                raise ValueError("replay interrupted")
            return out

        out = checkpoint(segment, x) if wrapped else segment(x)
        if stream == "applied":
            lunar.use_gpu(warmup=False)
        lunar.set_seed(968)
        np.random.rand(3)
        if stream in ("applied", "gpu-segment"):
            gpu.random.rand(5)  # Reseeding with 968 would rewind this stream.
        if stream == "applied":
            lunar.use_cpu()
        with pytest.raises(ValueError, match="replay interrupted") if wrapped and fail else nullcontext():
            out.sum().backward()
        assert calls == (2 if wrapped else 1)
        state = backend.SEED, backend._CUPY_SEED_PENDING
        cpu_draw = np.random.rand(11)
        if gpu is not None:
            lunar.use_gpu(warmup=False)
            return state, cpu_draw, gpu.random.rand(11)
        return state, cpu_draw, None

    expected_state, cpu, cuda = run(False)
    state, actual_cpu, actual_cuda = run(True)
    np.testing.assert_array_equal(actual_cpu, cpu)
    if gpu is not None:
        gpu.testing.assert_array_equal(actual_cuda, cuda)
    assert state == expected_state


def test_checkpoint_bool_output_does_not_require_grad(lunar):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([0.1, -0.3], requires_grad=True)
    expected = to_torch([0.1, -0.3], requires_grad=True) > 0
    actual = checkpoint(lambda v: v > 0, x)

    assert actual.requires_grad is expected.requires_grad
    assert actual.dtype == expected.numpy().dtype
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("nested", [False, True])
def test_checkpoint_multiple_penalties(lunar, ops_backend, nested):
    """The two penalties have different upstream gradients, also across a nested boundary."""
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import Activity, FisherLogit

    def run(wrapped):
        first = Dense(2, activation="tanh", bias=False)
        last = Dense(2, activation="softmax", bias=False)
        for layer, weights in ((first, [[1., -0.5], [0.25, 1.]]), (last, [[-1., 0.5], [1., 0.]])):
            layer.initialize((2,))
            layer.W.data[...] = ops_backend.xp.asarray(weights)
        first.activity_regularizer = Activity(0.5, mode="l2")
        last.activity_regularizer = FisherLogit(0.25)
        x = lunar.Tensor([[0.5, -1.], [1., 2.]], requires_grad=True)
        seen = []
        x.register_grad_hook(lambda grad: seen.append(grad.copy()))

        def segment(v):
            h = first(v)
            return checkpoint(last, h) if wrapped and nested else last(h)

        y = checkpoint(segment, x * 2) if wrapped else segment(x * 2)
        a, = first.pop_activity_penalties()
        b, = last.pop_activity_penalties()
        loss = y[:, 0].sum() + 3 * a - 2 * b
        loss.backward()
        assert first.pop_activity_penalties() == last.pop_activity_penalties() == []
        assert len(seen) == 1
        return y.data, a.data, b.data, loss.data, x.grad, first.W.grad, last.W.grad

    expected, actual = run(False), run(True)
    for result, ref in zip(actual, expected, strict=True):
        ops_backend.xp.testing.assert_allclose(result, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["RNN", "LSTM", "GRU"])
@pytest.mark.parametrize("penalized", [False, True])
@pytest.mark.xfail(strict=True, reason="K-1009")
def test_checkpoint_rejects_recurrent_state(lunar, ops_backend, kind, penalized):
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn import layers
    from lunarlearn.nn.regularizers import ActivationHook

    layer = getattr(layers, kind)(2)
    x = lunar.Tensor([[[1., -1.], [0., 2.]]])
    y, _ = layer(x, return_state=True)
    assert y.requires_grad and not x.requires_grad
    if penalized:
        layer.activity_regularizer = ActivationHook(lambda result: result[0].sum())
    with pytest.raises(TypeError, match="single Tensor"):
        checkpoint(layer, x, return_state=True)
    assert layer.pop_activity_penalties() == []


@pytest.mark.parametrize("mode", ["frozen", "eval", "no_grad"])
def test_checkpoint_constant_state(lunar, ops_backend, mode):
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import RNN
    from lunarlearn.nn.regularizers import ActivationHook

    x = lunar.Tensor([[[1., -1.], [0., 2.]]])
    layer = RNN(2)
    layer(x)
    if mode != "no_grad":
        layer.freeze()
    if mode == "eval":
        layer.eval()
    if mode != "frozen":
        layer.activity_regularizer = ActivationHook(lambda result: result[0].sum())
    with ops_backend.no_grad() if mode == "no_grad" else nullcontext():
        expected = layer(x, return_state=True)
        actual = checkpoint(layer, x, return_state=True)
        assert checkpoint(lambda v: {"shape": v.shape}, x) == {"shape": x.shape}
    for result, ref in zip(actual, expected, strict=True):
        assert not result.requires_grad
        ops_backend.xp.testing.assert_array_equal(result.data, ref.data)
    assert layer.pop_activity_penalties() == []


@pytest.mark.xfail(strict=True, reason="K-1009")
def test_checkpoint_rejects_penalty_alone(lunar, ops_backend):
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import ActivationHook

    layer = Dense(1)
    layer.initialize((1,))
    layer.freeze()
    layer.activity_regularizer = ActivationHook(lambda y: y.sum())

    def segment(x):
        layer(x)
        return None

    with pytest.raises(TypeError, match="single Tensor"):
        checkpoint(segment, lunar.Tensor([[1.]]))
    assert layer.pop_activity_penalties() == []


@pytest.mark.xfail(strict=True, reason="K-1009")
def test_checkpoint_block_rejects_nested_result(lunar, ops_backend):
    from lunarlearn.nn.layers import CheckpointBlock

    weight = lunar.Tensor(2., requires_grad=True)
    block = CheckpointBlock(lambda x: {"state": [None, (x, x * weight)]})
    with pytest.raises(TypeError, match="single Tensor"):
        block(lunar.Tensor(1.))


@pytest.mark.xfail(strict=True, reason="K-1009")
def test_checkpoint_rejects_inner_tuple(lunar, ops_backend):
    from lunarlearn.core.tensor import checkpoint

    weight = lunar.Tensor(2., requires_grad=True)

    def outer(x):
        y, = checkpoint(lambda v: (v * weight,), x)
        return y * 3

    with pytest.raises(TypeError, match="single Tensor"):
        checkpoint(outer, lunar.Tensor(1.)).backward()


def test_checkpoint_rejects_tracked_argument_without_tensor_result(lunar, ops_backend):
    from lunarlearn.core.tensor import checkpoint

    with pytest.raises(TypeError, match="single Tensor"):
        checkpoint(lambda *, x: None, x=lunar.Tensor(1., requires_grad=True))


def test_checkpoint_penalty_branch(lunar, ops_backend):
    """A penalty can be the only path to a parameter, even when the main output is unused."""
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import Activity

    layer = Dense(1, bias=False)
    layer.initialize((1,))
    layer.W.data.fill(3)
    layer.activity_regularizer = Activity(0.5, mode="l2")
    x = lunar.Tensor([[2.]], requires_grad=True)
    calls = []

    def segment(v):
        calls.append(weakref.ref(layer(v)))
        return v * v

    out = checkpoint(segment, x)
    penalty, = layer.pop_activity_penalties()
    assert calls[0]() is None
    # L = x^2 + (w*x)^2 / 2. Reuse the graph with just the penalty next.
    (out.sum() + penalty).backward(retain_graph=True)
    assert x.grad.item() == 22 and layer.W.grad.item() == 12
    penalty.backward()
    assert x.grad.item() == 40 and layer.W.grad.item() == 24
    assert len(calls) == 3 and all(ref() is None for ref in calls)
    assert layer.pop_activity_penalties() == []


def test_checkpoint_discarded_nested_output(lunar, ops_backend):
    """The inner output is unused, but its penalty shares a node with all inputs of the inner segment."""
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import Activity

    layer = Dense(1, bias=False)
    layer.initialize((1,))
    layer.W.data.fill(3)
    layer.activity_regularizer = Activity(0.5, mode="l2")
    x = lunar.Tensor([[2.]], requires_grad=True)
    unused = lunar.Tensor([[5.]], requires_grad=True)

    def inner(v):
        layer(v)
        return v * unused

    def segment(v):
        checkpoint(inner, v)
        return v * v

    out = checkpoint(segment, x)
    penalty, = layer.pop_activity_penalties()
    # L = x^2 + 3 * (w*x)^2 / 2, so dL/dx = 2x + 3 w^2 x and dL/dw = 3 w x^2.
    (out.sum() + 3 * penalty).backward()
    assert x.grad.item() == 58 and layer.W.grad.item() == 36
    assert unused.grad is None or unused.grad.item() == 0


def test_checkpoint_constant_results_with_penalty(lunar, ops_backend):
    """A constant penalty or output stays outside the graph of the other result."""
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import ActivationHook, Activity

    layer = Dense(1, bias=False)
    layer.initialize((1,))
    layer.W.data.fill(3)
    x = lunar.Tensor([[2.]], requires_grad=True)

    layer.activity_regularizer = ActivationHook(lambda A: A.detach().sum())
    out = checkpoint(lambda v: checkpoint(layer, v) * v, x)
    penalty, = layer.pop_activity_penalties()
    assert penalty.item() == 6 and not penalty.requires_grad
    (out.sum() + penalty).backward()  # y = w x^2
    assert x.grad.item() == 12 and layer.W.grad.item() == 4

    # Neither the discarded output nor its constant penalty reaches the loss.
    layer.W.grad = x.grad = None
    out = checkpoint(lambda v: (checkpoint(layer, v), v * v)[1], x)
    penalty, = layer.pop_activity_penalties()
    (out.sum() + penalty).backward()
    assert x.grad.item() == 4 and layer.W.grad is None

    layer.activity_regularizer = Activity(0.5, mode="l2")
    layer.W.grad = x.grad = None
    mask = checkpoint(lambda v: layer(v) > 0, x)
    penalty, = layer.pop_activity_penalties()
    assert mask.dtype == bool and mask.data.all() and not mask.requires_grad
    penalty.backward()  # p = (w x)^2 / 2
    assert x.grad.item() == 18 and layer.W.grad.item() == 12


def test_checkpoint_rejects_changed_penalties(lunar):
    """Without the forward's penalty in the replay its gradient would be missing."""
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers import Dense
    from lunarlearn.nn.regularizers import Activity

    layer = Dense(1)
    layer.initialize((1,))
    layer.activity_regularizer = Activity(0.5)
    checkpoint(layer, lunar.Tensor([[2.]]))
    penalty, = layer.pop_activity_penalties()
    layer.eval()
    with pytest.raises(RuntimeError, match="activity penalties"):
        penalty.backward()
    assert layer.W.grad is None


def test_checkpoint_trains_parameter_initialized_during_forward(lunar):
    from lunarlearn.core.tensor import checkpoint

    weight = None

    def layer(x):
        nonlocal weight
        if weight is None:
            weight = lunar.Parameter(np.array([0.3, -0.7]))
        return x * weight.to_compute()

    values = np.array([0.1, 0.9])
    ref_weight = to_torch([0.3, -0.7], requires_grad=True)
    ref_value = to_torch(values)
    actual = checkpoint(layer, lunar.Tensor(values))
    expected = ref_value * ref_weight

    assert_close_torch(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(weight.grad, ref_weight.grad)


@pytest.fixture(params=["multiply", "var", "clone", "astype", "matmul", "nested"])
def checkpoint_steps(lunar, request):
    import torch

    from lunarlearn.core.tensor import checkpoint

    match request.param:
        case "multiply":
            return (lambda x: x * 0.75), (lambda x: x * 0.75), ()
        case "var":
            # Keep two values per row before each reduction, even after var shrinks the row.
            signs = lunar.Tensor([1.0, -1.0])
            ref_signs = to_torch([1.0, -1.0])

            def variance(x):
                return lunar.ops.var((x + 0.25) * signs, axis=-1, keepdims=True)

            def ref_variance(x):
                return ((x + 0.25) * ref_signs).var(dim=-1, keepdim=True, correction=0)

            return variance, ref_variance, ()
        case "clone":
            return (lambda x: x.clone()), (lambda x: x.clone()), ()
        case "astype":
            def cast(x):
                return x.astype("float32" if x.dtype == np.float64 else "float64")

            def ref_cast(x):
                return x.to(torch.float32 if x.dtype == torch.float64 else torch.float64)

            return cast, ref_cast, ()
        case "matmul":
            weights = np.array([[0.75, -0.125], [0.25, 0.875]])
            weight = lunar.Parameter(weights)
            ref_weight = to_torch(weights, requires_grad=True)
            return (lambda x: x @ weight.to_compute()), (lambda x: x @ ref_weight), (
                (weight.master, ref_weight),
            )
        case "nested":
            def quadratic(x):
                return x * x + 0.25

            return (lambda x: checkpoint(quadratic, x)), quadratic, ()


_CHECKPOINT_CHAIN_INPUT = np.array([[0.25, 0.25], [0.125, 0.375]])


def _checkpoint_chain(step, value, live_counts=None):
    results = []
    for _ in range(8):
        value = step(value)
        if live_counts is not None:
            results.append(weakref.ref(value))
    if live_counts is not None:
        # Count before returning the final result, while the segment is still running.
        live_counts.append(sum(result() is not None for result in results))
    return value


def test_checkpoint_forward_releases_intermediates(lunar, checkpoint_steps):
    from lunarlearn.core.backend.backend import no_grad
    from lunarlearn.core.tensor import checkpoint

    step, _, _ = checkpoint_steps
    x = lunar.Tensor(_CHECKPOINT_CHAIN_INPUT, requires_grad=True)
    expected, actual = [], []
    with no_grad():
        _checkpoint_chain(step, x, expected)
    checkpoint(_checkpoint_chain, step, x, actual)

    assert actual == expected


def test_checkpoint_chain_gradients_match_torch(lunar, checkpoint_steps):
    from lunarlearn.core.tensor import checkpoint

    step, ref_step, extra_inputs = checkpoint_steps
    x = lunar.Tensor(_CHECKPOINT_CHAIN_INPUT, requires_grad=True)
    ref_x = to_torch(_CHECKPOINT_CHAIN_INPUT, requires_grad=True)
    actual = checkpoint(_checkpoint_chain, step, x)
    expected = _checkpoint_chain(ref_step, ref_x)
    assert_close_torch(actual, expected)

    upstream = np.linspace(0.25, 1.0, num=actual.size).reshape(actual.shape)
    actual.backward(upstream.copy())
    expected.backward(to_torch(upstream))
    for tensor, reference in ((x, ref_x), *extra_inputs):
        assert_close_torch(tensor.grad, reference.grad)


@pytest.mark.parametrize("cut", ["detach", "integer_cast"])
def test_checkpoint_respects_cut_gradient_paths(lunar, cut):
    import torch

    from lunarlearn.core.tensor import checkpoint

    x, scale, blocked = (
        lunar.Tensor(values, requires_grad=True)
        for values in ([0.25, 0.5], [-0.5, 0.75], [0.75, -1.25])
    )
    ref_x, ref_scale, ref_blocked = (
        to_torch(tensor, requires_grad=True) for tensor in (x, scale, blocked)
    )

    def segment(value):
        branch = blocked * 2
        branch = branch.detach() if cut == "detach" else branch.astype("int64")
        return value * scale + branch

    actual = checkpoint(segment, x)
    ref_branch = ref_blocked * 2
    ref_branch = ref_branch.detach() if cut == "detach" else ref_branch.to(torch.int64)
    expected = ref_x * ref_scale + ref_branch
    assert_close_torch(actual, expected)
    assert tuple(map(id, actual._prev)) == (id(x), id(scale))

    actual.sum().backward()
    expected.sum().backward()
    assert blocked.grad is ref_blocked.grad is None
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(scale.grad, ref_scale.grad)


@pytest.mark.parametrize(
    "case",
    [
        "shared",
        "cut",
        "parameter",
        "enabled",
        "nested",
        "all",
    ],
)
def test_checkpoint_user_no_grad(lunar, ops_backend, case):
    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    y = lunar.Tensor([4.0], requires_grad=True)
    ref_x, ref_y = (to_torch(t, requires_grad=True) for t in (x, y))
    u, ref_u = x * x, ref_x * ref_x
    weight = lunar.Parameter([2.0]) if case == "parameter" else None
    ref_weight = torch.nn.Parameter(to_torch(weight.data)) if weight is not None else None

    def run(value, scale, wrap, no_grad, enable_grad, parameter):
        def segment(v):
            with no_grad():
                constant = parameter() * v if case == "parameter" else 2 * v
                if case == "all":
                    return constant * scale
                if case == "enabled":
                    with enable_grad():
                        return constant * scale
            if case == "shared":
                return (constant + v) * scale
            return constant * scale

        if case == "nested":
            return wrap(lambda v: wrap(segment, v), value)
        return wrap(segment, value)

    actual = run(
        u, y, checkpoint, ops_backend.no_grad, ops_backend.enabled_grad,
        weight.to_compute if weight is not None else None,
    )
    expected = run(
        ref_u, ref_y, lambda fn, v: torch_checkpoint(fn, v, use_reentrant=False),
        torch.no_grad, torch.enable_grad, lambda: ref_weight,
    )
    assert_close_torch(actual, expected)
    parents = tuple(map(id, actual._prev))
    assert actual.requires_grad == expected.requires_grad
    if case == "all":
        assert parents == ()
        return

    expected.sum().backward()
    actual.sum().backward()
    assert_close_torch(y.grad, ref_y.grad)
    if case == "shared":
        assert_close_torch(x.grad, ref_x.grad)
        assert parents == (id(u), id(y))
    else:
        assert x.grad is ref_x.grad is None
        if case == "parameter":
            assert weight.grad is ref_weight.grad is None
        # A spurious edge can release u even when no gradient reached x.
        ref_u.sum().backward()
        u.sum().backward()
        assert_close_torch(x.grad, ref_x.grad)
        assert parents == (id(y),)


@pytest.mark.parametrize("case", ["first", "middle", "nested"])
def test_checkpoint_enabled_grad_dependencies(lunar, ops_backend, case):
    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    from lunarlearn.core.tensor import checkpoint

    def run(x, y, wrap, enable_grad):
        def segment(v):
            if case == "first":
                with enable_grad():
                    h = v * 2
                return h * y

            h = v * 2
            with enable_grad():
                if case == "middle":
                    r = h * y
                else:
                    r = wrap(lambda t: t * t, h)
            return r * 3 if case == "middle" else r * y

        return wrap(segment, x * x)

    x = lunar.Tensor([3.0], requires_grad=True)
    y = lunar.Tensor([4.0], requires_grad=True)
    ref_x, ref_y = (to_torch(t, requires_grad=True) for t in (x, y))
    actual = run(x, y, checkpoint, ops_backend.enabled_grad)
    expected = run(ref_x, ref_y, lambda fn, v: torch_checkpoint(fn, v, use_reentrant=False), torch.enable_grad)
    assert_close_torch(actual, expected)
    expected.sum().backward()
    actual.sum().backward()
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(y.grad, ref_y.grad)


def test_checkpoint_orders_distinct_closure_inputs_by_first_use(lunar):
    from lunarlearn.core.tensor import checkpoint

    offset, scale, value = (
        lunar.Tensor(values, requires_grad=True)
        for values in ([0.25, 0.5], [-0.5, 0.75], [0.75, -1.25])
    )
    ref_offset, ref_scale, ref_value = (
        to_torch(tensor, requires_grad=True) for tensor in (offset, scale, value)
    )
    actual = checkpoint(lambda: value * scale + offset * value + scale)
    expected = ref_value * ref_scale + ref_offset * ref_value + ref_scale
    assert_close_torch(actual, expected)
    assert tuple(map(id, actual._prev)) == (id(value), id(scale), id(offset))

    actual.sum().backward()
    expected.sum().backward()
    for tensor, reference in ((value, ref_value), (scale, ref_scale), (offset, ref_offset)):
        assert_close_torch(tensor.grad, reference.grad)


@pytest.mark.parametrize("nested", [False, True], ids=["adjacent", "nested"])
def test_checkpoint_replays_two_dropout_masks_on_each_pass(lunar, ops_backend, nested):
    from lunarlearn.core.tensor import checkpoint

    xp = ops_backend.xp
    lunar.set_seed(73)
    first, second = [(xp.random.rand(32) < 0.5) * 2.0 for _ in range(2)]
    after = [xp.random.rand(7) for _ in range(2)]

    def drop(value):
        return lunar.ops.dropout(value, keep_prob=0.5)

    def segment(value):
        return checkpoint(drop, value) + 3 * drop(value)

    lunar.set_seed(73)
    x = lunar.Tensor(xp.ones(32), requires_grad=True)
    if nested:
        output = checkpoint(segment, x)
    else:
        output = checkpoint(drop, x) + 3 * checkpoint(drop, x)
    # Distinct coefficients expose a swap of two draws with identical signatures.
    multiplier = first + 3 * second
    xp.testing.assert_array_equal(output.data, multiplier)
    loss = output.sum()
    for step in (1, 2):
        loss.backward(retain_graph=step == 1)
        xp.testing.assert_array_equal(x.grad, step * multiplier)
        xp.testing.assert_array_equal(xp.random.rand(7), after[step - 1])


def test_checkpoint_inner_autocast_preserves_loss_scaling(lunar, ops_backend, monkeypatch):
    from lunarlearn.amp import amp
    from lunarlearn.core.tensor import checkpoint

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if not ops_backend.is_gpu():
        monkeypatch.setattr(ops_backend, "gpu_available", lambda: True)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)

    def segment(x):
        with amp.autocast():
            return x * x

    loss = checkpoint(segment, lunar.Tensor(2.0, requires_grad=True))
    # A later forward decides whether to scale the next loss.
    with amp.autocast(enabled=False):
        other = lunar.Tensor(3.0, requires_grad=True)
    loss.backward()
    assert amp.STATE.depth == 0
    assert not amp.STATE.active
    assert amp.scale_loss(other) is other


@pytest.mark.gpu
def test_checkpoint_preserves_seed_set_on_cpu_before_backward(lunar, gpu):
    from lunarlearn.core.tensor import checkpoint

    lunar.use_gpu(warmup=False)
    lunar.set_seed(41)
    expected = gpu.random.rand(11)
    lunar.set_seed(13)
    x = lunar.Tensor(gpu.ones(32), requires_grad=True)
    out = checkpoint(lambda z: lunar.ops.dropout(z, keep_prob=0.5), x)
    loss = out.sum()
    lunar.use_cpu()
    lunar.set_seed(41)
    loss.backward()
    lunar.use_gpu(warmup=False)
    gpu.testing.assert_array_equal(gpu.random.rand(11), expected)


@pytest.mark.gpu
def test_checkpoint_lazy_dense_replays_dropout_after_initialization(lunar, gpu):
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.layers.dense import Dense

    lunar.use_gpu(warmup=False)
    lunar.set_seed(43)
    # Only the first forward draws weights before drawing the mask.
    Dense(5).initialize((3,))
    mask = (gpu.random.rand(4, 5) < 0.5) * 2.0
    lunar.set_seed(43)
    layer = Dense(5, keep_prob=0.5)
    x = lunar.Tensor(gpu.arange(12).reshape(4, 3), requires_grad=True)
    out = checkpoint(layer, x)
    rx, rw, rb = (to_torch(t.data, requires_grad=True) for t in (x, layer.W, layer.b))
    expected = (rx @ rw.T + rb) * to_torch(mask)
    expected.sum().backward()
    out.sum().backward()
    assert_close_torch(out, expected)
    for tensor, ref in ((x, rx), (layer.W, rw), (layer.b, rb)):
        assert_close_torch(tensor.grad, ref.grad)


@pytest.mark.gpu
def test_checkpoint_replays_in_place_shuffle(lunar, gpu):
    from lunarlearn.core.tensor import checkpoint

    def segment(x):
        weights = gpu.arange(12, dtype=gpu.float64)
        gpu.random.shuffle(weights)
        return x * lunar.Tensor(weights)

    lunar.use_gpu(warmup=False)
    lunar.set_seed(53)
    expected = gpu.arange(12, dtype=gpu.float64)
    gpu.random.shuffle(expected)
    after = gpu.random.rand(5)
    lunar.set_seed(53)
    x = lunar.Tensor(gpu.ones(12), requires_grad=True)
    out = checkpoint(segment, x)
    out.sum().backward()
    gpu.testing.assert_array_equal(out.data, expected)
    gpu.testing.assert_array_equal(x.grad, expected)
    gpu.testing.assert_array_equal(gpu.random.rand(5), after)


@pytest.mark.parametrize("axis", [0, -1])
def test_stack_removes_inserted_axis_in_gradient(lunar, axis):
    import torch

    from lunarlearn.core.tensor.ops import stack

    x = lunar.Tensor([0.1, 0.3], requires_grad=True)
    ref = to_torch([0.1, 0.3], requires_grad=True)
    actual, expected = stack([x, x], axis=axis), torch.stack([ref, ref], dim=axis)
    upstream = np.array([[0.3, 0.7], [-0.1, 0.5]])

    assert_close_torch(actual, expected)
    actual.backward(upstream)
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref.grad)
