"""Graph lifetime and repeated backward passes against PyTorch."""

import gc
import weakref

import numpy as np
import pytest
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.ops_registry import OPS
from tests.helpers import assert_close_torch, to_torch


@pytest.fixture
def without_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _check_backward(loss, expected, *leaves):
    # Non-leaves only store their own gradient on explicit request.
    loss.retain_grad()
    expected.retain_grad()
    expected.backward()
    loss.backward()
    for actual, reference in ((loss, expected), *leaves):
        assert_close_torch(actual.data, reference)
        assert_close_torch(actual.grad, reference.grad)


@pytest.mark.parametrize("branched", [False, True], ids=["chain", "branch"])
def test_backward_releases_intermediates(lunar, without_gc, branched):
    x = lunar.Tensor([[0.5, -1.5], [2.0, 0.25]], requires_grad=True)
    weight = lunar.Parameter([0.75, -0.5])
    ref_x = to_torch(x, requires_grad=True)
    ref_weight = to_torch(weight.data, requires_grad=True)

    def graph(value, scale):
        shared = value * scale
        left = shared * shared
        right = shared + 1 if branched else left + 1
        output = left * right if branched else right * 2
        return output.sum(), [weakref.ref(t) for t in (shared, left, right, output)]

    loss, refs = graph(x, weight.to_compute())
    expected, _ = graph(ref_x, ref_weight)
    assert all(ref() is not None for ref in refs)
    _check_backward(loss, expected, (x, ref_x), (weight, ref_weight))
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("checkpointed", [False, True], ids=["dense", "checkpoint-block"])
def test_backward_releases_dense_activations(lunar, without_gc, checkpointed):
    from lunarlearn.nn.layers.checkpoint_block import CheckpointBlock
    from lunarlearn.nn.layers.dense import Dense

    first, last = Dense(3, activation="tanh"), Dense(1)
    x = lunar.Tensor([[0.25, -0.75]], requires_grad=True)
    activations = []

    def segment(value):
        hidden = first(value)
        output = last(hidden)
        activations.append((weakref.ref(hidden), weakref.ref(output)))
        return output

    model = CheckpointBlock(segment) if checkpointed else segment
    output = model(x)
    result = weakref.ref(output)
    loss = output.sum()
    del output

    params = (first.W, first.b, last.W, last.b)
    references = [to_torch(p.data, requires_grad=True) for p in params]
    ref_x = to_torch(x, requires_grad=True)

    def ref_segment(value, w1, b1, w2, b2):
        return (value @ w1.T + b1).tanh() @ w2.T + b2

    if checkpointed:
        expected = torch_checkpoint(ref_segment, ref_x, *references, use_reentrant=False)
    else:
        expected = ref_segment(ref_x, *references)
    _check_backward(loss, expected.sum(), (x, ref_x), *zip(params, references, strict=True))
    assert result() is None
    # The checkpoint's private recomputation graph must also disappear.
    assert len(activations) == (2 if checkpointed else 1)
    assert all(ref() is None for pair in activations for ref in pair)


def _losses(x, shared):
    square = x * x
    first = square.sum()
    second = (square * 3).sum() if shared else first
    return first, second, weakref.ref(square)


@pytest.mark.parametrize("shared", [False, True], ids=["same-loss", "shared-graph"])
def test_backward_rejects_released_graph(lunar, shared):
    x = lunar.Tensor([0.5, -1.25], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)
    first, second, _ = _losses(x, shared)
    ref_first, ref_second, _ = _losses(ref_x, shared)
    ref_first.backward()
    first.backward()
    assert_close_torch(x.grad, ref_x.grad)
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        ref_second.backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        second.backward()


@pytest.mark.parametrize("shared", [False, True], ids=["same-loss", "shared-graph"])
def test_retain_graph_accumulates_until_release(lunar, without_gc, shared):
    x = lunar.Tensor([0.5, -1.25], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)
    first, second, intermediate = _losses(x, shared)
    ref_first, ref_second, _ = _losses(ref_x, shared)
    ref_first.backward(retain_graph=True)
    first.backward(retain_graph=True)
    assert intermediate() is not None
    assert_close_torch(x.grad, ref_x.grad)
    ref_second.backward(to_torch(-0.25), retain_graph=False)
    second.backward(lunar.Tensor(-0.25), retain_graph=False)
    assert_close_torch(x.grad, ref_x.grad)
    if not shared:
        assert intermediate() is None
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        second.backward()


def test_backward_on_leaf_is_repeatable(lunar):
    x = lunar.Tensor(0.75, requires_grad=True)
    reference = to_torch(x, requires_grad=True)
    for grad in (None, np.array(-0.25), None, np.array(2.0)):
        x.backward(grad)
        reference.backward(None if grad is None else to_torch(grad))
        assert_close_torch(x.grad, reference.grad)


@pytest.mark.gpu
def test_backward_gpu_memory_plateaus(lunar, gpu, without_gc):
    from lunarlearn.nn.layers.dense import Dense

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    first, last = Dense(16, activation="tanh"), Dense(2)
    x = lunar.Tensor(gpu.ones((8, 4), dtype=gpu.float32))
    pool = gpu.get_default_memory_pool()
    for step in range(1, 21):
        loss = last(first(x)).sum()
        assert loss.device == "gpu"
        loss.backward()
        for param in (first.W, first.b, last.W, last.b):
            param.data[...] -= 0.001 * param.grad
            param.zero_grad()
        if step == 3:
            warm = pool.used_bytes()
    assert pool.used_bytes() == warm


def test_released_branch_rejects_pass_before_hooks_or_gradients(lunar):
    x = lunar.Tensor(2.0, requires_grad=True)
    y = lunar.Tensor(3.0, requires_grad=True)
    square = x * x
    loss = (square + y).retain_grad()
    square.backward()
    calls = []
    loss.register_grad_hook(calls.append)

    with pytest.raises(RuntimeError, match="retain_graph=True"):
        loss.backward()

    assert calls == []
    assert loss.grad is y.grad is None
    assert x.grad.item() == 4.0


@pytest.mark.parametrize("checkpointed", [False, True])
def test_gradient_hook_failure_releases_graph(lunar, without_gc, checkpointed):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor(2.0, requires_grad=True)
    x.backward()
    refs = []

    def fail(grad):
        raise ValueError("failed hook")

    def segment(value):
        square = value * value
        square.register_grad_hook(fail)
        refs.append(weakref.ref(square))
        return square * 3

    loss = (checkpoint(segment, x) if checkpointed else segment(x)).sum()
    with pytest.raises(ValueError, match="failed hook"):
        loss.backward()

    assert all(ref() is None for ref in refs)
    assert x.grad.item() == 1.0
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        loss.backward()
    (x * x).backward()
    assert x.grad.item() == 5.0


def _check_failed_backward(loss, backend, failure, error, retain):
    from lunarlearn.amp import amp

    def draws():
        cpu = np.random.rand(5)
        if backend.is_gpu():
            return cpu, backend.xp.random.rand(7).get()
        return (cpu,)

    # Advance both streams past a fresh seed so a simple reseed cannot pass.
    backend.set_seed(71)
    draws()
    expected_draws = draws()
    backend.set_seed(71)
    draws()
    seed_state = backend.SEED, backend._CUPY_SEED_PENDING
    messages = {
        "shape": r"recomputed shape \(\), expected \(1,\)",
        "inputs": "different differentiable inputs",
    }
    with backend.no_grad(), amp.autocast(dtype=np.float32):
        state = amp.STATE
        before = state.enabled, state.active, state.compute_dtype, state.depth
        exception = RuntimeError if failure in messages else ValueError
        with pytest.raises(exception, match=messages.get(failure)) as excinfo:
            loss.backward(retain_graph=retain)
        if failure not in messages:
            assert excinfo.value is error
        # A traceback holds the segment frame and all its local tensors alive.
        excinfo.value.__traceback__ = None
        del excinfo
        assert not backend.is_grad_enabled()
        assert (state.enabled, state.active, state.compute_dtype, state.depth) == before
    assert (backend.SEED, backend._CUPY_SEED_PENDING) == seed_state
    for actual, expected in zip(draws(), expected_draws, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("failure", ["activation", "segment", "shape", "inputs"])
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize(
    "retain",
    [False, True],
    ids=["release", "retry"],
)
def test_checkpoint_recomputation_failure(lunar, ops_backend, without_gc, monkeypatch, failure, nested, retain):
    from lunarlearn.amp import amp
    from lunarlearn.core.tensor import checkpoint

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if not ops_backend.is_gpu():
        monkeypatch.setattr(ops_backend, "gpu_available", lambda: True)
    lunar.set_mixed_precision(True)
    xp = ops_backend.xp
    x = lunar.Tensor([1.5], requires_grad=True)
    u = x * x
    external = x * 3
    other_loss = (external * external).sum()
    refs = []
    interrupt = True
    error = ValueError("interrupted recomputation")

    def activation(out):
        if interrupt and lunar.is_grad_enabled():
            refs.append(weakref.ref(out))
            raise error

    def segment(value):
        np.random.rand(2)
        if ops_backend.is_gpu():
            xp.random.rand(3)
        hidden = value + 1
        if failure == "activation":
            hidden.register_activation_hook(activation)
        result = hidden * value
        if interrupt and lunar.is_grad_enabled():
            refs.extend((weakref.ref(hidden), weakref.ref(result)))
            if failure == "segment":
                raise error
            if failure == "shape":
                return result.sum()
            if failure == "inputs":
                return result + external
        return result

    def outer(value):
        return checkpoint(segment, value)

    lunar.set_seed(42)
    loss = checkpoint(outer if nested else segment, u).sum()
    _check_failed_backward(loss, ops_backend, failure, error, retain)
    assert x.grad is None
    assert refs

    ref_x = to_torch(x, requires_grad=True)
    ref_external = ref_x * 3
    (ref_external * ref_external).sum().backward()
    other_loss.backward()
    assert_close_torch(x.grad, ref_x.grad)
    if retain:
        interrupt = False

        def ref_segment(value):
            return (value + 1) * value

        def ref_outer(value):
            return torch_checkpoint(ref_segment, value, use_reentrant=False)

        ref_loss = torch_checkpoint(ref_outer if nested else ref_segment, ref_x * ref_x, use_reentrant=False)
        assert_close_torch(loss, ref_loss.sum())
        ref_loss.sum().backward()
        loss.backward()
        assert_close_torch(x.grad, ref_x.grad)
    else:
        assert all(ref() is None for ref in refs)


def test_checkpoint_releases_nested_enabled_graph(lunar, ops_backend, without_gc):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)
    refs = []

    def segment(v):
        with ops_backend.enabled_grad():
            h = v * 2
            r = h * v
        refs.extend((weakref.ref(h), weakref.ref(r)))
        return r

    out = checkpoint(lambda v: checkpoint(segment, v), x * x)
    # Ignore the unused graph of the outer forward pass (K-421). Backward runs
    # both the inner forward and its recomputation, each creating h and r.
    refs.clear()
    ref_v = ref_x * ref_x
    _check_backward(out.sum(), ((ref_v * 2) * ref_v).sum(), (x, ref_x))
    assert len(refs) == 4
    assert all(ref() is None for ref in refs)


def test_checkpoint_releases_no_grad_temporaries_immediately(lunar, ops_backend, without_gc):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    y = lunar.Tensor([4.0], requires_grad=True)
    ref_x, ref_y = (to_torch(t, requires_grad=True) for t in (x, y))
    released = []

    def segment(v):
        with ops_backend.no_grad():
            t = v * 2
            first = weakref.ref(t)
            t = t * 3
            released.append(first() is None)
        return t * y

    out = checkpoint(segment, x * x)
    expected = (ref_x * ref_x).detach() * 2 * 3 * ref_y
    _check_backward(out.sum(), expected.sum(), (y, ref_y))
    assert x.grad is ref_x.grad is None
    assert released == [True, True]


def test_checkpoint_releases_unused_replay_branch(lunar, ops_backend, without_gc):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)
    refs = []

    def segment(v):
        unused = v * v
        refs.append(weakref.ref(unused))
        return v * 2

    loss = checkpoint(segment, x * x).sum()
    expected = (ref_x * ref_x * 2).sum()
    # Retaining the outer graph never requires keeping a private replay graph.
    for retain in (True, False):
        expected.backward(retain_graph=retain)
        loss.backward(retain_graph=retain)
        assert_close_torch(x.grad, ref_x.grad)
        assert refs[-1]() is None
    assert len(refs) == 3


def _graph_refs(result):
    """Watch every output and intermediate, leaving the input leaves alive."""
    outputs = result if isinstance(result, (tuple, list)) else (result,)
    assert any(out.requires_grad and out._prev for out in outputs)
    nodes = set(outputs)
    for out in outputs:
        nodes.update(t for t in out._topological_order() if t._prev)
    return [weakref.ref(t) for t in nodes]


@pytest.mark.parametrize("spec", [spec for spec in OPS if spec.differentiable], ids=lambda spec: spec.name)
def test_op_releases_graph_without_backward(lunar, without_gc, spec):
    def convert(value, grad):
        if isinstance(value, (tuple, list)):
            return type(value)(convert(item, grad) for item in value)
        if isinstance(value, np.ndarray):
            return lunar.Tensor(value, dtype=value.dtype, requires_grad=grad)
        return value

    case = spec.inputs()[0]
    args = [convert(value, i in spec.grad_args) for i, value in enumerate(case.args)]
    result = getattr(lunar.ops, spec.name)(*args, **case.kwargs)
    refs = _graph_refs(result)
    del result
    assert all(ref() is None for ref in refs)


def test_detach_releases_dense_graph(lunar, without_gc):
    from lunarlearn.nn.layers.dense import Dense

    first, last = Dense(3, activation="tanh"), Dense(1)
    x = lunar.Tensor([[0.25, -0.75]], requires_grad=True)
    refs = []

    def model(value):
        hidden = first(value)
        output = last(hidden)
        refs.extend((weakref.ref(hidden), weakref.ref(output)))
        return output

    detached = model(x).detach()
    assert not detached.requires_grad
    assert all(ref() is None for ref in refs)


def test_checkpoint_releases_enabled_forward(lunar, ops_backend, without_gc):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    refs = []

    def segment(value):
        with ops_backend.enabled_grad():
            hidden = value * 2
            result = hidden * value
        assert result.requires_grad
        refs.extend((weakref.ref(hidden), weakref.ref(result)))
        return result

    out = checkpoint(segment, x)
    # The checkpoint is still live but the first pass will never be reused.
    assert out.requires_grad and len(refs) == 2
    assert all(ref() is None for ref in refs)


def test_checkpoint_releases_outer_graph_without_backward(lunar, without_gc):
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([3.0], requires_grad=True)
    out = checkpoint(lambda v: v * v, x.clone())
    refs = _graph_refs(out)
    del out
    assert all(ref() is None for ref in refs)


@pytest.mark.gpu
def test_autocast_releases_graph_without_backward(lunar, gpu, without_gc, monkeypatch):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    x = lunar.Tensor(gpu.ones((2, 2), dtype=gpu.float32), requires_grad=True)
    with amp.autocast():
        out = x @ x
        assert out.device == "gpu" and out.dtype == gpu.float16
        refs = _graph_refs(out)
    del out
    assert all(ref() is None for ref in refs)


@pytest.mark.gpu
def test_forward_gpu_memory_returns_to_baseline(lunar, gpu, without_gc):
    from lunarlearn.core.backend import backend
    from lunarlearn.nn.layers.dense import Dense

    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    first, last = Dense(16, activation="tanh"), Dense(2)
    x = lunar.Tensor(gpu.ones((8, 4), dtype=gpu.float32))
    # Allocate lazy weights and initialize GPU kernels before measuring.
    with backend.no_grad():
        last(first(x))
    pool = gpu.get_default_memory_pool()
    baseline = pool.used_bytes()
    for _ in range(5):
        out = last(first(x))
        assert out.device == "gpu" and out.requires_grad
        del out
    assert pool.used_bytes() == baseline


def test_backward_passes_hook_gradient_and_releases_graph(lunar, without_gc):
    x = lunar.Tensor([0.5, -1.25], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)
    hidden = x * x
    ref_hidden = ref_x * ref_x
    hidden.register_grad_hook(lambda grad: grad * 3)
    ref_hidden.register_hook(lambda grad: grad * 3)
    out = (hidden + x).retain_grad()
    expected = ref_hidden + ref_x
    expected.retain_grad()
    intermediate = weakref.ref(hidden)
    del hidden

    for grad, retain in [(np.array([2.0, -0.5]), True), (np.array([-0.25, 4.0]), False)]:
        expected.backward(to_torch(grad), retain_graph=retain)
        out.backward(grad, retain_graph=retain)
        assert_close_torch(out.grad, expected.grad)
        assert_close_torch(x.grad, ref_x.grad)
        assert (intermediate() is not None) == retain
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        out.backward(grad)


@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpoint"])
def test_retained_graph_released_with_result(lunar, without_gc, checkpointed):
    # D-091: a graph kept by retain_graph=True also goes away with its last reference.
    from lunarlearn.core.tensor import checkpoint

    x = lunar.Tensor([0.5, -1.25], requires_grad=True)
    ref_x = to_torch(x, requires_grad=True)

    def segment(value):
        return lunar.ops.tanh(value * value)

    hidden = checkpoint(segment, x) if checkpointed else segment(x)
    out = (hidden * x).sum()
    expected = (torch_checkpoint(lambda v: (v * v).tanh(), ref_x, use_reentrant=False) * ref_x).sum()
    refs = _graph_refs(out)
    del hidden
    expected.backward(retain_graph=True)
    out.backward(retain_graph=True)
    assert_close_torch(x.grad, ref_x.grad)
    assert all(ref() is not None for ref in refs)
    del out
    assert all(ref() is None for ref in refs)
