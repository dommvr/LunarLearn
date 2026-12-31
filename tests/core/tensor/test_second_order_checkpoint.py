"""Differentiable gradients through recomputed segments, against the same graph without them."""

import weakref

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.core.tensor import checkpoint
from lunarlearn.nn.layers import CheckpointBlock, Dense
from lunarlearn.nn.regularizers import Activity, FisherLogit
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.tensor.test_graph_release import without_gc as without_gc


def _layers(lunar, xp, *layers, size=3):
    """Initialize layers of `size` nodes with fixed weights for repeated runs."""
    rng = np.random.default_rng(42)
    for layer in layers:
        layer.initialize((size,))
        layer.W.data[...] = xp.asarray(rng.normal(size=layer.W.shape))
    return layers


def _penalized_backward(lunar, y, x, layers, extra=0):
    """Backpropagate mean(y**2) + ||dy/dx||**2 and return all results as arrays."""
    g, = lunar.autograd.grad(y.sum() + extra, x, create_graph=True)
    loss = (y * y).mean() + (g * g).sum() + extra
    loss.backward()
    return [y.data, g.data, loss.data, x.grad, *(p.grad for layer in layers for p in layer.parameters())]


def _assert_same(xp, actual, expected):
    for value, ref in zip(actual, expected, strict=True):
        assert value.dtype == ref.dtype
        xp.testing.assert_allclose(value, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["plain", "dropout", "nested", "block", "shared-input"])
def test_penalty(lunar, ops_backend, kind):
    xp = ops_backend.xp

    def run(wrapped):
        lunar.set_seed(5)
        first, second, head = layers = _layers(
            lunar, xp, *(Dense(3, activation=name) for name in ("tanh", "softplus", "linear")))
        x = lunar.Tensor(np.random.default_rng(1).normal(size=(2, 3)), requires_grad=True)
        call = checkpoint if wrapped else lambda fn, *args: fn(*args)

        def segment(v):
            h = first(v)
            if kind == "dropout":
                h = lunar.ops.dropout(h, 0.5, training=True)
            if kind == "shared-input":
                h = h * x  # a captured tensor besides the argument
            return call(second, h) if kind == "nested" else second(h)

        run_segment = CheckpointBlock(segment) if wrapped and kind == "block" else lambda v: call(segment, v)
        # The input of the segment is an intermediate, so its gradient continues outside.
        return _penalized_backward(lunar, head(run_segment(x * 2)), x, layers)

    _assert_same(xp, run(True), run(False))


def test_third_order(lunar, ops_backend):
    def run(call):
        x = lunar.Tensor([0.3, -0.7], requires_grad=True)
        value = call(lambda v: lunar.ops.tanh(v) * v, x)
        results = []
        for _ in range(3):
            value, = lunar.autograd.grad(value.sum(), x, create_graph=True)
            results.append(value.data)
        return results

    _assert_same(ops_backend.xp, run(checkpoint), run(lambda fn, v: fn(v)))


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mode", ["output", "backward", "penalty-only"])
def test_activity_penalties(lunar, ops_backend, nested, mode):
    xp = ops_backend.xp

    def run(wrapped, mode):
        first, last = layers = _layers(
            lunar, xp, Dense(3, activation="tanh", bias=False), Dense(3, activation="softmax", bias=False))
        first.activity_regularizer = Activity(0.5, mode="l2")
        last.activity_regularizer = FisherLogit(0.25)
        x = lunar.Tensor([[0.5, -1., 0.2], [1., 2., -0.4]], requires_grad=True)

        def segment(v):
            h = first(v)
            return checkpoint(last, h) if wrapped and nested else last(h)

        y = checkpoint(segment, x * 2) if wrapped else segment(x * 2)
        a, = first.pop_activity_penalties()
        b, = last.pop_activity_penalties()
        if mode == "output":
            results = _penalized_backward(lunar, y[:, :1], x, layers, extra=3 * a - 2 * b)
        elif mode == "backward":
            (y[:, 0].sum() + 3 * a - 2 * b).backward(create_graph=True)
            results = [x.grad, x.grad_tensor.data]
            (x.grad_tensor ** 2).sum().backward()
            results += [x.grad, first.W.grad, last.W.grad]
        else:
            # Only the penalty needs a gradient, so the output of the segment has no seed.
            g, = lunar.autograd.grad(a, x, create_graph=True)
            results = [g.data, *(t.data for t in lunar.autograd.grad((g * g).sum(), (x, first.W)))]
        assert first.pop_activity_penalties() == last.pop_activity_penalties() == []
        return results

    _assert_same(xp, run(True, mode), run(False, mode))


def test_replay_runs_hooks_once(lunar, ops_backend):
    def run(call, create_graph):
        activations, gradients = [], []
        x = lunar.Tensor([0.5, -1.], requires_grad=True)

        def segment(v):
            h = v * v
            h.register_activation_hook(lambda out: activations.append(1) or out * 0.5)
            h.register_grad_hook(lambda g: gradients.append(type(g)) or g * 3)
            return lunar.ops.tanh(h)

        y = call(segment, x)
        g, = lunar.autograd.grad(y.sum(), x, create_graph=create_graph)
        # A rule that ran these hooks again would call them more often than the repeated forward.
        second = lunar.autograd.grad(g.sum(), x)[0].data if create_graph else None
        return g.data, second, len(activations), gradients

    direct, second, count, _ = run(lambda fn, v: fn(v), True)
    assert count == 1
    ordinary, _, count, gradients = run(checkpoint, False)
    assert count == 2 and len(gradients) == 1
    actual, actual_second, count, gradients = run(checkpoint, True)
    # The second pass visits the hidden tensor again through the graph of the gradient.
    assert count == 2 and set(gradients) == {lunar.Tensor, ops_backend.xp.ndarray}
    _assert_same(ops_backend.xp, (actual, ordinary, actual_second), (direct, direct, second))


def test_unsupported_operation(lunar, ops_backend, without_gc):
    x = lunar.Tensor([[2., 0.5], [0.5, 1.]], requires_grad=True)
    w = lunar.Tensor([[1., 0.2], [0.1, 3.]], requires_grad=True)
    alive = []

    def segment(a, b):
        h = a * a
        alive.append(weakref.ref(h))
        return h * lunar.ops.inv(b)

    y = checkpoint(segment, x, w).sum()
    # The path to x does not contain inv, whose gradient has no rule.
    g, = lunar.autograd.grad(y, x, create_graph=True)
    xp = ops_backend.xp
    xp.testing.assert_allclose(lunar.autograd.grad(g.sum(), x)[0].data, 2 * xp.linalg.inv(w.data))
    with pytest.raises(NotImplementedError, match="inv"):
        lunar.autograd.grad(y, w, create_graph=True)
    assert x.grad is w.grad is None
    del g, y
    assert all(ref() is None for ref in alive)


def test_graph_lifetime(lunar, ops_backend, without_gc):
    replayed = []

    def segment(v):
        h = lunar.ops.tanh(v)
        replayed.append(weakref.ref(h))
        return h * h

    def count():
        return sum(ref() is not None for ref in replayed)

    x = lunar.Tensor([0.5, -1.], requires_grad=True)
    y = checkpoint(segment, x).sum()
    assert count() == 0
    lunar.autograd.grad(y, x, retain_graph=True)
    assert len(replayed) == 2 and count() == 0

    # d(h * h)/dh contains h, so the graph of the gradient keeps it until its own backward pass.
    g, = lunar.autograd.grad(y, x, create_graph=True)
    assert len(replayed) == 3 and count() == 1
    penalty = (g * g).sum()
    penalty.backward()
    assert count() == 0
    # Without a backward pass, dropping the gradient frees the graph as well.
    y = checkpoint(segment, x).sum()
    g, = lunar.autograd.grad(y, x, create_graph=True)
    assert count() == 1
    del g
    assert count() == 0


@pytest.mark.parametrize("fail", [False, True], ids=["replayed", "interrupted"])
def test_kept_side_result_does_not_hold_the_replay(lunar, ops_backend, without_gc, fail):
    kept, hidden = [], []

    def segment(v):
        h = lunar.ops.tanh(v)
        kept.append(lunar.ops.exp(h))
        hidden.append(weakref.ref(h))
        if fail and len(kept) == 2:
            raise ValueError("interrupted")
        return h * h

    x = lunar.Tensor([0.5, -1.], requires_grad=True)
    y = checkpoint(segment, x).sum()
    if fail:
        with pytest.raises(ValueError, match="interrupted"):
            y.backward()
    else:
        y.backward()
    # The caller still owns exp(h), whose graph would otherwise lead back to h.
    assert len(kept) == 2 and all(ref() is None for ref in hidden)


def test_backward_with_a_frozen_input(lunar, ops_backend):
    x = lunar.Tensor([0.5, -1.], requires_grad=True)
    w = lunar.Tensor([2., 3.], requires_grad=True)
    y = checkpoint(lambda a, b: a * a * b, x, w)
    w.requires_grad = False
    y.sum().backward(create_graph=True)
    ops_backend.xp.testing.assert_allclose(x.grad, [2., -6.])
    assert w.grad is w.grad_tensor is None
    second, = lunar.autograd.grad(x.grad_tensor.sum(), x)
    ops_backend.xp.testing.assert_allclose(second.data, [4., 6.])


@pytest.mark.gpu
def test_autocast(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1024)

    def run(wrapped):
        first, second = _layers(lunar, gpu, Dense(3, activation="tanh"), Dense(3))
        x = lunar.Tensor(np.random.default_rng(1).normal(size=(2, 3)), requires_grad=True)
        dtypes = []

        def segment(v):
            h = first(v)
            dtypes.append(h.dtype)
            return second(h)

        with amp.autocast():
            y = checkpoint(segment, x) if wrapped else segment(x)
        g, = lunar.autograd.grad(amp.scale_loss(y.sum()), x, create_graph=True)
        g = amp.unscale(g)
        amp.scale_loss((g * g).sum()).backward()
        amp.update_scale()
        assert set(dtypes) == {np.dtype("float16")}
        # The last bias does not affect the gradient of the input.
        return [y.data, g.data, x.grad, first.W.grad, first.b.grad, second.W.grad]

    for value, ref in zip(run(True), run(False), strict=True):
        assert value.dtype == ref.dtype
        gpu.testing.assert_array_equal(value, ref)
