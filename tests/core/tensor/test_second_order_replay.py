"""Graph lifetime and derivatives of activity penalty seeds in checkpoint replay."""

import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from lunarlearn.core.tensor import checkpoint
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.regularizers import Activity
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.tensor.test_graph_release import without_gc as without_gc
from tests.helpers import assert_close_torch, to_torch


def test_failed_differentiable_replay_releases_intermediates(lunar, ops_backend, without_gc):
    hidden, kept = [], []

    def segment(v):
        h = v * v
        hidden.append(weakref.ref(h))
        kept.append(h + 1)
        return lunar.ops.inv(h)

    x = lunar.Tensor([[2.]], requires_grad=True)
    y = checkpoint(segment, x)
    with pytest.raises(NotImplementedError, match="inv"):
        lunar.autograd.grad(y, x, create_graph=True)

    # The failed pass returned no gradient graph. Even keeping a side result of
    # the replay must not keep its private intermediates alive.
    assert len(kept) == len(hidden) == 2
    assert all(ref() is None for ref in hidden)
    # The checkpoint itself remains usable. d(1/x**2)/dx = -2/x**3.
    assert_close_torch(lunar.autograd.grad(y, x)[0], [[-0.25]])


def test_checkpoint_preserves_differentiable_penalty_seed(lunar, ops_backend):
    layer = Dense(1, bias=False)
    layer.initialize((1,))
    layer.W.data[...] = 2
    layer.activity_regularizer = Activity(0.5, mode="l2")
    x = lunar.Tensor([[3.]], requires_grad=True)
    u = lunar.Tensor(0.25, requires_grad=True)
    y = checkpoint(layer, x)
    penalty, = layer.pop_activity_penalties()

    # y = 2x and p = y**2/2. With seeds 1 and u, dx = 2 + 4ux.
    dx, = lunar.autograd.grad((y, penalty), x, (None, u), create_graph=True)
    assert_close_torch(dx, [[5.]])
    dxx, dxu = lunar.autograd.grad(dx, (x, u))
    assert_close_torch(dxx, [[1.]])
    assert_close_torch(dxu, 12.)


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_select_output_and_penalty_paths(lunar, ops_backend, nested, create_graph):
    def run(wrapped):
        layer = Dense(1, bias=False)
        layer.initialize((1,))
        layer.W.data[...] = 3
        layer.activity_regularizer = Activity(0.5, mode="l2")
        x = lunar.Tensor([[2.]], requires_grad=True)
        z = lunar.Tensor([[1.]], requires_grad=True)
        calls = []

        def segment(v):
            layer(v)  # Only the penalty depends on W. Only the result depends on z.
            return v * v + z

        if wrapped:
            fn = (lambda v: checkpoint(segment, v)) if nested else segment
            y = checkpoint(fn, x)
        else:
            y = segment(x)
        penalty, = layer.pop_activity_penalties()
        y.register_grad_hook(lambda g: calls.append("y"))
        penalty.register_grad_hook(lambda g: calls.append("penalty"))
        options = dict(create_graph=create_graph, retain_graph=True)
        for output, unused in ((y, layer.W), (penalty, z)):
            with pytest.raises(RuntimeError, match="not used"):
                lunar.autograd.grad(output, (x, unused), **options)
            assert calls == []
            assert lunar.autograd.grad(output, unused, allow_unused=True, **options) == (None,)
            assert calls == []

        results = []
        for outputs in (y, penalty, (y, penalty)):
            grads = lunar.autograd.grad(outputs, (x, z, layer.W), allow_unused=True, **options)
            results.extend(grads)
        calls.clear()
        lunar.autograd.grad((y, penalty), layer.W, **options)
        assert calls == ["penalty"]
        return results

    for actual, ref in zip(run(True), run(False), strict=True):
        if ref is None:
            assert actual is None
        else:
            assert_close_torch(actual, ref.data)


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_skip_unrequested_branch_hook(lunar, ops_backend, nested, create_graph):
    def run(call):
        x = lunar.Tensor([2.], requires_grad=True)
        w = lunar.Tensor([3.], requires_grad=True)
        calls = []

        def segment(v):
            h = w * w
            h.register_grad_hook(lambda g: calls.append(1))
            return v * v + h

        fn = (lambda v: call(segment, v)) if nested else segment
        y = call(fn, x)
        dx, = lunar.autograd.grad(y, x, create_graph=create_graph, retain_graph=True)
        assert calls == []
        y.backward()
        assert calls == [1]
        return dx

    assert_close_torch(run(checkpoint), run(lambda fn, v: fn(v)).data)


@pytest.mark.parametrize("kind", ["single", "two", "nested", "activity", "dropout"])
def test_shared_replay_before_nonlinear_hook(lunar, ops_backend, kind):
    """All paths meet at h before g -> g**2, even across two live derivatives."""
    data = [[1.]] if kind != "dropout" else [[0.5]] * 16
    mask = None

    def run(wrapped, reference=False):
        nonlocal mask
        x = torch.tensor(data, dtype=torch.float64, requires_grad=True) if reference else lunar.Tensor(
            data, requires_grad=True)
        grad = torch.autograd.grad if reference else lunar.autograd.grad
        calls = []

        def hook(g):
            if reference:
                calls.append(g.detach().clone())
            else:
                calls.append(g.numpy() if isinstance(g, lunar.Tensor) else ops_backend.to_device(g, "cpu"))
            return g * g

        def inner(v):
            h = v * v
            if reference:
                h.register_hook(hook)
            else:
                h.register_grad_hook(hook)
            return h * h

        def call(fn, v):
            if reference:
                return torch_checkpoint(fn, v, use_reentrant=False)
            return checkpoint(fn, v) if wrapped else fn(v)

        if kind == "activity" and not reference:
            layer = Dense(1, bias=False)
            layer.initialize((1,))
            layer.W.data[...] = 1
            layer.activity_regularizer = Activity(0.5, mode="l2")

        def segment(v):
            nonlocal mask
            y = call(inner, v) if kind == "nested" else inner(v)
            if kind == "activity" and not reference:
                return layer(y)
            if kind == "dropout":
                if reference:
                    return y * mask
                out = lunar.ops.dropout(y, 0.5, training=True)
                if mask is None:
                    # Use the same Bernoulli draws on the independent torch graph.
                    mask = to_torch(out) / to_torch(y)
                return out
            return y

        y = call(segment, x)
        loss = (y * y).sum()
        if kind == "activity":
            loss = loss + (loss / 2 if reference else layer.pop_activity_penalties()[0])
        first, = grad(loss, x, create_graph=True)
        if kind == "two":
            first = first + grad(y.sum(), x, create_graph=True)[0]
        ordinary, = grad(first.sum(), x, retain_graph=True)
        second, = grad(first.sum(), x, create_graph=True)
        third, = grad(second.sum(), x)
        assert len(calls) == (5 if kind == "two" else 4)
        return first, ordinary, second, third, *calls

    lunar.set_seed(42)
    direct = run(False)
    lunar.set_seed(42)
    actual = run(True)
    expected = run(True, reference=True)
    for result, plain, ref in zip(actual, direct, expected, strict=True):
        assert_close_torch(result, ref)
        assert_close_torch(result, plain)


@pytest.mark.parametrize("finish", ["drop", "backward"])
def test_shared_replay_lifetime(lunar, ops_backend, without_gc, finish):
    hidden = []

    def segment(v):
        h = v * v
        hidden.append(weakref.ref(h))
        h.register_grad_hook(lambda g: g * g)
        return h * h

    x = lunar.Tensor([1.], requires_grad=True)
    y = checkpoint(segment, x)
    first, = lunar.autograd.grad(y * y, x, create_graph=True)
    other, = lunar.autograd.grad(y, x, create_graph=True)
    assert len(hidden) == 2 and hidden[-1]() is not None
    del other
    assert hidden[-1]() is not None
    if finish == "backward":
        first.backward()
        assert_close_torch(x.grad, [73760.])
    else:
        del first
    assert all(ref() is None for ref in hidden)
    if finish == "drop":
        again, = lunar.autograd.grad(y * y, x, create_graph=True)
        assert len(hidden) == 3
        assert_close_torch(again, [32.])
        assert_close_torch(lunar.autograd.grad(again, x)[0], [73760.])


def test_freeze_between_shared_passes(lunar, ops_backend):
    x = lunar.Tensor([2.], requires_grad=True)
    w = lunar.Tensor([3.], requires_grad=True)
    y = checkpoint(lambda v: v * v * w, x)
    dx, = lunar.autograd.grad(y, x, create_graph=True)
    w.requires_grad = False
    (dx + y).backward()
    assert_close_torch(x.grad, [18.])
    assert w.grad is None


def test_unrelated_derivative_does_not_keep_replay(lunar, ops_backend, without_gc):
    hidden = []

    def segment(v):
        h = v * v
        hidden.append(weakref.ref(h))
        return h * h

    x = lunar.Tensor([1.], requires_grad=True)
    u = lunar.Tensor([2.], requires_grad=True)
    y = checkpoint(segment, x)
    du, dx = lunar.autograd.grad((u * u, y), (u, x), create_graph=True)
    assert hidden[-1]() is not None
    del dx
    assert all(ref() is None for ref in hidden)
    assert_close_torch(du, [4.])


@pytest.mark.parametrize("kind", ["reused", "higher", "stored"])
def test_later_derivative_owns_the_replay(lunar, ops_backend, kind):
    """The replay must outlive the derivative that created it while a later one still reads it."""
    def run(call, reference=False):
        x = torch.tensor([1.], dtype=torch.float64, requires_grad=True) if reference else lunar.Tensor(
            [1.], requires_grad=True)
        grad = torch.autograd.grad if reference else lunar.autograd.grad
        calls = []

        def segment(v):
            h = v * v
            (h.register_hook if reference else h.register_grad_hook)(lambda g: calls.append(1) or g * g)
            return h * h

        y = call(segment, x * 1)  # an intermediate input, so ownership continues outside
        if kind == "stored":
            y.backward(create_graph=True)
            later = x.grad if reference else x.grad_tensor
            x.grad = None
            if not reference:
                x.zero_grad()
        else:
            first, = grad(y, x, create_graph=True)
            # "reused": a second gradient of y takes over the replay of the first one.
            # "higher": the derivative of first reads h without visiting the segment.
            later, = grad(y * y if kind == "reused" else first, x, create_graph=True)
            del first
        calls.clear()
        # One path leads through later, the other through y. Both meet at h before the hook.
        result, = grad(later * y, x)
        assert calls == [1]
        return result

    expected = run(lambda fn, v: torch_checkpoint(fn, v, use_reentrant=False), reference=True)
    assert_close_torch(run(checkpoint), expected)
    assert_close_torch(run(lambda fn, v: fn(v)), expected)


def test_seed_does_not_own_the_replay(lunar, ops_backend, without_gc):
    # d(v + 2)/dv = 1, so the gradient equals the seed, which the caller keeps.
    hidden = []

    def segment(v):
        h = v + 1
        hidden.append(weakref.ref(h))
        return h + 1

    x = lunar.Tensor([1.], requires_grad=True)
    seed = lunar.Tensor([3.], requires_grad=True)
    y = checkpoint(segment, x)
    dx, = lunar.autograd.grad(y, x, grad_outputs=seed, create_graph=True)
    assert_close_torch(dx, [3.])
    assert hidden[-1]() is not None
    del dx
    assert hidden[-1]() is None


def test_released_output_frees_the_segment_input(lunar, ops_backend, without_gc):
    layer = Dense(1)
    layer.initialize((1,))
    layer.activity_regularizer = Activity(0.5, mode="l2")
    x = lunar.Tensor([[2.]], requires_grad=True)
    h = x * 2
    y = checkpoint(layer, h)
    penalty, = layer.pop_activity_penalties()
    released = weakref.ref(h)
    del h
    assert released() is not None
    (y.sum() + penalty).backward()
    assert released() is None
    assert y.shape == (1, 1)  # The caller still holds both outputs here.


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("activity", [False, True])
@pytest.mark.parametrize("backward", [False, True])
def test_unfreeze_with_live_derivative(lunar, ops_backend, nested, activity, backward):
    def run(call):
        x = lunar.Tensor([[2.]], requires_grad=True)
        w = lunar.Tensor([[3.]], requires_grad=True)
        if activity:
            layer = Dense(1, bias=False)
            layer.initialize((1,))
            layer.W.data[...] = 1
            layer.activity_regularizer = Activity(0.5, mode="l2")

        def segment(v):
            h = w * w
            y = v * v * h
            return layer(y) if activity else y

        fn = (lambda v: call(segment, v)) if nested else segment
        y = call(fn, x)
        if activity:
            y = y + layer.pop_activity_penalties()[0]
        w.requires_grad = False
        dx, = lunar.autograd.grad(y, x, create_graph=True)
        w.requires_grad = True
        if backward:
            y.backward(retain_graph=True)
            dw = w.grad
        else:
            dw, = lunar.autograd.grad(y, w, retain_graph=True)
        return dx, dw

    reference = run(lambda fn, v: fn(v))
    for actual, expected in zip(run(checkpoint), reference, strict=True):
        assert actual is not None
        assert_close_torch(actual, expected)


def test_freeze_keeps_one_hook_sum(lunar, ops_backend):
    calls = []

    def hook(g):
        calls.append(g)
        return g * g

    def segment(v):
        h = v * v
        h.register_grad_hook(hook)
        return h * h + w

    x = lunar.Tensor([1.], requires_grad=True)
    w = lunar.Tensor([3.], requires_grad=True)
    y = checkpoint(segment, x)
    dx, = lunar.autograd.grad(y, x, create_graph=True)
    calls.clear()
    w.requires_grad = False
    (dx + y).backward()
    # dx = 2x (2h)**2, so the hook sees 16xh + 2h before squaring.
    assert len(calls) == 1
    assert_close_torch(calls[0], [18.])


@pytest.mark.parametrize("create_graph", [False, True])
def test_gradient_inside_segment(lunar, ops_backend, create_graph):
    def segment(a):
        with ops_backend.enabled_grad():
            y = checkpoint(lambda b: b ** 3, a)
            g, = lunar.autograd.grad(y, a, create_graph=create_graph, retain_graph=True)
            return y + g

    x = lunar.Tensor([2.], requires_grad=True)
    if create_graph:
        with pytest.raises(RuntimeError, match="create_graph=True.*outside.*checkpoint"):
            checkpoint(segment, x)
    else:
        y = checkpoint(segment, x)
        assert_close_torch(y, [20.])
        y.backward()
        assert_close_torch(x.grad, [12.])  # g is a constant.


@pytest.mark.parametrize("nested", [False, True])
def test_toggle_inputs_between_differentiable_passes(lunar, ops_backend, nested):
    x, w, z = (lunar.Tensor([v], requires_grad=True) for v in (2., 3., 5.))

    def product(v):
        h = w * w
        return v * v * h

    def segment(v):
        return (checkpoint(product, v) if nested else product(v)) + z * z

    def grad(output, *inputs):
        return lunar.autograd.grad(output, inputs, create_graph=True)

    y = checkpoint(segment, x)  # y = x**2 * w**2 + z**2
    # This replay covers all inputs, but does not visit the inner segment. Only the
    # inner replay made below has w frozen, so the outer one cannot reveal it.
    dz, = grad(y, z)
    w.requires_grad = False
    dx, = grad(y, x)
    w.requires_grad = True
    dw, = grad(y, w)
    assert_close_torch(dw, [24.])  # 2 * x**2 * w
    for actual, expected in zip(grad(dw, x, w), (24., 8.), strict=True):  # 4xw, 2x**2
        assert_close_torch(actual, [expected])

    # The other direction: x is frozen, then trained again.
    x.requires_grad = False
    dw, = grad(y, w)
    assert_close_torch(grad(dw, w)[0], [8.])
    x.requires_grad = True
    again, = grad(y, x)
    for actual, expected in zip(grad(again, x, w), (18., 24.), strict=True):  # 2w**2, 4xw
        assert_close_torch(actual, [expected])
    assert_close_torch(dx, [36.])
    assert_close_torch(dz, [10.])


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("activity", [False, True])
@pytest.mark.parametrize("mode", ["backward", "grad", "loss"])
def test_unfreeze_path_through_derivative(lunar, ops_backend, nested, activity, mode):
    def run(call):
        x = lunar.Tensor([[2.]], requires_grad=True)
        w = lunar.Tensor([[3.]], requires_grad=True)
        if activity:
            layer = Dense(1, bias=False)
            layer.initialize((1,))
            layer.W.data[...] = 1
            layer.activity_regularizer = Activity(0.5, mode="l2")

        def segment(v):
            y = v * v * (w * w)
            return layer(y) if activity else y

        fn = (lambda v: call(segment, v)) if nested else segment
        y = call(fn, x)
        if activity:
            y = y + layer.pop_activity_penalties()[0]
        w.requires_grad = False
        dx, = lunar.autograd.grad(y, x, create_graph=True)
        assert not w.requires_grad
        w.requires_grad = True
        if mode == "grad":
            return lunar.autograd.grad(dx, w)[0]
        (dx * dx + y if mode == "loss" else dx).backward()
        return w.grad

    # z = x²w², y = z or z + z²/2. At (2, 3), z = zx = 36 and zw = zxw = 24.
    slope = 37 if activity else 1
    dxw = 24 * slope + (36 * 24 if activity else 0)
    expected = 2 * (36 * slope) * dxw + 24 * slope if mode == "loss" else dxw
    direct = run(lambda fn, v: fn(v))
    actual = run(checkpoint)
    assert actual is not None
    assert_close_torch(actual, direct)
    assert_close_torch(actual, [[expected]])


def test_unfreeze_keeps_one_hook_sum(lunar, ops_backend):
    x = lunar.Tensor([2.], requires_grad=True)
    w = lunar.Tensor([3.], requires_grad=True)
    calls = []

    def segment(v):
        h = w * w
        h.register_grad_hook(lambda g: calls.append(g) or g * g)
        return v * v * h

    y = checkpoint(segment, x)
    w.requires_grad = False
    dx, = lunar.autograd.grad(y, x, create_graph=True)
    w.requires_grad = True
    (dx + y).backward()
    # d(dx + y)/dh = 2x + x². The hook squares the sum before multiplying by 2w.
    assert len(calls) == 1
    assert_close_torch(calls[0], [8.])
    assert_close_torch(w.grad, [384.])


@pytest.mark.parametrize("fail", [False, True])
def test_restore_frozen_inputs_after_replay(lunar, ops_backend, fail):
    x, w, z = (lunar.Tensor([v], requires_grad=True) for v in (2., 3., 5.))
    flags = []

    def segment(v):
        flags.append((w.requires_grad, z.requires_grad))
        if fail and len(flags) > 1:
            raise ValueError("failed replay")
        return v * (w * w + z)

    y = checkpoint(segment, x)
    w.requires_grad = z.requires_grad = False
    if fail:
        with pytest.raises(ValueError, match="failed replay"):
            y.backward()
    else:
        y.backward()
        assert_close_torch(x.grad, [14.])
    assert x.requires_grad and not w.requires_grad and not z.requires_grad
    assert w.grad is z.grad is None
    assert flags == [(True, True)] * 2
