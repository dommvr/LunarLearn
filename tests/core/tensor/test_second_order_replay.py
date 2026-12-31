"""Graph lifetime and derivatives of activity penalty seeds in checkpoint replay."""

import weakref

import pytest

from lunarlearn.core.tensor import checkpoint
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.regularizers import Activity
from tests.core.ops_checks import ops_backend as ops_backend
from tests.core.tensor.test_graph_release import without_gc as without_gc
from tests.helpers import assert_close_torch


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
