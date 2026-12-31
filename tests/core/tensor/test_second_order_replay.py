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
