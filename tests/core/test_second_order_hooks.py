"""Hooks, frozen weights and accumulation with differentiable gradients, against PyTorch."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.nn.layers import Dense, Embedding
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("site", ["leaf", "intermediate", "output"])
@pytest.mark.parametrize("backward", [False, True], ids=["grad", "backward"])
def test_hook_result_is_differentiated(lunar, ops_backend, site, backward):
    x = lunar.Tensor([0.5, -1.5, 2.], requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    calls = []

    def graph(v, register):
        h = v ** 3
        y = (h * v).sum()
        node = {"leaf": v, "intermediate": h, "output": y}[site]
        # Nonlinear in g, so a constant replacement would give another second derivative.
        getattr(node, register)(lambda g: calls.append(type(g)) or g * g * 0.5)
        getattr(node, register)(lambda g: None)
        return y

    y, ty = graph(x, "register_grad_hook"), graph(tx, "register_hook")
    expected, = torch.autograd.grad(ty, tx, create_graph=True)
    if backward:
        y.backward(create_graph=True)
        first = x.grad_tensor
        assert_close_torch(x.grad, expected)
    else:
        first, = lunar.autograd.grad(y, x, create_graph=True)
    assert calls == [torch.Tensor, lunar.Tensor]
    assert_close_torch(first, expected)
    if site == "leaf":
        # Remove the hooks, because the second pass would reach x again.
        x._grad_hooks.clear()
        tx._backward_hooks.clear()
    second, = lunar.autograd.grad(first.sum(), x)
    assert_close_torch(second, torch.autograd.grad(expected.sum(), tx)[0])


def test_hook_must_return_a_tensor(lunar, ops_backend):
    x = lunar.Tensor([2.], requires_grad=True)
    x.register_grad_hook(lambda g: g.data * 2)
    y = x * x
    with pytest.raises(TypeError, match="Tensor or None"):
        lunar.autograd.grad(y, x, create_graph=True)
    with pytest.raises(TypeError, match="Tensor or None"):
        y.backward(create_graph=True)
    assert x.grad is x.grad_tensor is None


def test_embedding_padding(lunar, ops_backend):
    layer = Embedding(5, 3, padding_idx=1)
    ids = np.array([[0, 1, 0], [4, 1, 2]])
    x = lunar.Tensor(ids, dtype="int64")
    out = layer(x)
    # A nonzero row shows that only its gradient is masked, not its value.
    layer.W.data[1] = 0.5
    out = layer(x)
    ref = to_torch(layer.W.data, requires_grad=True)
    expected = F.embedding(torch.from_numpy(ids), ref, padding_idx=1)
    grads = lunar.autograd.grad((out ** 3).sum(), layer.W, create_graph=True)
    refs = torch.autograd.grad((expected ** 3).sum(), ref, create_graph=True)
    assert_close_torch(grads[0], refs[0])
    v = np.random.default_rng(42).normal(size=ref.shape)
    hvp, = lunar.autograd.grad((grads[0] * lunar.Tensor(v)).sum(), layer.W)
    ref_hvp, = torch.autograd.grad((refs[0] * to_torch(v)).sum(), ref)
    assert_close_torch(hvp, ref_hvp)
    assert not hvp.data[1].any() and hvp.data[0].all()


def test_frozen_layer(lunar, ops_backend):
    hidden, head = Dense(4, activation="tanh"), Dense(1)
    x = lunar.Tensor(np.random.default_rng(42).normal(size=(3, 2)), requires_grad=True)
    head(hidden(x))
    head.freeze()
    out = head(hidden(x))
    tx, w1, b1, w2 = (to_torch(t.data, requires_grad=True) for t in (x, hidden.W, hidden.b, head.W))
    expected = (tx @ w1.T + b1.flatten()).tanh() @ w2.detach().T

    g, = lunar.autograd.grad(out.sum(), x, create_graph=True)
    ref, = torch.autograd.grad(expected.sum(), tx, create_graph=True)
    assert_close_torch(g, ref)
    penalty = (g * g).sum()
    with pytest.raises(RuntimeError, match="not used"):
        lunar.autograd.grad(penalty, head.W, retain_graph=True)
    *grads, unused = lunar.autograd.grad(penalty, (x, hidden.W, hidden.b, head.W), allow_unused=True)
    assert unused is None
    for value, target in zip(grads, torch.autograd.grad(ref.square().sum(), (tx, w1, b1)), strict=True):
        assert_close_torch(value, target)


@pytest.mark.parametrize("create_graph", [False, True])
def test_microbatches_accumulate(lunar, ops_backend, create_graph):
    layer = Dense(2, activation="softplus")
    data = np.random.default_rng(42).normal(size=(6, 3))
    layer(lunar.Tensor(data))
    params = list(layer.parameters())

    def step(values):
        x = lunar.Tensor(values, requires_grad=True)
        y = layer(x)
        g, = lunar.autograd.grad(y.sum(), x, create_graph=True)
        loss = (y * y).sum() + ((lunar.ops.norm(g, axis=1) - 1) ** 2).sum()
        loss.backward(create_graph=create_graph)

    def collect():
        values = [p.grad for p in params] + ([p.grad_tensor.data for p in params] if create_graph else [])
        for p in params:
            p.zero_grad()
        return values

    step(data)
    whole = collect()
    step(data[:2])
    step(data[2:])
    for value, ref in zip(collect(), whole, strict=True):
        ops_backend.xp.testing.assert_allclose(value, ref, rtol=1e-10, atol=1e-12)
