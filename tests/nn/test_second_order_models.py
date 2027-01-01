"""Hessian-vector products and input-gradient penalties on complete networks."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.nn.layers import Conv2D, Dense, LayerNorm
from lunarlearn.nn.transformer import EncoderBlock
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def _reference_inputs(x, layers):
    params = tuple(p for layer in layers for p in layer.parameters())
    refs = {p: to_torch(p.data, requires_grad=True) for p in params}
    tx = to_torch(x, requires_grad=True)
    return (x, *params), (tx, *refs.values()), refs


def _dense(x, layer, refs):
    return F.linear(x, refs[layer.W], refs[layer.b].flatten())


def _check_hvp(out, target, xs, txs):
    assert_close_torch(out, target)
    grads = autograd.grad((out * out).mean(), xs, create_graph=True)
    expected = torch.autograd.grad(target.square().mean(), txs, create_graph=True)
    rng = np.random.default_rng(23)
    vectors = [rng.normal(size=t.shape) for t in xs]
    projected = sum((g * Tensor(v)).sum() for g, v in zip(grads, vectors, strict=True))
    ref_projected = sum((g * to_torch(v)).sum() for g, v in zip(expected, vectors, strict=True))
    hvp = autograd.grad(projected, xs)
    ref = torch.autograd.grad(ref_projected, txs)
    for actual, value in zip(hvp, ref, strict=True):
        assert_close_torch(actual, value)


def _check_penalties(out, target, xs, txs):
    # Each example has one score. The final bias drops out of its input gradient.
    g, = autograd.grad(out.sum(), xs[0], create_graph=True)
    tg, = torch.autograd.grad(target.sum(), txs[0], create_graph=True)
    assert_close_torch(g, tg)
    lengths = ops.norm(g.reshape(g.shape[0], -1), axis=1, eps=0)
    expected = tg.flatten(1).norm(dim=1)
    for offset in (1, 0):
        penalty = ((lengths - offset) ** 2).mean()
        ref = ((expected - offset) ** 2).mean()
        assert_close_torch(penalty, ref)
        grads = autograd.grad(penalty, xs[1:], retain_graph=True, allow_unused=True)
        targets = torch.autograd.grad(ref, txs[1:], retain_graph=True, allow_unused=True)
        for actual, value in zip(grads, targets, strict=True):
            if value is None:
                assert actual is None
            else:
                assert_close_torch(actual, value)


@pytest.mark.parametrize("activation", ["gelu", "softplus"])
def test_mlp(ops_backend, activation):
    x = Tensor(np.random.default_rng(42).normal(size=(3, 4)), requires_grad=True)
    hidden, head = Dense(5, activation=activation), Dense(1)
    out = head(hidden(x))
    xs, txs, refs = _reference_inputs(x, (hidden, head))
    h = _dense(txs[0], hidden, refs)
    h = F.gelu(h, approximate="tanh") if activation == "gelu" else F.softplus(h)
    target = _dense(h, head, refs)
    _check_penalties(out, target, xs, txs)
    _check_hvp(out, target, xs, txs)


def test_conv_network(ops_backend):
    x = Tensor(np.random.default_rng(42).normal(size=(2, 2, 6, 6)), requires_grad=True)
    conv = Conv2D(3, 3, strides=2, activation="leaky_relu")
    norm, head = LayerNorm(axis=None), Dense(1)
    out = head(norm(conv(x)).reshape(2, -1))
    xs, txs, refs = _reference_inputs(x, (conv, norm, head))
    z = F.conv2d(txs[0], refs[conv.W].flatten(0, 1), refs[conv.b].flatten(), stride=2)
    h = F.layer_norm(F.leaky_relu(z), z.shape[1:], refs[norm.W], refs[norm.b])
    target = _dense(h.flatten(1), head, refs)
    _check_penalties(out, target, xs, txs)
    _check_hvp(out, target, xs, txs)


def test_encoder_attention_hvp(ops_backend):
    x = Tensor(np.random.default_rng(42).normal(size=(2, 3, 4)), requires_grad=True)
    block = EncoderBlock(4, 2, ff_layer1_nodes=7, ff_layer2_nodes=4, norm_position="pre")
    out, _ = block(x)
    xs, txs, refs = _reference_inputs(x, (block,))
    attn = block.mhattention
    z = F.layer_norm(txs[0], (4,), refs[block.norm1.W], refs[block.norm1.b])

    def heads(weight):
        return (z @ refs[weight]).reshape(2, 3, 2, 2).transpose(1, 2)

    # Explicit attention keeps the reference differentiable through the softmax.
    q, k, v = map(heads, (attn.Wq, attn.Wk, attn.Wv))
    probs = (q @ k.transpose(-2, -1) / np.sqrt(2)).softmax(dim=-1)
    residual = txs[0] + (probs @ v).transpose(1, 2).reshape(2, 3, 4) @ refs[attn.Wo]
    h = F.layer_norm(residual, (4,), refs[block.norm2.W], refs[block.norm2.b])
    ff = block.feedforward
    target = residual + _dense(F.relu(_dense(h, ff.dense1, refs)), ff.dense2, refs)
    _check_hvp(out, target, xs, txs)
