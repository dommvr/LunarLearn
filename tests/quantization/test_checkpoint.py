"""Quantization recorded by checkpoint, compared with the same model without checkpoint."""

from contextlib import nullcontext

import numpy as np
import pytest

from lunarlearn.core import Tensor, ops
from lunarlearn.core.tensor.utils import checkpoint
from lunarlearn.nn import Module
from lunarlearn.nn.layers.checkpoint_block import CheckpointBlock
from lunarlearn.quantization.quantization import quantization_autocast
from lunarlearn.quantization.quantized_model import QuantizedModel

from .helpers import Linear, nf4_reference


class Net(Module):
    """Three weights, so that every gradient depends on the other compute weights."""

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(0)
        self.first = Linear(rng.normal(size=(4, 5)))
        self.second = Linear(rng.normal(size=(5, 3)))
        self.third = Linear(rng.normal(size=(3, 2)))

    def forward(self, x):
        return self.third(ops.tanh(self.second(ops.tanh(self.first(x)))))


def make_input():
    return Tensor(np.random.default_rng(1).normal(size=(6, 4)), requires_grad=True)


def run_pass(forward, backward_scope=nullcontext):
    """Return the output and gradients of sum(y**2) for new weights and a new input."""
    net, x = Net(), make_input()
    assert x.dtype == np.float64
    y = forward(net, x)
    loss = (y ** 2).sum()
    with backward_scope():
        loss.backward()
    return [y.numpy()] + [t.grad for t in (x, *net.parameters())]


def assert_same(actual, expected):
    assert len(actual) == len(expected) == 5
    for a, b in zip(actual, expected, strict=True):
        a, b = (v if isinstance(v, np.ndarray) else v.get() for v in (a, b))
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def assert_active_block_size(weight, block_size):
    values = weight.master.numpy()
    expected = values if block_size is None else nf4_reference(values, block_size)[1]
    np.testing.assert_allclose(weight.to_compute().numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("backward_scope", [
    nullcontext,
    lambda: quantization_autocast(block_size=7),
    lambda: quantization_autocast(enabled=False),
], ids=["outside", "other block size", "disabled"])
@pytest.mark.parametrize("block_size", [3, 64])
@pytest.mark.xfail(strict=True, reason="K-1051")
def test_quantized_model_with_checkpoint_block(device, block_size, backward_scope):
    def direct(net, x):
        return QuantizedModel(net, block_size=block_size)(x)

    def segment(net, x):
        return QuantizedModel(CheckpointBlock(net), block_size=block_size)(x)

    assert_same(run_pass(segment, backward_scope), run_pass(direct))


@pytest.mark.xfail(strict=True, reason="K-1051")
def test_plain_forward_ignores_quantization_at_backward(device):
    actual = run_pass(checkpoint, lambda: quantization_autocast(block_size=3))
    assert_same(actual, run_pass(lambda net, x: net(x)))


@pytest.mark.xfail(strict=True, reason="K-1051")
def test_nested_segment_with_disabled_quantization(device):
    def forward(call):
        def block(net, x):
            h = ops.tanh(net.first(x))
            with quantization_autocast(enabled=False):
                h = ops.tanh(call(net.second, h))
            return call(net.third, h)

        def run(net, x):
            with quantization_autocast(block_size=3):
                return call(lambda x: block(net, x), x)

        return run

    assert_same(run_pass(forward(checkpoint)), run_pass(forward(lambda fn, x: fn(x))))


@pytest.mark.parametrize("active", [None, 7])
@pytest.mark.parametrize("fails", [False, True])
def test_replay_leaves_callers_quantization(device, active, fails):
    net, x = Net(), make_input()
    calls = []

    def block(x):
        calls.append(x)
        y = net(x)
        if fails and len(calls) == 2:
            raise RuntimeError("replay failed")
        return y

    with quantization_autocast(block_size=3):
        loss = checkpoint(block, x).sum()
    with nullcontext() if active is None else quantization_autocast(block_size=active):
        with pytest.raises(RuntimeError, match="replay failed") if fails else nullcontext():
            loss.backward()
        assert len(calls) == 2
        assert_active_block_size(net.first.weight, active)
    assert_active_block_size(net.first.weight, None)


@pytest.mark.xfail(strict=True, reason="K-1051")
def test_second_order_through_segment(device):
    def run(call):
        net, x = Net(), make_input()
        with quantization_autocast(block_size=3):
            y = call(net, x)
        (y ** 2).sum().backward(create_graph=True)
        penalty = (x.grad_tensor ** 2).sum()
        for t in (x, *net.parameters()):
            t.zero_grad()
        # The gradient penalty of a WGAN: weights receive d|dL/dx|^2 / dW.
        penalty.backward()
        return [y.numpy()] + [t.grad for t in (x, *net.parameters())]

    assert_same(run(checkpoint), run(lambda net, x: net(x)))
