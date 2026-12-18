"""Shape transforms, stochastic depth and checkpoint recomputation."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import ModuleList, Sequential
from lunarlearn.nn.layers import (
    BatchNorm1D, CheckpointBlock, Concat, Dense, Dropout, DropPath, LambdaLayer, LeakyReLU, Reshape,
)
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


def _check(out, expected, pairs):
    assert_close_torch(out, expected)
    grad = np.random.default_rng(42).normal(size=out.shape).astype(out.dtype)
    out.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    for value, ref in pairs:
        assert backend.device_of(value.data) == out.device == backend.get_device()
        assert_close_torch(value.grad, ref.grad)


@pytest.mark.parametrize("shape", [
    pytest.param((2, 12)),
    pytest.param((2, 3, 4)),
    (2, 2, 2, 3),
])
@pytest.mark.parametrize("target", [(-1,), (-1, 3, 4)])
def test_reshape(lunar, shape, target):
    layer = Reshape(*target)
    layer.initialize(shape[1:])
    x = Tensor(np.random.randn(*shape), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    _check(layer(x), tx.reshape(target), [(x, tx)])


@pytest.mark.parametrize("shape", [
    pytest.param((2, 12)),
    pytest.param((2, 3, 4)),
    (2, 2, 2, 3),
])
@pytest.mark.parametrize("alpha", [0.01, 0.3])
def test_leaky(lunar, shape, alpha):
    layer = LeakyReLU(alpha)
    layer.initialize(shape[1:])
    assert layer.output_shape == shape[1:]
    x = Tensor(np.linspace(-2, 1, 24).reshape(shape), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    _check(layer(x), F.leaky_relu(tx, alpha), [(x, tx)])


@pytest.mark.parametrize("axis", [0, 1])
def test_concat(lunar, axis):
    xs = [Tensor(np.random.randn(*shape), requires_grad=True)
          for shape in [(2, 3, 4, 5), (1, 3, 4, 5) if axis == 0 else (2, 1, 4, 5)]]
    refs = [to_torch(x, requires_grad=True) for x in xs]
    _check(Concat(axis)(xs), torch.cat(refs, dim=axis), zip(xs, refs, strict=True))


def test_lambda(lunar):
    x = Tensor(np.random.randn(3, 4), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    _check(LambdaLayer(lambda z: z * z + z)(x), tx.square() + tx, [(x, tx)])


@pytest.mark.parametrize("keep, training", [(0.35, True), (1.0, True), (0.35, False)])
def test_drop_path(lunar, keep, training):
    layer = DropPath(keep)
    if not training:
        layer.eval()
    x = Tensor(np.ones((1024, 2, 3, 4)), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    out = layer(x)
    mask = out.data[:, :1, :1, :1] != 0
    prob = keep if training else 1.0
    assert abs(mask.mean() - prob) < 0.06
    _check(out, tx * torch.tensor(mask) / prob, [(x, tx)])


@pytest.mark.parametrize("keep", [0, -0.1, 1.1])
def test_drop_path_probability(lunar, keep):
    with pytest.raises(ValueError):
        DropPath(keep)


@pytest.mark.parametrize("keep", [1.0, 0.5])
def test_ready_checkpoint(ops_backend, keep):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    block = Sequential(Dense(6), Dropout(keep), Dense(4))
    wrapped = CheckpointBlock(block)
    block(Tensor(np.ones((1, 3))))
    for n in (5, 2):
        data = np.random.randn(n, 3)
        grad = backend.xp.asarray(np.random.randn(n, 4), dtype=backend.DTYPE)
        results = []
        for model in (block, wrapped):
            block.zero_grad()
            x = Tensor(data, requires_grad=True)
            backend.set_seed(27)
            out = model(x)
            out.backward(grad)
            results.append([out.data.copy(), x.grad.copy(), *(p.grad.copy() for p in block.parameters())])
        for actual, expected in zip(*results, strict=True):
            assert_close_torch(actual, expected)
    wrapped.eval()
    fresh = CheckpointBlock([Dense(6), Dropout(keep), Dense(4)])
    fresh.eval()
    fresh.load_state_dict(wrapped.state_dict())
    assert_close_torch(fresh(x), wrapped(x))


class _RecordDropout(Dropout):
    """Record the latest mask used by the forward that produced the returned values."""

    mask = None

    def forward(self, x):
        out = super().forward(x)
        self.nonzero = (x.data != 0).all()
        self.mask = to_torch(out) != 0
        return out


@pytest.mark.parametrize("ops_backend", [
    pytest.param("cpu"),
    pytest.param("gpu", marks=pytest.mark.gpu),
], indirect=True)
def test_lazy_checkpoint(ops_backend):
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    backend.set_seed(37)
    a, b = Dense(6), Dense(4)
    first, second = _RecordDropout(0.5), _RecordDropout(0.5)
    x = Tensor(np.random.randn(8, 3), requires_grad=True)
    out = CheckpointBlock([a, first, b, second])(x)
    # A zero preactivation would make the corresponding dropout mask ambiguous.
    assert first.nonzero and second.nonzero
    pairs = [(p, to_torch(p, requires_grad=True)) for p in (x, a.W, a.b, b.W, b.b)]
    tx, w1, b1, w2, b2 = (ref for _, ref in pairs)
    hidden = F.linear(tx, w1, b1.flatten()) * first.mask * 2
    expected = F.linear(hidden, w2, b2.flatten()) * second.mask * 2
    _check(out, expected, pairs)


@pytest.mark.parametrize("ops_backend", [
    pytest.param("cpu"),
    pytest.param("gpu", marks=pytest.mark.gpu),
], indirect=True)
def test_nested_lazy_checkpoint(ops_backend):
    # Only a layer inside a nested container lacks weights; the block must still find it.
    if backend.get_device() == "gpu":
        backend.set_dtype("float32")
    backend.set_seed(41)
    a, b = Dense(16), Dense(4)
    a.initialize((3,))
    first, second = _RecordDropout(0.5), _RecordDropout(0.5)
    x = Tensor(np.random.randn(8, 3), requires_grad=True)
    out = CheckpointBlock([a, first, Sequential(b, second)])(x)
    assert first.nonzero and second.nonzero
    pairs = [(p, to_torch(p, requires_grad=True)) for p in (x, a.W, a.b, b.W, b.b)]
    tx, w1, b1, w2, b2 = (ref for _, ref in pairs)
    hidden = F.linear(tx, w1, b1.flatten()) * first.mask * 2
    expected = F.linear(hidden, w2, b2.flatten()) * second.mask * 2
    _check(out, expected, pairs)


@pytest.mark.parametrize("ready", [True, False])
def test_checkpoint_statistics(lunar, ready):
    bn = BatchNorm1D()
    if ready:
        bn.initialize((3,))
    ref = torch.nn.BatchNorm1d(3, momentum=0.1).double()
    x = Tensor(np.random.randn(5, 3), requires_grad=True)
    tx = to_torch(x, requires_grad=True)
    out = CheckpointBlock([bn])(x)
    expected = checkpoint(ref, tx, use_reentrant=True)
    assert_close_torch(bn.running_mean.ravel(), ref.running_mean)
    assert_close_torch(bn.running_var.ravel(), ref.running_var)
    _check(out, expected, [(x, tx)])
    assert ref.num_batches_tracked.item() == 2
    assert_close_torch(bn.running_mean.ravel(), ref.running_mean)
    assert_close_torch(bn.running_var.ravel(), ref.running_var)
    assert_close_torch(bn.W.grad.ravel(), ref.weight.grad)
    assert_close_torch(bn.b.grad.ravel(), ref.bias.grad)


@pytest.mark.parametrize("container", [ModuleList, CheckpointBlock])
def test_weightless_checkpoint(lunar, container):
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return x * 2

    leaf = LambdaLayer(counted)
    block = CheckpointBlock(container([leaf]) if container is ModuleList else container(leaf))
    for step in range(3):
        x = Tensor(np.ones((2, 4)), requires_grad=True)
        before = calls
        out = block(x)
        if step:
            assert calls - before == 1
        out.backward(np.ones(out.shape))
        np.testing.assert_array_equal(x.grad, 2)


@pytest.mark.parametrize("target,expected", [((-1, 3, 4), (3, 4)), ((-1,), None), ((2, -1), None)])
def test_reshape_output_shape(lunar, target, expected):
    layer = Reshape(*target)
    layer.initialize((12,))
    assert layer.output_shape == expected
    for batch in (1, 5):
        out = layer(Tensor(np.ones((batch, 12))))
        if expected is not None:
            assert out.shape == (batch, *expected)


@pytest.mark.xfail(strict=True, reason="K-473")
def test_checkpoint_lazy_mha(lunar):
    from lunarlearn.nn.layers import BaseLayer
    from lunarlearn.nn.transformer import MultiHeadAttention

    class RecordingAttention(BaseLayer):
        def __init__(self):
            super().__init__(trainable=True)
            self.mha = MultiHeadAttention(8, 2, keep_prob=0.5)
            self.outputs = []

        def forward(self, x):
            out = self.mha(x)[0]
            self.outputs.append(out.data.copy())
            return out

    backend.set_seed(41)
    layer = RecordingAttention()
    block = CheckpointBlock(layer)
    block.train()
    for step in range(3):
        x = Tensor(np.random.randn(2, 4, 8), requires_grad=True)
        before = len(layer.outputs)
        out = block(x)
        calls = len(layer.outputs)
        if step:
            assert calls - before == 1
        out.backward(np.ones(out.shape))
        assert len(layer.outputs) == calls + 1
        np.testing.assert_array_equal(layer.outputs[-1], out.data)
