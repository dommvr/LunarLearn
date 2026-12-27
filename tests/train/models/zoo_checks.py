"""Checks shared by the tests of all zoo models (F7).

`build` is a function without arguments that returns a new, uninitialized model.
Every check starts from it, so the lazy initialization is covered as well.
`shape` is the shape of an image batch, or a function that returns another input,
for example `partial(tokens, 3, 6, vocab)`.
"""

import pickle

import numpy as np
import torch
from torch import nn

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import BaseLayer, Dense
from lunarlearn.nn.layers.batchnorm import BatchNorm
from lunarlearn.nn.layers.conv_nd import ConvND
from lunarlearn.nn.optim.optimizers import SGD
from tests.helpers import assert_close_torch, to_torch


def image(*shape):
    """Return a normally distributed input on the current device."""
    return Tensor(np.random.randn(*shape).astype(np.dtype(backend.DTYPE)))


def tokens(batch, length, vocab):
    """Return random int64 token IDs (batch, length) in [0, vocab)."""
    return Tensor(np.random.randint(vocab, size=(batch, length)), dtype=backend.xp.int64)


def _sample(shape):
    return shape() if callable(shape) else image(*shape)


def predict(model, x):
    """Run the model in evaluation mode without a graph."""
    model.eval()
    with backend.no_grad():
        return model(x)


def waiting_layers(model):
    """Return the paths of layers that no forward pass has initialized."""
    return [name for name, m in model.named_modules() if isinstance(m, BaseLayer) and m._awaiting_initialization()]


def unused_layer(name, **children):
    """Return the state of a layer that never ran, as saved before F7.10b: settings without weights."""
    return {"_type": name, **children, "training": True, "lr_scale": 1.0, "frozen": False,
            "weight_decay_scale": 1.0, "decay_exempt": False}


def backward(model, x, seed=0):
    """Clear gradients and backpropagate a fixed random projection of the output."""
    model.train()
    model.zero_grad()
    y = model(x)
    upstream = np.random.default_rng(seed).standard_normal(y.shape)
    y.backward(backend.xp.asarray(upstream, dtype=y.data.dtype))
    return y


def assert_same_state(actual, expected, path=""):
    """Compare two state dicts bitwise, including buffers and settings."""
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_same_state(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            assert_same_state(a, b, f"{path}.{i}")
    elif backend.is_array(expected):
        np.testing.assert_array_equal(backend.to_device(actual, "cpu"), backend.to_device(expected, "cpu"), err_msg=path)
    else:
        assert actual == expected, path


def check_training(build, shape, classes):
    """Require raw logits, a nonzero gradient of every parameter and a step that changes them all.

    `classes` is the number of classes, or the output shape without the batch axis.
    """
    model, x = build(), _sample(shape)
    y = backward(model, x)
    assert y.shape == (x.shape[0], *(classes if isinstance(classes, tuple) else (classes,)))
    assert y.data.dtype == backend.DTYPE
    # Softmax or sigmoid outputs are never negative.
    assert (y.data < 0).any() and (y.data > 0).any()

    # Parameters of modules excluded from training would be missing below.
    params = model.named_parameters()
    assert sum(p.data.size for _, p in params) == model.count_parameters() > 0
    before = {}
    for name, p in params:
        assert p.grad is not None, f"{name} has no gradient"
        assert backend.xp.isfinite(p.grad).all(), f"{name} has a gradient with NaN or inf"
        assert (p.grad != 0).any(), f"{name} has a zero gradient"
        before[name] = p.data.copy()
    SGD(learning_rate=0.1).step(model.parameters(with_layer=True))
    for name, p in params:
        assert (p.data != before[name]).any(), f"{name} did not change"
    return model


def check_restore(build, shape):
    """Load a snapshot taken after two steps into a new model before its first forward."""
    model, x = build(), _sample(shape)
    optimizer = SGD(learning_rate=0.01)
    for _ in range(2):
        backward(model, x)
        optimizer.step(model.parameters(with_layer=True))
    expected = predict(model, x)
    state = pickle.loads(pickle.dumps(model.state_dict()))

    clone = build()
    # A new model must differ, or the comparison below would not check anything.
    assert not np.array_equal(backend.to_device(predict(build(), x).data, "cpu"), backend.to_device(expected.data, "cpu"))
    assert clone.load_state_dict(state) == ([], [])
    np.testing.assert_array_equal(
        backend.to_device(predict(clone, x).data, "cpu"), backend.to_device(expected.data, "cpu")
    )
    assert_same_state(clone.state_dict(), model.state_dict())


def check_devices(build, shape, *, rtol=1e-4, atol=1e-5):
    """Compare CPU float64 with GPU float32 for the same weights. Leaves the GPU active."""
    model, x = build(), _sample(shape)
    backward(model, x)
    expected = predict(model, x)
    state = model.state_dict()

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    clone = build()
    clone.load_state_dict(state)
    dtype = np.float32 if x.data.dtype.kind == "f" else x.data.dtype
    y = predict(clone, Tensor(x.data.astype(dtype), dtype=dtype).to("gpu"))
    assert y.device == "gpu" and y.data.dtype == np.float32
    for name, p in clone.named_parameters():
        assert backend.device_of(p.data) == "gpu" and p.data.dtype == np.float32, name
    assert_close_torch(y, expected, rtol=rtol, atol=atol)


# ------------------------------------------------------------------
# The same model in torch
# ------------------------------------------------------------------

def layers_of(model):
    """List convolutions, batch normalizations and dense layers in declaration order."""
    return [m for m in model.modules() if isinstance(m, (ConvND, BatchNorm, Dense))]


def _weight_pairs(layer, ref):
    """Yield (parameter, torch parameter, function mapping torch values to our layout)."""
    if isinstance(layer, ConvND):
        assert isinstance(ref, nn.Conv2d), (layer, ref)
        assert layer.groups == ref.groups and layer.strides == ref.stride, (layer, ref)
    elif isinstance(layer, BatchNorm):
        assert isinstance(ref, nn.BatchNorm2d), (layer, ref)
    else:
        # A dense gate equals a 1x1 convolution of a 1x1 map.
        assert isinstance(ref, nn.Linear) or ref.kernel_size == (1, 1), (layer, ref)
    assert layer.W.data.size == ref.weight.numel(), (layer, ref)
    yield layer.W, ref.weight, lambda v: v.reshape(layer.W.shape)
    assert (layer.b is None) == (ref.bias is None), (layer, ref)
    if ref.bias is not None:
        yield layer.b, ref.bias, lambda v: v.reshape(layer.b.shape)


class TorchTwin:
    """Train a model next to a torch reference with the same initial weights.

    Args:
        model (Module): Initialized model.
        ref (nn.Module): Reference in float64.
        pairs (list[tuple]): Matching (layer, torch layer) pairs of all layers.
    """

    def __init__(self, model, ref, pairs):
        self.model, self.ref, self.pairs = model, ref.double(), pairs
        ours, theirs = zip(*pairs, strict=True)
        assert {id(m) for m in ours} == {id(m) for m in layers_of(model)}
        leaves = [m for m in ref.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
        assert {id(m) for m in theirs} == {id(m) for m in leaves}
        assert len(ours) == len(leaves)
        assert model.count_parameters() == sum(p.numel() for p in ref.parameters())
        with torch.no_grad():
            for layer, other in pairs:
                for p, q, _ in _weight_pairs(layer, other):
                    q.copy_(to_torch(p).reshape(q.shape))

    def check_steps(self, x, steps=3, lr=0.05):
        """Compare outputs, gradients, weights and running statistics over SGD steps."""
        optimizer = SGD(learning_rate=lr)
        for step in range(steps):
            y = backward(self.model, x, seed=step)
            self.ref.zero_grad()
            self.ref.train()
            z = self.ref(to_torch(x))
            z.backward(torch.from_numpy(np.random.default_rng(step).standard_normal(tuple(z.shape))))
            assert_close_torch(y, z)
            for layer, ref in self.pairs:
                for p, q, convert in _weight_pairs(layer, ref):
                    assert_close_torch(p.grad, convert(q.grad))
            optimizer.step(self.model.parameters(with_layer=True))
            # Plain SGD by hand: importing torch.optim alone takes over 3 s.
            with torch.no_grad():
                for q in self.ref.parameters():
                    q -= lr * q.grad
        for layer, ref in self.pairs:
            for p, q, convert in _weight_pairs(layer, ref):
                assert_close_torch(p, convert(q.detach()))
            if isinstance(layer, BatchNorm):
                assert_close_torch(layer.running_mean.reshape(-1), ref.running_mean)
                assert_close_torch(layer.running_var.reshape(-1), ref.running_var)
        self.ref.eval()
        assert_close_torch(predict(self.model, x), self.ref(to_torch(x)))
