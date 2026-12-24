"""Mixed precision training of small M1-M3 models against PyTorch autocast and GradScaler."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module, Sequential
from lunarlearn.nn.activations import gelu
from lunarlearn.nn.layers import (
    BatchNorm2D,
    Conv2D,
    Dense,
    Embedding,
    Flatten,
    GlobalAveragePool2D,
    LayerNorm,
    MaxPool2D,
    ReLU,
)
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.transformer import Transformer
from lunarlearn.train import Trainer
from tests.helpers import assert_close_torch, to_torch

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("gpu_amp")]

_LR = 0.1
_STEPS = 5
# float16 has a unit roundoff of 2**-11 = 4.9e-4, and a step chains many half operations.
_TOLERANCE = {"rtol": 2e-3, "atol": 2e-3}


@pytest.fixture
def gpu_amp(lunar, gpu, monkeypatch):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(256)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    amp.STATE.scaler.step = 2


# =====================================================================
# Torch references with the weights of the LunarLearn models
# =====================================================================
# CUDA autocast normalizes in float32. CPU autocast has another policy, so it is switched off here.
def _batch_norm(layer, x, ref):
    with torch.autocast("cpu", enabled=False):
        x = F.batch_norm(x.float(), None, None, training=True, eps=layer.epsilon)
        return x * ref(layer.W) + ref(layer.b)


def _layer_norm(layer, x, ref):
    with torch.autocast("cpu", enabled=False):
        return F.layer_norm(x.float(), x.shape[-1:], ref(layer.W).flatten(), ref(layer.b).flatten(), layer.epsilon)


def _dense(layer, x, ref):
    return F.linear(x, ref(layer.W), ref(layer.b).flatten())


def _mlp_reference(model, x, ref):
    _, hidden, out = model._layers
    return _dense(out, F.relu(_dense(hidden, x.flatten(1), ref)), ref)


def _cnn_reference(model, x, ref):
    for layer in model._layers:
        if isinstance(layer, Conv2D):
            x = F.conv2d(x, ref(layer.W)[0], padding=1)
        elif isinstance(layer, BatchNorm2D):
            x = _batch_norm(layer, x, ref)
        elif isinstance(layer, ReLU):
            x = F.relu(x)
        elif isinstance(layer, MaxPool2D):
            x = F.max_pool2d(x, 2, 2)
        elif isinstance(layer, GlobalAveragePool2D):
            x = x.float().mean((2, 3))
        else:
            x = _dense(layer, x, ref)
    return x


def _rotate(x):
    length, dim = x.shape[-2:]
    angles = torch.outer(torch.arange(length), 10000.0 ** (-torch.arange(0, dim, 2) / dim))
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)


def _gpt_reference(model, ids, ref):
    gpt = model.gpt
    embedding = ref(gpt.enc_embedding.W)
    x = F.embedding(ids, embedding)
    batch, length, width = x.shape
    for block in gpt.decoderblock:
        attention = block.self_attn

        def heads(weight, x=x, count=attention.num_heads):
            return (x @ ref(weight)).reshape(batch, length, count, -1).transpose(1, 2)

        q, k, v = _rotate(heads(attention.Wq)), _rotate(heads(attention.Wk)), heads(attention.Wv)
        scores = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
        blocked = torch.ones(length, length, dtype=torch.bool).triu(1)
        weights = scores.float().masked_fill(blocked, -torch.inf).softmax(-1)
        mixed = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = _layer_norm(block.norm1, x + mixed @ ref(attention.Wo), ref)
        hidden = F.gelu(_dense(block.feedforward.dense1, x, ref), approximate="tanh")
        x = _layer_norm(block.norm3, x + _dense(block.feedforward.dense2, hidden, ref), ref)
    # The projection shares the embedding table, so its gradient has two contributions.
    logits = F.linear(x, embedding, ref(gpt.linear.b).flatten())
    return logits.reshape(-1, logits.shape[-1])


class _CharGPT(Module):
    def __init__(self):
        super().__init__()
        # GELU, because rounding can move a ReLU input near zero to the other side of the kink.
        # One such unit changes the gradients of this small model by up to 20%.
        self.gpt = Transformer(decoder_only=True, vocab_size=11, max_len=6, pos_mode="rotary",
                               d_model=8, n_heads=2, n_dec_layers=2, ff_dim=16, ff_activation="gelu")

    def forward(self, tokens):
        logits, _, _ = self.gpt(tokens)
        return logits.reshape(-1, logits.shape[-1])


def _images(rng, *shape):
    return rng.normal(size=(8, *shape)).astype("float32"), rng.integers(3, size=8)


def _tokens(rng):
    windows = rng.integers(11, size=(4, 7))
    return windows[:, :-1], windows[:, 1:].reshape(-1)


_MODELS = {
    "m1": (lambda: Sequential(Flatten(), Dense(16, activation="relu"), Dense(3)),
           lambda rng: _images(rng, 1, 4, 4), _mlp_reference),
    "m2": (lambda: Sequential(Conv2D(4, 3, padding=1, bias=False), BatchNorm2D(), ReLU(), MaxPool2D(2, 2),
                              Conv2D(6, 3, padding=1, bias=False), BatchNorm2D(), ReLU(),
                              GlobalAveragePool2D(), Dense(3)),
           lambda rng: _images(rng, 3, 8, 8), _cnn_reference),
    "m3": (_CharGPT, _tokens, _gpt_reference),
}


@pytest.mark.parametrize("name", _MODELS)
def test_training_matches_torch_autocast_and_grad_scaler(name):
    build, make_batch, reference = _MODELS[name]
    rng = np.random.default_rng(42)
    batches = [make_batch(rng) for _ in range(_STEPS)]
    # Rounding can move a ReLU or max pooling input across its kink, which changes a gradient by
    # up to 1e-2 in torch as well. These weights stay clear of the kinks: rounding alone uses
    # less than a third of the tolerance.
    backend.set_seed(4)
    model = build()
    with backend.no_grad():
        model(_tensor(batches[0][0]))  # create the lazy weights
    params = list({id(p): p for p in model.parameters()}.values())

    # --- LunarLearn through Trainer ---
    trainer = Trainer(model, SGD(learning_rate=_LR), CrossEntropy())
    step, weights, gradients, losses, scales = trainer.optimizer.step, [], [], [], []

    def record_step(described):
        weights.append([to_torch(p.data) for p in params])
        gradients.append([p.grad.copy() for p in params])
        step(described)

    trainer.optimizer.step = record_step
    trainer.register_hook("on_batch_end", lambda trainer, loss, **logs: losses.append(loss))
    trainer.register_hook("on_batch_end", lambda trainer, **logs: scales.append(amp.STATE.scaler.scale))
    trainer.train([(_tensor(x), _tensor(y)) for x, y in batches])
    weights.append([to_torch(p.data) for p in params])
    assert len(gradients) == _STEPS

    # --- Reference ---
    # Every step starts from the weights that LunarLearn had, so rounding differences of
    # one step do not grow over the next ones and the tolerance describes a single step.
    copies = {id(p): w.clone().requires_grad_() for p, w in zip(params, weights[0], strict=True)}
    optimizer = torch.optim.SGD(copies.values(), lr=_LR)
    scaler = torch.amp.GradScaler("cpu", init_scale=256, growth_interval=2)
    for i, (x, y) in enumerate(batches):
        with torch.no_grad():
            for copy, weight in zip(copies.values(), weights[i], strict=True):
                copy.copy_(weight)
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            logits = reference(model, torch.from_numpy(x), lambda p: copies[id(p)])
        assert logits.dtype == torch.float16
        loss = F.cross_entropy(logits.float(), torch.from_numpy(y))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for grad, copy in zip(gradients[i], copies.values(), strict=True):
            assert grad.dtype == np.float32
            assert_close_torch(grad, copy.grad, **_TOLERANCE)
        scaler.step(optimizer)
        scaler.update()
        assert losses[i] == pytest.approx(loss.item(), rel=2e-3)
        assert scales[i] == scaler.get_scale()
        for weight, copy in zip(weights[i + 1], copies.values(), strict=True):
            assert_close_torch(weight, copy, rtol=0, atol=_LR * 4e-3)
    assert scales[-1] == 1024


def _tensor(array):
    return Tensor(backend.xp.asarray(array), dtype=array.dtype)


# =====================================================================
# Output and gradient dtypes of the operations used by M1-M3
# =====================================================================
# Half precision for matrix products, elementwise arithmetic and layout changes. Full precision for
# reductions, normalization and functions whose results leave the float16 range (the policy in amp.py).
_OPS = {
    "matmul": ("float16", lambda x: ops.matmul(x, x.T), lambda x: x @ x.T),
    "add": ("float16", lambda x: x + 0.5, lambda x: x + 0.5),
    "subtract": ("float16", lambda x: 0.5 - x, lambda x: 0.5 - x),
    "multiply": ("float16", lambda x: x * x, lambda x: x * x),
    "relu": ("float16", ops.relu, F.relu),
    "tanh": ("float16", ops.tanh, torch.tanh),
    "where": ("float16", lambda x: ops.where(x > 0, x, 0.0), lambda x: torch.where(x > 0, x, 0.0)),
    "reshape": ("float16", lambda x: x.reshape(6, 2), lambda x: x.reshape(6, 2)),
    "transpose": ("float16", lambda x: ops.transpose(x, (1, 0)), lambda x: x.T),
    "slice": ("float16", lambda x: x[1:, ::2], lambda x: x[1:, ::2]),
    "pad": ("float16", lambda x: ops.pad(x, ((1, 1), (0, 2))), lambda x: F.pad(x, (0, 2, 1, 1))),
    "stack": ("float16", lambda x: ops.stack([x, x], axis=0), lambda x: torch.stack([x, x])),
    "gelu": ("float16", gelu, lambda x: F.gelu(x, approximate="tanh")),
    "divide": ("float32", lambda x: 1.0 / (x + 4.0), lambda x: 1.0 / (x + 4.0)),
    "sqrt": ("float32", lambda x: ops.sqrt(x + 4.0), lambda x: torch.sqrt(x + 4.0)),
    "power": ("float32", lambda x: x ** 2, lambda x: x ** 2),
    "mean": ("float32", lambda x: ops.mean(x, axis=0), lambda x: x.mean(0)),
    "var": ("float32", lambda x: ops.var(x, axis=0), lambda x: x.var(0, unbiased=False)),
    "max": ("float32", lambda x: ops.max(x, axis=1), lambda x: x.amax(1)),
    "softmax": ("float32", lambda x: ops.softmax(x, axis=-1), lambda x: x.softmax(-1)),
    "cross_entropy": ("float32", lambda x: ops.cross_entropy(x, Tensor([0, 2, 1], dtype=np.int64)),
                      lambda x: F.cross_entropy(x, torch.tensor([0, 2, 1]))),
    "LayerNorm": ("float32", lambda x: LayerNorm()(x), lambda x: F.layer_norm(x, (4,))),
}


@pytest.mark.parametrize("source", ["float32", "float16"])
@pytest.mark.parametrize("name", _OPS)
def test_operation_output_and_gradient_types(name, source):
    dtype, run, reference = _OPS[name]
    values = np.random.default_rng(42).normal(size=(3, 4)).astype(source)
    x = Tensor(values, dtype=source, requires_grad=True)
    ref = to_torch(values.astype("float32"), requires_grad=True)
    with amp.autocast():
        out = run(x)
    expected = reference(ref)
    assert out.dtype == np.dtype(dtype)
    assert_close_torch(out, expected, **_TOLERANCE)

    seed = np.random.default_rng(7).normal(size=out.shape).astype(dtype)
    out.backward(backend.xp.asarray(seed))
    expected.backward(torch.from_numpy(np.array(seed, dtype="float32")))
    # A gradient always has the dtype of its tensor, whatever dtype the operation used.
    assert x.grad.dtype == np.dtype(source)
    assert_close_torch(x.grad, ref.grad, **_TOLERANCE)


@pytest.mark.parametrize("make,shape,dtype", [
    (lambda: Dense(2), (3, 4), "float16"),
    (lambda: Conv2D(2, 3, padding=1), (2, 3, 4, 4), "float16"),
    (lambda: Embedding(5, 4), (2, 3), "float16"),
    (lambda: LayerNorm(), (3, 4), "float32"),
    (lambda: BatchNorm2D(), (2, 3, 4, 4), "float32"),
], ids=["dense", "conv2d", "embedding", "layernorm", "batchnorm2d"])
def test_layer_output_and_weight_gradient_types(make, shape, dtype):
    layer = make()
    if isinstance(layer, Embedding):
        x = _tensor(np.arange(6).reshape(shape) % 5)
    else:
        x = _tensor(np.random.default_rng(42).normal(size=shape).astype("float32"))
    with amp.autocast():
        out = layer(x)
    assert out.dtype == np.dtype(dtype)
    out.backward(backend.xp.ones(out.shape, dtype=dtype))
    for p in layer.parameters():
        assert p.data.dtype == p.grad.dtype == np.float32


# =====================================================================
# One tensor or weight used by several operations
# =====================================================================
@pytest.mark.parametrize("leaf", [True, False], ids=["leaf", "intermediate"])
def test_gradients_of_several_uses_add_up_in_float32(leaf):
    # Each half operation returns 30000, and the sum 90000 exceeds the float16 maximum 65504.
    x = Tensor(np.ones((2, 2), dtype="float32"), requires_grad=True)
    source = x if leaf else ops.sqrt(x)  # sqrt computes in float32 and dx = 1/2 at x = 1
    with amp.autocast():
        outs = [ops.matmul(source, Tensor(np.eye(2), dtype="float32")), source + 1.0, source * 1.0]
    loss = sum(ops.sum(out.astype("float32")) for out in outs)
    (loss * 30000.0).backward()
    np.testing.assert_array_equal(x.grad.get(), np.full((2, 2), 90000.0 if leaf else 45000.0))


def test_each_use_sees_the_current_values():
    # A weight update between two forwards of one autocast region must reach the second forward.
    p = Dense(1, bias=False)
    x = _tensor(np.ones((1, 2), dtype="float32"))
    with amp.autocast():
        p(x)
        p.W.data[...] = 2.0
        assert p(x).data.item() == 4.0
        hidden = ops.sqrt(_tensor(np.full((1, 2), 4.0, dtype="float32")))
        assert p(hidden).data.item() == 8.0
        hidden.data = hidden.data * 3
        assert p(hidden).data.item() == 24.0
