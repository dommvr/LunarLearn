"""Activity regularizers (D-127) against PyTorch loops that add the same penalty to the loss.

The oracle trains the same weights with torch.optim.SGD. Each batch loss is the
main loss plus the penalty computed from the output of the regularized layer.
Gradient accumulation divides each microbatch loss, penalty included, by the
group size, as Trainer averages gradients over the batches of a group.

The pending-penalty list has no public name in D-127. Tests observe it through
behavior instead: weights after each step, and weak references to penalties and
layer outputs with the garbage collector disabled (D-091). A forward pass in
training mode without backward leaves its penalty pending, and Trainer discards
it before the next batch (decision F4.9, D-127).
"""

import gc
import weakref

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn import regularizers as reg
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import Conv2D, Dense, Flatten
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch

_LR = 0.125
_BATCH = 3
_STEPS = 3
_NOISE_SEED = 1234
_EXACT = dict(rtol=1e-10, atol=1e-12)
# Float16 compute on the GPU against a float64 loop, as in test_regularizers.
_AMP = dict(rtol=1e-3, atol=2e-4)
# Nonuniform weights for the probability loss make every class matter.
_CLASS_WEIGHTS = np.array([0.75, -0.5, 1.25])


@pytest.fixture(autouse=True)
def _fresh_amp(lunar, monkeypatch):
    # A rejected step must not leak scaler state into another test.
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.set_scaling_factor(16)


@pytest.fixture
def gpu_amp(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    return gpu


@pytest.fixture
def without_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


# =====================================================================
# Model and PyTorch reference
# =====================================================================

class _Net:
    """A regularized tanh layer followed by a Dense head, with a PyTorch twin.

    kind "dense": Dense(4, tanh) on inputs (N, 2).
    kind "conv": Conv2D(2 filters, 2x2, tanh) on inputs (N, 1, 3, 3), then Flatten.
    The head is Dense(out_nodes) with the given activation.
    """

    def __init__(self, kind="dense", *, out="linear", out_nodes=3, hidden_bias=True):
        self.kind, self.out_activation = kind, out
        if kind == "dense":
            self.hidden = Dense(4, activation="tanh", bias=hidden_bias)
            self.features, width = (2,), 4
            layers = [self.hidden]
        else:
            self.hidden = Conv2D(2, 2, activation="tanh", bias=hidden_bias)
            self.features, width = (1, 3, 3), 8
            layers = [self.hidden, Flatten()]
        self.hidden.initialize(self.features)
        self.out = Dense(out_nodes, activation=out)
        self.out.initialize((width,))
        self.model = Sequential(*layers, self.out)
        self.params = [p for p in (self.hidden.W, self.hidden.b, self.out.W, self.out.b) if p is not None]
        rng = np.random.default_rng(42)
        self.initial = [rng.normal(scale=0.5, size=p.shape) for p in self.params]
        for p, value in zip(self.params, self.initial, strict=True):
            p.data[...] = backend.xp.asarray(value)

    def torch_params(self):
        return [to_torch(value, requires_grad=True) for value in self.initial]

    def layer(self, params, x):
        """Output of the regularized layer, after its activation."""
        w = params[0]
        b = params[1].flatten() if self.hidden.b is not None else None
        if self.kind == "dense":
            return torch.tanh(F.linear(x, w, b))
        # LunarLearn stores Conv2D kernels as (groups, out/groups, in/groups, kh, kw).
        return torch.tanh(F.conv2d(x, w.flatten(0, 1), b))

    def head(self, params, h):
        w, b = params[-2:]
        z = F.linear(h.flatten(1), w, b.flatten())
        return {"linear": z, "softmax": z.softmax(-1), "sigmoid": z.sigmoid()}[self.out_activation]

    def data(self, batches, seed=7):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(batches * _BATCH, *self.features))
        classes = max(self.out.nodes, 2)
        return x, rng.integers(classes, size=len(x), dtype=np.int64)


def _loader(x, y):
    return DataLoader(ArrayDataset(x, y), batch_size=_BATCH, shuffle=False)


def _probability_loss(p, y):
    # A smooth loss of probabilities. Accuracy in Trainer still reads y.
    return ops.mean(p * Tensor(_CLASS_WEIGHTS[:p.shape[-1]]))


def _torch_probability_loss(p, y):
    return (p * torch.tensor(_CLASS_WEIGHTS[:p.shape[-1]])).mean()


def _zero_loss(pred, y):
    # Leaves only the activity penalty in the gradient.
    return ops.sum(pred) * 0.0


_TORCH_LOSSES = {
    "ce": lambda out, y: F.cross_entropy(out, y),
    "probability": _torch_probability_loss,
    "zero": lambda out, y: out.sum() * 0.0,
}
_LOSSES = {
    "ce": lambda: CrossEntropy(eps=0),
    "probability": lambda: _probability_loss,
    "zero": lambda: _zero_loss,
}


def _reference(net, x, y, penalty, *, accumulation=1, loss="ce", weight_penalty=None):
    """SGD on the main loss plus penalty(params, inputs, layer_output, head_output)."""
    params = net.torch_params()
    optimizer = torch.optim.SGD(params, lr=_LR)
    batches = list(zip(to_torch(x).split(_BATCH), to_torch(y).split(_BATCH), strict=True))
    gradients = []
    for start in range(0, len(batches), accumulation):
        group = batches[start:start + accumulation]
        optimizer.zero_grad()
        for inputs, labels in group:
            h = net.layer(params, inputs)
            out = net.head(params, h)
            total = _TORCH_LOSSES[loss](out, labels) + penalty(params, inputs, h, out)
            if weight_penalty is not None:
                total = total + weight_penalty(params)
            (total / len(group)).backward()
        gradients.append([p.grad.clone() for p in params])
        optimizer.step()
    return params, gradients


def _trainer(net, *, loss="ce", accumulation=1):
    trainer = Trainer(net.model, SGD(learning_rate=_LR), _LOSSES[loss]())
    trainer.gradient_options["accumulation_steps"] = accumulation
    observed = []
    step = trainer.optimizer.step

    def record(params):
        observed.append([p.grad.copy() for p in net.params])
        step(params)

    trainer.optimizer.step = record
    return trainer, observed


def _check(net, trainer, observed, reference, tol=_EXACT, *, gradients=True):
    params, expected = reference
    assert trainer.trained_steps == len(expected) == _STEPS
    if gradients:
        assert len(observed) == len(expected)
        for actual, ref in zip(observed, expected, strict=True):
            for grad, ref_grad in zip(actual, ref, strict=True):
                assert_close_torch(grad, ref_grad, **tol)
    for p, ref in zip(net.params, params, strict=True):
        assert_close_torch(p.data, ref, **tol)


# =====================================================================
# Penalties: LunarLearn regularizer and PyTorch formula
# =====================================================================

def _activity_penalty(lam, mode):
    if mode == "l1":
        return lambda params, x, h, out: lam * h.abs().mean()
    return lambda params, x, h, out: lam * h.square().mean()


def _hook_func(A):
    return ops.sum(ops.abs(A - 0.25)) * 0.05


def _torch_hook_func(h):
    return (h - 0.25).abs().sum() * 0.05


# =====================================================================
# 1. Activity on Dense and Conv2D in Trainer (K-398)
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("mode", ["l1", "l2"])
@pytest.mark.parametrize("kind", ["dense", "conv"])
def test_activity_matches_torch(kind, mode, accumulation):
    net = _Net(kind)
    net.hidden.activity_regularizer = reg.Activity(0.5, mode=mode)
    x, y = net.data(_STEPS * accumulation)
    trainer, observed = _trainer(net, accumulation=accumulation)
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, _activity_penalty(0.5, mode), accumulation=accumulation)
    _check(net, trainer, observed, reference)


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("mode", ["l1", "l2"])
@pytest.mark.parametrize("kind", ["dense", "conv"])
def test_activity_matches_torch_amp(gpu_amp, kind, mode, accumulation):
    # A penalty added after loss scaling would be divided by S = 16 on unscale.
    net = _Net(kind)
    net.hidden.activity_regularizer = reg.Activity(0.5, mode=mode)
    x, y = net.data(_STEPS * accumulation)
    trainer, observed = _trainer(net, accumulation=accumulation)
    trainer.train(_loader(x, y), train_amp=True)
    reference = _reference(net, x, y, _activity_penalty(0.5, mode), accumulation=accumulation)
    _check(net, trainer, observed, reference, _AMP, gradients=False)
    assert all(isinstance(p.data, gpu_amp.ndarray) for p in net.params)
    assert net.hidden.W.compute.dtype == np.float16


# =====================================================================
# 2. No penalty without gradients, in evaluation or after its backward
# =====================================================================

class _Recorder:
    """ActivationHook function that records calls and weak references only."""

    def __init__(self, func=None):
        self.func = func or (lambda A: ops.mean(ops.abs(A)) * 0.5)
        self.outputs, self.penalties = [], []

    def __call__(self, A):
        penalty = self.func(A)
        self.outputs.append(weakref.ref(A))
        self.penalties.append(weakref.ref(penalty))
        return penalty


def _alive(refs):
    return [i for i, ref in enumerate(refs) if ref() is not None]


@pytest.mark.parametrize("context", ["eval", "no_grad"])
def test_no_penalty_without_training_gradient(without_gc, context):
    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    x = Tensor(net.data(1)[0])
    if context == "eval":
        net.model.eval()
        output = net.hidden(x)
    else:
        with backend.no_grad():
            output = net.hidden(x)
    released = weakref.ref(output)
    del output
    assert recorder.outputs == []
    # No pending penalty may keep the layer output or its graph alive.
    assert released() is None


@pytest.mark.xfail(strict=True, reason="K-398")
def test_validation_and_evaluate_exclude_penalty():
    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    x, y = net.data(_STEPS)
    trainer, _ = _trainer(net)
    trainer.train(_loader(x, y), val_loader=_loader(x, y))
    # Only the three training batches compute a penalty.
    assert len(recorder.outputs) == _STEPS
    params, _ = _reference(net, x, y, _activity_penalty(0.5, "l1"))
    with torch.no_grad():
        expected = F.cross_entropy(net.head(params, net.layer(params, to_torch(x))), to_torch(y)).item()
    assert trainer.history.records[0]["val_loss"] == pytest.approx(expected, rel=1e-10)
    loss, _ = trainer.evaluate(_loader(x, y))
    assert loss == pytest.approx(expected, rel=1e-10)
    assert len(recorder.outputs) == _STEPS
    assert net.model.training


@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("accumulation", [1, 2])
def test_penalties_released_after_each_backward(without_gc, accumulation):
    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    x, y = net.data(_STEPS * accumulation)
    trainer, observed = _trainer(net, accumulation=accumulation)
    leftovers = []

    def check(trainer, batch, **logs):
        # This batch's layer output is gone after backward. Penalties of earlier
        # batches are not pending, so they cannot be added again.
        assert len(recorder.outputs) == batch + 1
        leftovers.append((_alive(recorder.outputs), _alive(recorder.penalties[:batch])))

    trainer.register_hook("on_batch_end", check)
    trainer.train(_loader(x, y))
    assert leftovers == [([], [])] * (_STEPS * accumulation)
    assert _alive(recorder.outputs) == _alive(recorder.penalties) == []
    _check(net, trainer, observed, _reference(net, x, y, _activity_penalty(0.5, "l1"), accumulation=accumulation))


@pytest.mark.xfail(strict=True, reason="K-398")
def test_training_forward_without_backward_is_discarded(without_gc):
    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    x, y = net.data(_STEPS)
    # A training-mode forward outside Trainer, for example an explicit initialization.
    net.model(Tensor(net.data(1, seed=3)[0]))
    assert len(recorder.outputs) == 1
    trainer, observed = _trainer(net)
    stale = []
    trainer.register_hook("on_batch_end", lambda trainer, batch, **logs: stale.append(
        (_alive(recorder.outputs[:1]), _alive(recorder.penalties[:1]))))
    trainer.train(_loader(x, y))
    assert stale == [([], [])] * _STEPS
    assert len(recorder.outputs) == 1 + _STEPS
    _check(net, trainer, observed, _reference(net, x, y, _activity_penalty(0.5, "l1")))


# =====================================================================
# 3. ActivationHook
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("kind", ["dense", "conv"])
def test_activation_hook_matches_torch(kind):
    net = _Net(kind)
    seen = []

    def func(A):
        seen.append(np.array(A.data, copy=True))
        return _hook_func(A)

    net.hidden.activity_regularizer = reg.ActivationHook(func)
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, lambda params, inputs, h, out: _torch_hook_func(h))
    _check(net, trainer, observed, reference)
    # func receives the output of this layer, computed with the weights of each step.
    params = net.torch_params()
    optimizer = torch.optim.SGD(params, lr=_LR)
    assert len(seen) == _STEPS
    for A, inputs, labels in zip(seen, to_torch(x).split(_BATCH), to_torch(y).split(_BATCH), strict=True):
        h = net.layer(params, inputs)
        assert_close_torch(A, h, **_EXACT)
        optimizer.zero_grad()
        (F.cross_entropy(net.head(params, h), labels) + _torch_hook_func(h)).backward()
        optimizer.step()


# =====================================================================
# 4. Noise
# =====================================================================

def _noise_penalty(net, lam, sigma, mode):
    """Draw the same noise as Noise: xp.random.normal(0, sigma, size) after a fixed seed."""
    rng = np.random.RandomState(_NOISE_SEED)

    def additive(params, x, h, out):
        # Docstring: lam * mean(|A + noise|), noise shaped like the layer output A.
        return lam * (h + torch.from_numpy(rng.normal(0.0, sigma, size=tuple(h.shape)))).abs().mean()

    def consistency(params, x, h, out):
        # lam * mean((f(x + sigma * eps) - f(x))^2) with a second forward of the layer.
        noisy = x + torch.from_numpy(rng.normal(0.0, sigma, size=tuple(x.shape)))
        return lam * (net.layer(params, noisy) - h).square().mean()

    return additive if mode == "additive" else consistency


@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("loss", ["ce", "zero"])
@pytest.mark.parametrize("mode", ["additive", "consistency"])
def test_noise_matches_torch(mode, loss):
    net = _Net()
    net.hidden.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode=mode)
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net, loss=loss)
    np.random.seed(_NOISE_SEED)
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, _noise_penalty(net, 0.5, 0.4, mode), loss=loss)
    _check(net, trainer, observed, reference)
    if loss == "zero":
        # The penalty alone moves the weights of the regularized layer.
        assert all(np.abs(grads[0]).max() > 1e-3 for grads in observed)


# =====================================================================
# 5. FisherLogit on a layer that outputs probabilities
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-398")
@pytest.mark.parametrize("reduce", ["mean", "sum"])
@pytest.mark.parametrize("out,nodes", [("softmax", 3), ("sigmoid", 1)])
def test_fisher_logit_matches_torch(out, nodes, reduce):
    net = _Net(out=out, out_nodes=nodes)
    net.out.activity_regularizer = reg.FisherLogit(lam=0.5, reduce=reduce)
    x, y = net.data(_STEPS)

    def fisher(params, inputs, h, p):
        # Trace of the Fisher information w.r.t. the logits: sum_k p_k (1 - p_k) per sample.
        per_sample = (p * (1 - p)).sum(-1)
        return 0.5 * (per_sample.mean() if reduce == "mean" else per_sample.sum())

    trainer, observed = _trainer(net, loss="probability")
    trainer.train(_loader(x, y))
    _check(net, trainer, observed, _reference(net, x, y, fisher, loss="probability"))


# =====================================================================
# 6. Contractive needs second-order derivatives (D-008)
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-398")
def test_contractive_raises_in_training():
    net = _Net()
    net.hidden.activity_regularizer = reg.Contractive(0.1)
    x, y = net.data(1)
    trainer, _ = _trainer(net)
    with pytest.raises(NotImplementedError, match=r"(?i)second[- ]order"):
        trainer.train(_loader(x, y))
    # Evaluation computes no penalty, so it still works.
    trainer.evaluate(_loader(x, y))


# =====================================================================
# 7. Weight penalty of the same layer
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-398")
def test_weight_and_activity_penalties_add():
    net = _Net(hidden_bias=False)
    net.hidden.regularizer = reg.L2(0.07)
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)
    # Layer weight penalties apply through the global regularizer (zero here).
    trainer.regularization(reg.L2(0.0))
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, _activity_penalty(0.5, "l2"),
                           weight_penalty=lambda params: 0.5 * 0.07 * params[0].square().sum())
    _check(net, trainer, observed, reference)
