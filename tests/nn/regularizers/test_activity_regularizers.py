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
from lunarlearn.nn.layers import BaseLayer, Conv2D, Dense, Flatten
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from tests.core.ops_checks import ops_backend as ops_backend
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


# =====================================================================
# 8. Composition and the lifetime of pending penalties (D-127, D-135)
# =====================================================================

def test_shared_block_collects_each_call_once():
    from lunarlearn.nn.container import SharedBlock

    layer = Dense(2, activation="tanh", bias=False)
    layer.initialize((2,))
    layer.W.data[...] = [[0.5, -0.25], [0.125, 0.75]]
    layer.activity_regularizer = reg.ActivationHook(_hook_func)
    model = Sequential(Sequential(layer), SharedBlock(layer))
    x = np.array([[1., -2.], [0.5, 1.]])
    w = to_torch(layer.W.data, requires_grad=True)
    first = torch.tanh(F.linear(to_torch(x), w))
    second = torch.tanh(F.linear(first, w))
    expected = [_torch_hook_func(first), _torch_hook_func(second)]

    model(Tensor(x))
    penalties = model.pop_activity_penalties()
    assert model.pop_activity_penalties() == []
    for penalty, ref in zip(penalties, expected, strict=True):
        assert_close_torch(penalty, ref, **_EXACT)
    (penalties[0] + penalties[1]).backward()
    sum(expected).backward()
    assert_close_torch(layer.W.grad, w.grad, **_EXACT)


def test_spectral_norm_child_penalty_uses_normalized_weight():
    from lunarlearn.nn.layers.spectralnorm import SpectralNorm

    layer = Dense(2, bias=False)
    layer.initialize((2,))
    layer.W.data[...] = np.diag([3., 1.])
    model = SpectralNorm(layer)
    model.u.data[...] = [[1.], [0.]]
    layer.activity_regularizer = reg.Activity(0.5, mode="l2")
    x = np.array([[2., -1.], [-1., 3.]])
    # Exact leading singular vectors e1 give sigma = w[0, 0], including its derivative.
    w = to_torch(layer.W.data, requires_grad=True)
    expected = 0.5 * F.linear(to_torch(x), w / w[0, 0]).square().mean()
    model(Tensor(x))
    penalty, = model.pop_activity_penalties()
    assert_close_torch(penalty, expected, **_EXACT)
    penalty.backward()
    expected.backward()
    assert_close_torch(layer.W.grad, w.grad, **_EXACT)


def test_checkpoint_output_and_head_penalties_in_trainer():
    from lunarlearn.nn.layers import CheckpointBlock

    net = _Net()
    # The checkpoint's own output is outside the recomputed segment (K-637).
    block = CheckpointBlock(net.hidden)
    block.activity_regularizer = reg.Activity(0.5, mode="l2")
    net.out.activity_regularizer = reg.ActivationHook(_hook_func)
    net.model = Sequential(block, net.out)
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, lambda params, inputs, h, out: 0.5 * h.square().mean() + _torch_hook_func(out))
    _check(net, trainer, observed, reference)
    assert net.model.pop_activity_penalties() == []


def test_pending_penalty_is_transient_during_state_save_and_evaluation():
    net = _Net()
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    x, y = net.data(1)
    before = net.hidden.state_dict()
    net.model(Tensor(x))
    saved = net.hidden.state_dict()
    assert saved.keys() == before.keys()
    assert saved["activity_regularizer"]["lam"] == 0.5
    trainer, _ = _trainer(net)
    loss, _ = trainer.evaluate(_loader(x, y))
    params = net.torch_params()
    h = net.layer(params, to_torch(x))
    expected = F.cross_entropy(net.head(params, h), to_torch(y))
    assert loss == pytest.approx(expected.item(), rel=1e-10)
    # Evaluation must neither consume a training penalty nor create a new one.
    penalty, = net.model.pop_activity_penalties()
    assert_close_torch(penalty, 0.5 * h.square().mean(), **_EXACT)


def test_aborted_batch_clears_earlier_layer_penalty(without_gc):
    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    net.out.activity_regularizer = reg.Contractive()
    trainer, _ = _trainer(net)
    with pytest.raises(NotImplementedError, match=r"(?i)second[- ]order"):
        trainer.train(_loader(*net.data(1)))
    assert len(recorder.penalties) == 1
    assert net.model.pop_activity_penalties() == []
    assert _alive(recorder.penalties) == []


@pytest.mark.parametrize("role", ["global", "weight", "activity"])
def test_activity_and_weight_penalties_reject_wrong_role(role):
    net = _Net()
    trainer, _ = _trainer(net)
    if role == "global":
        trainer.regularization(reg.Activity())
    elif role == "weight":
        net.hidden.regularizer = reg.Activity()
        trainer.regularization(reg.L2())
    else:
        net.hidden.activity_regularizer = reg.L2()
    with pytest.raises(TypeError, match="activity_regularizer|layer.regularizer"):
        trainer.train(_loader(*net.data(1)))


@pytest.mark.gpu
def test_activity_gpu_memory_plateaus(lunar, gpu, without_gc):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    net = _Net()
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    trainer = Trainer(net.model, SGD(learning_rate=_LR), CrossEntropy(eps=0))
    pool = gpu.get_default_memory_pool()
    used = []

    def measure(trainer, **logs):
        used.append(pool.used_bytes())

    trainer.register_hook("on_batch_end", measure)
    trainer.train(_loader(*net.data(20)), train_amp=False)
    assert trainer.trained_steps == len(used) == 20
    assert isinstance(net.hidden.W.data, gpu.ndarray)
    # Compare live allocations after warm-up, excluding cached free blocks (D-091).
    assert used[2:] == [used[2]] * 18


@pytest.mark.parametrize("mode", ["additive", "consistency"])
def test_noise_and_fisher_penalty_values_in_module_order(mode):
    # A constant offset would change the penalty without changing any SGD step.
    net = _Net(out="softmax")
    net.hidden.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode=mode)
    net.out.activity_regularizer = reg.FisherLogit(lam=0.25)
    x, _ = net.data(1)
    np.random.seed(_NOISE_SEED)
    net.model(Tensor(x))
    noise, fisher = net.model.pop_activity_penalties()

    params, inputs = net.torch_params(), to_torch(x)
    h = net.layer(params, inputs)
    p = net.head(params, h)
    expected_noise = _noise_penalty(net, 0.5, 0.4, mode)(params, inputs, h, p)
    assert_close_torch(noise, expected_noise, **_EXACT)
    assert_close_torch(fisher, 0.25 * (p * (1 - p)).sum(-1).mean(), **_EXACT)


# =====================================================================
# 9. Penalties inside a checkpointed segment (K-637, D-136 point 1)
# =====================================================================
# The public loss uses the scalar from forward. Only its derivative is
# recomputed during backward, including for stochastic penalties.

_INSIDE = {
    "l1": lambda: reg.Activity(0.5, mode="l1"),
    "l2": lambda: reg.Activity(0.5, mode="l2"),
    "additive": lambda: reg.Noise(lam=0.5, sigma=0.4, mode="additive"),
    "consistency": lambda: reg.Noise(lam=0.5, sigma=0.4, mode="consistency"),
    "hook": lambda: reg.ActivationHook(_hook_func),
}


def _block(net, structure):
    """CheckpointBlock around net.hidden, directly or in a nested Sequential."""
    from lunarlearn.nn.layers import CheckpointBlock

    if structure == "block":
        return CheckpointBlock(net.hidden)
    return CheckpointBlock([Sequential(net.hidden)])


def _segment(net, structure):
    """Return a callable that runs net.hidden inside a checkpointed segment, then the head."""
    from lunarlearn.core.tensor import checkpoint

    if structure == "function":
        return lambda x: net.out(checkpoint(net.hidden, x))
    return Sequential(_block(net, structure), net.out)


def _torch_output(net, x):
    params = net.torch_params()
    return net.head(params, net.layer(params, to_torch(x)))


def _penalized_step(run, net, *, use_amp=False):
    """Use one batch and return the unscaled loss and all gradients before unscaling."""
    x = Tensor(net.data(1)[0], requires_grad=True)
    backend.set_seed(_NOISE_SEED)
    with amp.autocast(enabled=use_amp):
        out = run(x)
        penalty, = net.model.pop_activity_penalties()
    loss = ops.mean(out ** 2) + penalty
    scaled = amp.scale_loss(loss)
    if use_amp:
        assert scaled.item() == 16 * loss.item()
        assert penalty.dtype == np.float32
    scaled.backward()
    assert net.model.pop_activity_penalties() == []
    return (out.data, penalty.data, loss.data, x.grad, *(p.grad for p in net.params),
            backend.xp.random.random(3))


@pytest.mark.parametrize("kind", list(_INSIDE))
@pytest.mark.parametrize("structure", ["block", "nested", "function"])
def test_penalty_inside_checkpoint(structure, kind):
    expected, actual = _Net(), _Net()
    expected.hidden.activity_regularizer = _INSIDE[kind]()
    actual.hidden.activity_regularizer = _INSIDE[kind]()
    reference = _penalized_step(expected.model, expected)
    result = _penalized_step(_segment(actual, structure), actual)
    for value, ref in zip(result, reference, strict=True):
        np.testing.assert_allclose(value, ref, **_EXACT)
    for p, before in zip(actual.params, actual.initial, strict=True):
        np.testing.assert_array_equal(p.data, before)


@pytest.mark.parametrize("value", [0.0, 3, np.float32(0.375)])
@pytest.mark.parametrize("mode", ["single", "mixed", "nested"])
@pytest.mark.xfail(strict=True, reason="K-1010")
def test_checkpoint_numeric_hook(ops_backend, value, mode):
    from lunarlearn.core.tensor import checkpoint

    def run(wrapped):
        first, last = Dense(1, bias=False), Dense(1, bias=False)
        for layer, weight in ((first, 2.), (last, -0.5)):
            layer.initialize((1,))
            layer.W.data[...] = weight
        first.activity_regularizer = reg.ActivationHook(lambda y: value)
        if mode != "single":
            last.activity_regularizer = reg.Activity(0.25, mode="l2")

        def segment(v):
            h = checkpoint(first, v) if wrapped and mode == "nested" else first(v)
            return last(h)

        x = Tensor([[1.], [-2.]], requires_grad=True)
        y = checkpoint(segment, x) if wrapped else segment(x)
        constant, = first.pop_activity_penalties()
        if wrapped:
            assert isinstance(constant, Tensor)
            assert constant.shape == () and constant.device == y.device
            assert not constant.requires_grad and not constant._prev
            assert constant.item() == value
        else:
            assert constant is value
        loss = y.sum() + constant
        if mode != "single":
            penalty, = last.pop_activity_penalties()
            assert penalty.requires_grad
            loss = loss + 3 * penalty
        loss.backward()
        assert first.pop_activity_penalties() == last.pop_activity_penalties() == []
        return y.data, loss.data, x.grad, first.W.grad, last.W.grad

    reference, actual = run(False), run(True)
    for result, expected in zip(actual, reference, strict=True):
        ops_backend.xp.testing.assert_array_equal(result, expected)


@pytest.mark.xfail(strict=True, reason="K-1010")
def test_checkpoint_invalid_hook_names_layer(ops_backend):
    from lunarlearn.core.tensor import checkpoint

    layer = Dense(1)
    layer.activity_regularizer = reg.ActivationHook(lambda y: None)
    x = Tensor([[1.]])
    layer(x)
    assert layer.pop_activity_penalties() == [None]
    with pytest.raises(TypeError, match="Dense"):
        checkpoint(layer, x)
    assert layer.pop_activity_penalties() == []


def test_penalty_inside_checkpoint_lazy_forward():
    from lunarlearn.core.tensor import checkpoint

    layer = Dense(3, activation="tanh")
    layer.activity_regularizer = reg.Activity(0.5)
    x = np.ones((2, 2))
    checkpoint(layer, Tensor(x))
    penalty, = layer.pop_activity_penalties()
    penalty.backward()
    w = to_torch(layer.W.data, requires_grad=True)
    b = to_torch(layer.b.data, requires_grad=True)
    expected = 0.5 * torch.tanh(F.linear(to_torch(x), w, b.flatten())).abs().mean()
    expected.backward()
    assert_close_torch(penalty, expected, **_EXACT)
    assert_close_torch(layer.W.grad, w.grad, **_EXACT)
    assert_close_torch(layer.b.grad, b.grad, **_EXACT)
    assert layer.pop_activity_penalties() == []


@pytest.mark.parametrize("kind", list(_INSIDE))
def test_penalty_added_after_a_nested_checkpoint_forward(kind):
    """Recomputation runs the inner checkpoint forward again, where a new penalty is ignored (Z-160)."""
    from lunarlearn.core.tensor import checkpoint

    def run(x):
        return checkpoint(lambda t: checkpoint(net.hidden, t) * 2, x)

    net = _Net()
    data = net.data(1)[0]
    x = Tensor(data, requires_grad=True)
    out = run(x)
    net.hidden.activity_regularizer = _INSIDE[kind]()
    upstream = np.random.default_rng(5).normal(size=out.shape)
    out.backward(upstream)
    assert net.hidden.pop_activity_penalties() == []
    params, ref = net.torch_params(), to_torch(data, requires_grad=True)
    expected = 2 * net.layer(params, ref)
    expected.backward(to_torch(upstream))
    assert_close_torch(out, expected, **_EXACT)
    for actual, target in zip((x, net.hidden.W, net.hidden.b), (ref, *params[:2]), strict=True):
        assert_close_torch(actual.grad, target.grad, **_EXACT)

    # The next forward includes the new penalty exactly once.
    run(x)
    penalty, = net.hidden.pop_activity_penalties()
    penalty.backward()
    assert net.hidden.pop_activity_penalties() == []


def test_later_penalty_on_an_earlier_layer():
    """A penalty added after forward is ignored, also in front of one that belongs to the loss."""
    from lunarlearn.core.tensor import checkpoint

    net = _Net()
    net.out.activity_regularizer = _INSIDE["l2"]()
    x = net.data(1)[0]
    out = checkpoint(net.model, Tensor(x))
    penalty, = net.model.pop_activity_penalties()
    net.hidden.activity_regularizer = _INSIDE["l1"]()
    (out.sum() + penalty).backward()
    params = net.torch_params()
    expected = net.head(params, net.layer(params, to_torch(x)))
    (expected.sum() + 0.5 * expected.square().mean()).backward()
    for p, ref in zip(net.params, params, strict=True):
        assert_close_torch(p.grad, ref.grad, **_EXACT)


@pytest.mark.parametrize("kind", ["l1", "consistency", "hook"])
@pytest.mark.parametrize("structure", ["block", "nested"])
def test_penalty_inside_checkpoint_trainer(without_gc, structure, kind):
    net = _Net()
    net.hidden.activity_regularizer = _INSIDE[kind]()
    net.model = _segment(net, structure)
    recorder = _Recorder(_hook_func)
    net.out.activity_regularizer = reg.ActivationHook(recorder)
    trainer, observed = _trainer(net, accumulation=2)
    x, y = net.data(2 * _STEPS)
    np.random.seed(_NOISE_SEED)
    trainer.train(_loader(x, y))
    inside = {
        "l1": _activity_penalty(0.5, "l1"),
        "consistency": _noise_penalty(net, 0.5, 0.4, "consistency"),
        "hook": lambda params, inputs, h, out: _torch_hook_func(h),
    }[kind]

    def penalty(params, inputs, h, out):
        return inside(params, inputs, h, out) + _torch_hook_func(out)

    _check(net, trainer, observed, _reference(net, x, y, penalty, accumulation=2))
    assert len(recorder.penalties) == 2 * _STEPS
    assert net.model.pop_activity_penalties() == []
    assert _alive(recorder.penalties) == []


def test_checkpoint_noise_pauses_child_penalties(without_gc):
    from lunarlearn.core.tensor import checkpoint
    from lunarlearn.nn.container import ModuleList

    net = _Net()
    recorder = _Recorder()
    net.hidden.activity_regularizer = reg.ActivationHook(recorder)
    wrapper = ModuleList([net.hidden])
    wrapper.activity_regularizer = _INSIDE["consistency"]()
    x = net.data(1)[0]
    np.random.seed(_NOISE_SEED)
    out = checkpoint(lambda v: net.out(wrapper(v)), Tensor(x))
    noise, child = wrapper.pop_activity_penalties()
    assert _alive(recorder.outputs) == []
    total = out.sum() + noise + child
    total.backward()
    # One child penalty per segment pass, never in the noisy second forward.
    assert len(recorder.outputs) == 2
    assert _alive(recorder.outputs) == _alive(recorder.penalties) == []
    assert wrapper.pop_activity_penalties() == []
    params, inputs = net.torch_params(), to_torch(x)
    h = net.layer(params, inputs)
    ref = net.head(params, h).sum() + 0.5 * h.abs().mean()
    ref = ref + _noise_penalty(net, 0.5, 0.4, "consistency")(params, inputs, h, None)
    ref.backward()
    assert_close_torch(total, ref, **_EXACT)
    for p, expected in zip(net.params, params, strict=True):
        assert_close_torch(p.grad, expected.grad, **_EXACT)


@pytest.mark.parametrize("kind", ["l1", "consistency", "hook"])
@pytest.mark.parametrize("context", ["eval", "no_grad"])
@pytest.mark.parametrize("structure", ["block", "nested", "function"])
def test_penalty_inside_checkpoint_skipped_without_training_gradient(structure, context, kind):
    net = _Net()
    net.hidden.activity_regularizer = _INSIDE[kind]()
    run = _segment(net, structure)
    x = net.data(1)[0]
    if context == "eval":
        net.hidden.eval()
        net.out.eval()
        out = run(Tensor(x))
    else:
        with backend.no_grad():
            out = run(Tensor(x))
    assert_close_torch(out, _torch_output(net, x), **_EXACT)
    assert net.hidden.pop_activity_penalties() == []


def test_evaluate_with_penalty_inside_checkpoint():
    net = _Net()
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    net.model = _segment(net, "nested")
    x, y = net.data(_STEPS)
    trainer, _ = _trainer(net)
    loss, _ = trainer.evaluate(_loader(x, y))
    expected = F.cross_entropy(_torch_output(net, x), to_torch(y)).item()
    assert loss == pytest.approx(expected, rel=1e-10)
    assert net.model.pop_activity_penalties() == []
    assert net.model.training


@pytest.mark.parametrize("context", ["eval", "no_grad", "block_penalty"])
def test_lazy_checkpoint_block_first_forward(context):
    from lunarlearn.nn.layers import CheckpointBlock

    # The warm-up pass initializes the lazy layer in eval mode under no_grad().
    inner = Dense(4, activation="tanh")
    block = CheckpointBlock([inner])
    if context == "block_penalty":
        block.activity_regularizer = reg.Activity(0.5, mode="l2")
    else:
        inner.activity_regularizer = reg.Activity(0.5, mode="l2")
    x = np.random.default_rng(3).normal(size=(_BATCH, 2))
    if context == "eval":
        block.eval()
        out = block(Tensor(x))
    elif context == "no_grad":
        with backend.no_grad():
            out = block(Tensor(x))
    else:
        out = block(Tensor(x))
    assert inner.is_initialized()
    w = to_torch(inner.W.data, requires_grad=True)
    b = to_torch(inner.b.data, requires_grad=True)
    h = torch.tanh(F.linear(to_torch(x), w, b.flatten()))
    assert_close_torch(out, h, **_EXACT)
    penalties = block.pop_activity_penalties()
    if context != "block_penalty":
        assert penalties == []
        return
    # The penalty on the block's own output keeps its gradient through recomputation.
    penalty, = penalties
    expected = 0.5 * h.square().mean()
    assert_close_torch(penalty, expected, **_EXACT)
    penalty.backward()
    expected.backward()
    assert_close_torch(inner.W.grad, w.grad, **_EXACT)
    assert_close_torch(inner.b.grad, b.grad.reshape(inner.b.shape), **_EXACT)


@pytest.mark.parametrize("kind", list(_INSIDE))
@pytest.mark.parametrize("structure", ["block", "nested", "function"])
def test_recomputation_adds_no_penalty(structure, kind):
    net = _Net()
    run = _segment(net, structure)
    x, y = net.data(1)
    loss = CrossEntropy(eps=0)(run(Tensor(x)), Tensor(y, dtype=np.int64))
    # A penalty set between forward and backward meets only the recomputation.
    net.hidden.activity_regularizer = _INSIDE[kind]()
    np.random.seed(_NOISE_SEED)
    loss.backward()
    assert net.hidden.pop_activity_penalties() == []
    params = net.torch_params()
    F.cross_entropy(net.head(params, net.layer(params, to_torch(x))), to_torch(y)).backward()
    for p, ref in zip(net.params, params, strict=True):
        assert_close_torch(p.grad, ref.grad.reshape(p.shape), **_EXACT)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["additive", "consistency", "l2"])
@pytest.mark.parametrize("use_amp", [False, True])
def test_penalty_inside_checkpoint_gpu(gpu_amp, mode, use_amp):
    expected, actual = _Net(), _Net()
    expected.hidden.activity_regularizer = _INSIDE[mode]()
    actual.hidden.activity_regularizer = _INSIDE[mode]()
    reference = _penalized_step(expected.model, expected, use_amp=use_amp)
    result = _penalized_step(_segment(actual, "block"), actual, use_amp=use_amp)
    for value, ref in zip(result, reference, strict=True):
        assert isinstance(value, gpu_amp.ndarray)
        gpu_amp.testing.assert_array_equal(value, ref)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["additive", "consistency"])
def test_noise_set_before_gpu_recomputation_adds_no_penalty(lunar, gpu, mode):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    net = _Net()
    run = _segment(net, "block")
    x, y = net.data(1)
    loss = CrossEntropy(eps=0)(run(Tensor(x)), Tensor(y, dtype=np.int64))
    net.hidden.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode=mode)
    loss.backward()
    assert net.hidden.pop_activity_penalties() == []
    params = net.torch_params()
    F.cross_entropy(net.head(params, net.layer(params, to_torch(x))), to_torch(y)).backward()
    for p, ref in zip(net.params, params, strict=True):
        assert_close_torch(p.grad, ref.grad.reshape(p.shape), rtol=1e-4, atol=1e-5)


# =====================================================================
# 10. ModuleList, FisherLogit devices and penalty roles (D-136 points 3-5)
# =====================================================================
# ModuleList is a BaseLayer, so its own activity_regularizer penalizes the
# list output once per training call, next to the penalties of its children
# (K-639). FisherLogit works on the device and in the dtype of the probabilities
# (K-642). An output penalty set as a weight penalty fails when training starts,
# with or without a global weight regularizer (K-643, D-127 message).

@pytest.mark.parametrize("structure", ["list", "nested"])
@pytest.mark.parametrize("children", ["list_only", "with_child"])
@pytest.mark.parametrize("mode", ["l1", "l2"])
def test_module_list_activity_matches_torch(mode, children, structure):
    from lunarlearn.nn.container import ModuleList

    net = _Net()
    container = ModuleList([net.hidden, net.out])
    container.activity_regularizer = reg.Activity(0.5, mode=mode)
    own = _activity_penalty(0.5, mode)
    child = None
    if children == "with_child":
        net.hidden.activity_regularizer = reg.Activity(0.25, mode="l1")
        child = _activity_penalty(0.25, "l1")
    net.model = container if structure == "list" else Sequential(container)
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)
    trainer.train(_loader(x, y))

    def penalty(params, inputs, h, out):
        # The output of the list is the head output.
        total = own(params, inputs, out, out)
        return total if child is None else total + child(params, inputs, h, out)

    _check(net, trainer, observed, _reference(net, x, y, penalty))
    assert net.model.pop_activity_penalties() == []


_FISHER_PROBS = np.array([[0.125, 0.375, 0.5], [0.75, 0.0625, 0.1875]])


def _torch_fisher(p, lam, reduce):
    per_sample = (p * (1 - p)).sum(-1)
    return lam * (per_sample.mean() if reduce == "mean" else per_sample.sum())


@pytest.mark.parametrize("reduce", ["mean", "sum"])
@pytest.mark.parametrize("dtype,tol", [("float16", dict(rtol=1e-3, atol=1e-4)),
                                       ("float32", dict(rtol=1e-6, atol=1e-7))])
def test_fisher_logit_keeps_output_dtype(dtype, tol, reduce):
    # Multiples of 1/16 are exact in float16, so only the reductions round.
    p = Tensor(_FISHER_PROBS, dtype=dtype, requires_grad=True)
    penalty = reg.FisherLogit(lam=0.5, reduce=reduce).activity_loss(p, None, None)
    assert penalty.dtype == np.dtype(dtype)
    ref_p = to_torch(_FISHER_PROBS, requires_grad=True)
    expected = _torch_fisher(ref_p, 0.5, reduce)
    assert_close_torch(penalty, expected, **tol)
    penalty.backward()
    expected.backward()
    assert p.grad.dtype == np.dtype(dtype)
    assert_close_torch(p.grad, ref_p.grad, **tol)


@pytest.mark.gpu
@pytest.mark.parametrize("reduce", ["mean", "sum"])
@pytest.mark.parametrize("direction", ["cpu_input_gpu_active", "gpu_input_cpu_active"])
def test_fisher_logit_on_input_device(lunar, gpu, direction, reduce):
    if direction == "cpu_input_gpu_active":
        p = Tensor(_FISHER_PROBS, requires_grad=True)
        lunar.use_gpu(warmup=False)
        device = "cpu"
    else:
        p = Tensor(gpu.asarray(_FISHER_PROBS), requires_grad=True)
        device = "gpu"
    assert p.device == device and p.dtype == np.float64
    penalty = reg.FisherLogit(lam=0.5, reduce=reduce).activity_loss(p, None, None)
    ref_p = to_torch(_FISHER_PROBS, requires_grad=True)
    expected = _torch_fisher(ref_p, 0.5, reduce)
    penalty.backward()
    expected.backward()
    assert penalty.device == device
    assert backend.device_of(p.grad) == device
    assert_close_torch(penalty, expected, **_EXACT)
    assert_close_torch(p.grad, ref_p.grad, **_EXACT)


_OUTPUT_PENALTIES = {
    "activity": lambda: reg.Activity(0.5, mode="l2"),
    "noise": lambda: reg.Noise(lam=0.5, sigma=0.4),
    "hook": lambda: reg.ActivationHook(_hook_func),
    "fisher": lambda: reg.FisherLogit(lam=0.5),
}


def _misplaced_penalty_model(target, penalty):
    """Return (model, inner Dense) with penalty as a weight penalty of the inner layer.

    Eager targets initialize their weights. Lazy targets create them in the
    first forward pass, so a parameter penalty from set_param exists only then.
    """
    from lunarlearn.nn.container import ModuleList

    lazy = target.startswith("lazy")
    inner = Dense(4, activation="tanh")
    head = Dense(3)
    if not lazy:
        inner.initialize((2,))
        head.initialize((4,))
    if target.endswith("nested_param"):
        model = Sequential(ModuleList([Sequential(inner)]), head)
    else:
        model = Sequential(inner, head)
    if target.endswith("layer"):
        inner.regularizer = penalty
    elif lazy:
        inner.set_param("W", regularizer=penalty)
    else:
        inner.W.regularizer = penalty
    return model, inner


def _same_rng_state(left, right):
    return (left[0] == right[0] and np.array_equal(left[1], right[1])
            and left[2:] == right[2:])


@pytest.mark.parametrize("target", ["layer", "param", "nested_param", "lazy_layer", "lazy_param", "lazy_nested_param"])
@pytest.mark.parametrize("kind", list(_OUTPUT_PENALTIES))
def test_output_penalty_as_weight_penalty_raises_at_train_start(kind, target):
    model, inner = _misplaced_penalty_model(target, _OUTPUT_PENALTIES[kind]())
    twin, _ = _misplaced_penalty_model(target, None)
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(2 * _BATCH, 2)), rng.integers(3, size=2 * _BATCH)
    # Without a global weight regularizer the zero main loss left a silent zero gradient.
    trainer = Trainer(model, SGD(learning_rate=_LR), _zero_loss)
    started = []
    trainer.register_hook("on_train_start", lambda trainer, **logs: started.append(True))
    before = [p.data.copy() for p in model.parameters()]
    state = np.random.get_state()

    with pytest.raises(TypeError, match=r"penalizes layer outputs.*layer\.activity_regularizer"):
        trainer.train(_loader(x, y))

    assert started == [] and trainer.trained_steps == 0
    assert _same_rng_state(np.random.get_state(), state)
    assert model.pop_activity_penalties() == []
    if target.startswith("lazy"):
        # The preview draws the weights from a seed derived from this state (D-140). The same
        # training without the misplaced penalty and with a zero rate keeps those weights.
        np.random.set_state(state)
        Trainer(twin, SGD(learning_rate=0.0), _zero_loss).train(_loader(x, y))
        before = [p.data for p in twin.parameters()]
        assert inner.W is not None
    after = [p.data for p in model.parameters()]
    assert len(after) == len(before) == 4
    for value, ref in zip(after, before, strict=True):
        np.testing.assert_array_equal(value, ref)


@pytest.mark.parametrize("global_penalty", [False, True])
def test_weight_penalties_and_activity_penalty_keep_their_roles(global_penalty):
    net = _Net(hidden_bias=False)
    net.hidden.regularizer = reg.L2(0.07)
    net.out.W.regularizer = reg.L2(0.03)
    net.hidden.activity_regularizer = reg.Activity(0.5, mode="l2")
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)

    def weight_penalty(params):
        # Override mode: the parameter penalty of out.W and the layer penalty of
        # hidden.W replace the zero global penalty, and out.b is exempt.
        return 0.5 * 0.07 * params[0].square().sum() + 0.5 * 0.03 * params[1].square().sum()

    if global_penalty:
        trainer.regularization(reg.L2(0.0))
    # Layer and parameter weight penalties apply through the global regularizer only.
    trainer.train(_loader(x, y))
    reference = _reference(net, x, y, _activity_penalty(0.5, "l2"),
                           weight_penalty=weight_penalty if global_penalty else None)
    _check(net, trainer, observed, reference)


# =====================================================================
# 11. The second forward of Noise consistency (K-640, K-641, D-136 points 6-7)
# =====================================================================
# Noise(mode="consistency") runs the layer again on x + eps with the same
# remaining call arguments and with gradients. During that pass
# BaseLayer.__call__ collects no penalties, so the children of a wrapper are
# penalized once, from the first pass (K-640), and a recurrent layer restarts
# from the same initial_state (K-641). A call that cannot be repeated raises
# TypeError (output is not a Tensor) or ValueError (the second output has
# another shape), naming the layer and pointing to mode="additive".

_WRAPPERS = ["shared", "spectral", "list"]


def _wrap(kind, layer):
    from lunarlearn.nn.container import ModuleList, SharedBlock
    from lunarlearn.nn.layers.spectralnorm import SpectralNorm

    if kind == "shared":
        return SharedBlock(layer)
    if kind == "list":
        return ModuleList([layer])
    return SpectralNorm(layer)


def _spectral_twin(net, u):
    """Replace net.layer by the same layer on W / sigma(W), with one power iteration per call.

    Like SpectralNorm in training, every forward pass (the second pass of Noise
    included) updates the stored u, and only W in sigma = u.T @ W @ v carries
    a gradient.
    """
    plain = net.layer
    state = {"u": to_torch(u)}

    def layer(params, x):
        w = params[0]
        with torch.no_grad():
            v = w.T @ state["u"]
            v = v / v.norm()
            state["u"] = w @ v
            state["u"] = state["u"] / state["u"].norm()
        sigma = (state["u"].T @ w @ v).squeeze()
        return plain([w / sigma, *params[1:]], x)

    net.layer = layer


@pytest.mark.parametrize("kind", _WRAPPERS)
def test_noise_on_wrapper_without_noise_keeps_child_penalty(kind):
    layer = Dense(2, bias=False)
    layer.initialize((2,))
    layer.W.data[...] = np.diag([2., 1.])
    wrapper = _wrap(kind, layer)
    if kind == "spectral":
        # e1 is the exact leading singular vector of diag(2, 1), so each power
        # iteration keeps it and sigma = W[0, 0] in both passes.
        wrapper.u.data[...] = [[1.], [0.]]
    layer.activity_regularizer = reg.Activity(0.5, mode="l2")
    wrapper.activity_regularizer = reg.Noise(lam=1.0, sigma=0.0, mode="consistency")
    x = np.array([[1., 2.]])
    w = to_torch(layer.W.data, requires_grad=True)
    weight = w / w[0, 0] if kind == "spectral" else w
    # Plain wrappers: A = x W.T = [[2, 2]], 0.5 * mean(A²) = 2 and dW = 0.5 * A.T x = [[1, 2], [1, 2]].
    expected = 0.5 * F.linear(to_torch(x), weight).square().mean()

    wrapper(Tensor(x))
    child, = layer.pop_activity_penalties()
    noise, = wrapper.pop_activity_penalties()
    # sigma = 0 repeats the first pass exactly.
    assert float(noise.data) == 0.0
    assert_close_torch(child, expected, **_EXACT)
    (noise + child).backward()
    expected.backward()
    assert_close_torch(layer.W.grad, w.grad, **_EXACT)

    # Collection resumes once the second pass is over.
    wrapper(Tensor(x))
    assert len(layer.pop_activity_penalties()) == 1
    assert len(wrapper.pop_activity_penalties()) == 1


@pytest.mark.parametrize("loss", ["ce", "zero"])
@pytest.mark.parametrize("kind", _WRAPPERS)
def test_noise_on_wrapper_with_child_penalty_matches_torch(kind, loss):
    net = _Net()
    wrapper = _wrap(kind, net.hidden)
    if kind == "spectral":
        wrapper.u.data[...] = 0.5
        _spectral_twin(net, wrapper.u.data)
    net.model = Sequential(wrapper, net.out)
    net.hidden.activity_regularizer = reg.Activity(0.25, mode="l1")
    wrapper.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode="consistency")
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net, loss=loss)
    np.random.seed(_NOISE_SEED)
    trainer.train(_loader(x, y))

    child = _activity_penalty(0.25, "l1")
    # f(x + eps) runs the wrapped layer, so the gradient flows through both passes.
    noise = _noise_penalty(net, 0.5, 0.4, "consistency")

    def penalty(params, inputs, h, out):
        # The child penalty uses the first pass only.
        return child(params, inputs, h, out) + noise(params, inputs, h, out)

    _check(net, trainer, observed, _reference(net, x, y, penalty, loss=loss))
    assert net.model.pop_activity_penalties() == []


def _rnn(hidden, features, timesteps, wxh, whh, **kwargs):
    from lunarlearn.nn.layers import RNN

    layer = RNN(hidden, bias=False, **kwargs)
    layer.initialize((timesteps, features))
    # Stored as (in, out) for x_t @ Wxh and h @ Whh.
    layer.cell.Wxh.data[...] = wxh
    layer.cell.Whh.data[...] = whh
    return layer


def _torch_rnn(x, h, wxh, whh):
    for t in range(x.shape[1]):
        h = torch.tanh(x[:, t] @ wxh + h @ whh)
    return h


def _call_with_state(layer, how, x, h0):
    """Call a layer, or SharedBlock(layer), with the initial state as a second argument."""
    from lunarlearn.nn.container import SharedBlock

    if how == "positional":
        return layer, layer(Tensor(x), Tensor(h0))
    if how == "keyword":
        return layer, layer(Tensor(x), initial_state=Tensor(h0))
    wrapper = SharedBlock(layer)
    return wrapper, wrapper(Tensor(x), initial_state=Tensor(h0))


_STATE_CALLS = ["positional", "keyword", "shared_keyword"]


@pytest.mark.parametrize("how", _STATE_CALLS)
def test_noise_repeats_initial_state_without_noise(how):
    layer = _rnn(1, 1, 1, 1.0, 1.0)
    target = layer if how != "shared_keyword" else None
    x, h0 = np.zeros((1, 1, 1)), np.ones((1, 1))
    if target is not None:
        target.activity_regularizer = reg.Noise(lam=1.0, sigma=0.0, mode="consistency")
        _, out = _call_with_state(layer, how, x, h0)
    else:
        from lunarlearn.nn.container import SharedBlock

        target = SharedBlock(layer)
        target.activity_regularizer = reg.Noise(lam=1.0, sigma=0.0, mode="consistency")
        out = target(Tensor(x), initial_state=Tensor(h0))
    # h1 = tanh(0 * 1 + 1 * 1) in both passes. A second pass from the zero
    # state would give tanh(0) = 0 and a penalty tanh(1)².
    np.testing.assert_allclose(out.data, [[np.tanh(1.0)]], rtol=1e-12)
    penalty, = target.pop_activity_penalties()
    assert float(penalty.data) == 0.0


@pytest.mark.parametrize("how", _STATE_CALLS)
def test_noise_consistency_with_initial_state_matches_torch(how):
    from lunarlearn.nn.container import SharedBlock

    rng = np.random.default_rng(3)
    wxh, whh = rng.normal(scale=0.5, size=(2, 2)), rng.normal(scale=0.5, size=(2, 2))
    x, h0 = rng.normal(size=(2, 3, 2)), rng.normal(size=(2, 2))
    layer = _rnn(2, 2, 3, wxh, whh)
    target = SharedBlock(layer) if how == "shared_keyword" else layer
    target.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode="consistency")
    np.random.seed(_NOISE_SEED)
    if how == "positional":
        target(Tensor(x), Tensor(h0))
    else:
        target(Tensor(x), initial_state=Tensor(h0))
    penalty, = target.pop_activity_penalties()

    eps = np.random.RandomState(_NOISE_SEED).normal(0.0, 0.4, size=x.shape)
    t_wxh, t_whh = to_torch(wxh, requires_grad=True), to_torch(whh, requires_grad=True)
    t_x, t_h0 = to_torch(x), to_torch(h0)
    # Both passes start from the same initial state.
    first = _torch_rnn(t_x, t_h0, t_wxh, t_whh)
    second = _torch_rnn(t_x + torch.from_numpy(eps), t_h0, t_wxh, t_whh)
    expected = 0.5 * (second - first).square().mean()
    assert_close_torch(penalty, expected, **_EXACT)
    penalty.backward()
    expected.backward()
    assert_close_torch(layer.cell.Wxh.grad, t_wxh.grad, **_EXACT)
    assert_close_torch(layer.cell.Whh.grad, t_whh.grad, **_EXACT)


class _Unrepeatable(BaseLayer):
    """Return tanh(x) on odd calls, and on even calls fail or return something else.

    second: "shape" (one column fewer), "tuple" (not a Tensor) or "forward"
    (RuntimeError inside the forward pass).
    """

    def __init__(self, second):
        super().__init__()
        self.second, self.calls = second, 0

    def forward(self, x):
        self.calls += 1
        out = ops.tanh(x)
        if self.calls % 2:
            return out
        if self.second == "forward":
            raise RuntimeError("second forward failed")
        return out[:, :1] if self.second == "shape" else (out, out)


def _probe_collects():
    """A fresh layer with an output penalty adds exactly one penalty per training call."""
    probe = Dense(2, bias=False)
    probe.initialize((2,))
    probe.activity_regularizer = reg.Activity(0.5, mode="l2")
    probe(Tensor(np.ones((1, 2))))
    return len(probe.pop_activity_penalties()) == 1


_UNREPEATABLE = {
    # case: (make the layer, call it, expected error, layer name in the message)
    "return_state": (lambda: _rnn(2, 2, 1, np.eye(2), np.eye(2)),
                     lambda layer, x: layer(Tensor(x[:, None]), return_state=True), TypeError, "RNN"),
    "tuple": (lambda: _Unrepeatable("tuple"), lambda layer, x: layer(Tensor(x)), TypeError, "_Unrepeatable"),
    "shape": (lambda: _Unrepeatable("shape"), lambda layer, x: layer(Tensor(x)), ValueError, "_Unrepeatable"),
}


@pytest.mark.parametrize("case", list(_UNREPEATABLE))
def test_noise_rejects_call_it_cannot_repeat(case):
    make, call, error, name = _UNREPEATABLE[case]
    layer = make()
    layer.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode="consistency")
    with pytest.raises(error, match=rf"(?s){name}\b.*additive"):
        call(layer, np.ones((2, 2)))
    assert layer.pop_activity_penalties() == []
    assert _probe_collects()


def test_noise_checks_first_output_before_second_pass():
    layer = _rnn(2, 2, 1, np.eye(2), np.eye(2))
    layer.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode="consistency")
    calls = []
    forward = layer.forward

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return forward(*args, **kwargs)

    layer.forward = counted
    # A tuple output cannot be compared, so no second pass (with its side effects) runs.
    with pytest.raises(TypeError, match=r"(?s)RNN\b.*first.*additive"):
        layer(Tensor(np.ones((2, 1, 2))), return_state=True)
    assert calls == [{"return_state": True}]
    assert layer.pop_activity_penalties() == []


@pytest.mark.parametrize("second", [
    "forward",
    "shape",
    "tuple",
])
def test_penalty_collection_resumes_after_failed_second_pass(second):
    layer = _Unrepeatable(second)
    layer.activity_regularizer = reg.Noise(lam=0.5, sigma=0.4, mode="consistency")
    with pytest.raises((RuntimeError, TypeError, ValueError), match="second forward failed|additive"):
        layer(Tensor(np.ones((2, 2))))
    assert _probe_collects()
    # The same layer works again on its next (odd) call, and so does its own penalty.
    layer.activity_regularizer = reg.Activity(0.5, mode="l2")
    layer(Tensor(np.ones((2, 2))))
    assert len(layer.pop_activity_penalties()) == 1


def _torch_fisher_rnn(h):
    return 0.5 * (h * (1 - h)).sum(-1).mean()


_STATE_PENALTIES = {
    # kind: (LunarLearn penalty, torch penalty of the RNN output h)
    "activity": (lambda: reg.Activity(0.5, mode="l2"), lambda h: 0.5 * h.square().mean()),
    "hook": (lambda: reg.ActivationHook(_hook_func), _torch_hook_func),
    "fisher": (lambda: reg.FisherLogit(0.5), _torch_fisher_rnn),
    "additive": (lambda: reg.Noise(lam=0.5, sigma=0.4, mode="additive"),
                 lambda h: 0.5 * (h + torch.from_numpy(
                     np.random.RandomState(_NOISE_SEED).normal(0.0, 0.4, size=tuple(h.shape)))).abs().mean()),
}


@pytest.mark.parametrize("how", _STATE_CALLS[:2])
@pytest.mark.parametrize("kind", list(_STATE_PENALTIES))
def test_output_penalties_on_layer_with_extra_arguments(kind, how):
    make, formula = _STATE_PENALTIES[kind]
    rng = np.random.default_rng(5)
    wxh, whh = rng.normal(scale=0.5, size=(2, 2)), rng.normal(scale=0.5, size=(2, 2))
    x, h0 = rng.normal(size=(2, 3, 2)), rng.normal(size=(2, 2))
    layer = _rnn(2, 2, 3, wxh, whh)
    layer.activity_regularizer = make()
    np.random.seed(_NOISE_SEED)
    _call_with_state(layer, how, x, h0)
    penalty, = layer.pop_activity_penalties()

    t_wxh, t_whh = to_torch(wxh, requires_grad=True), to_torch(whh, requires_grad=True)
    expected = formula(_torch_rnn(to_torch(x), to_torch(h0), t_wxh, t_whh))
    assert_close_torch(penalty, expected, **_EXACT)
    penalty.backward()
    expected.backward()
    assert_close_torch(layer.cell.Wxh.grad, t_wxh.grad, **_EXACT)
    assert_close_torch(layer.cell.Whh.grad, t_whh.grad, **_EXACT)


def test_three_argument_activity_loss_subclass_still_works():
    from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer

    class ScaledByInput(ActivityRegularizer):
        """A subclass written before D-136 point 7, with the original signature."""

        def __init__(self):
            super().__init__()
            self.layers = []

        def activity_loss(self, output, inputs, layer):
            self.layers.append(layer)
            return 0.5 * ops.mean(output ** 2) * ops.mean(Tensor(inputs) ** 2)

    net = _Net()
    penalty = ScaledByInput()
    net.hidden.activity_regularizer = penalty
    x, y = net.data(_STEPS)
    trainer, observed = _trainer(net)
    trainer.train(_loader(x, y))

    def reference_penalty(params, inputs, h, out):
        return 0.5 * h.square().mean() * inputs.square().mean()

    _check(net, trainer, observed, _reference(net, x, y, reference_penalty))
    assert penalty.layers == [net.hidden] * _STEPS
