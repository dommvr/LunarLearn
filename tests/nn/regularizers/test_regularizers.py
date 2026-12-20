"""Weight penalties and constrained SGD against independent PyTorch objectives."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Parameter, ops
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn import regularizers as reg
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import GRU, LSTM, RNN, Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from tests.helpers import assert_close_torch, to_torch


def _train(penalty, weights, accumulation, steps, use_amp=False):
    layer = Dense(len(weights), bias=False)
    layer.initialize((weights.shape[1],))
    layer.W.data[...] = backend.xp.asarray(weights)
    trainer = Trainer(Sequential(layer), SGD(learning_rate=0.125), CrossEntropy(eps=0))
    trainer.regularization(penalty)
    trainer.gradient_options["accumulation_steps"] = accumulation
    rng = np.random.default_rng(42)
    x = rng.normal(size=(steps * accumulation * 3, weights.shape[1]))
    y = rng.integers(len(weights), size=len(x), dtype=np.int64)
    loader = DataLoader(ArrayDataset(x, y), batch_size=3, shuffle=False)
    trainer.train(loader, train_amp=use_amp)
    assert trainer.trained_steps == steps
    return layer.W, to_torch(x), to_torch(y)


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("use_amp", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_three_steps(lunar, monkeypatch, request, accumulation, use_amp):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if use_amp:
        gpu = request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
        lunar.set_mixed_precision(True)
        lunar.set_scaling_factor(16)

    weights = np.array([[0.5, -0.25], [-0.125, 0.375], [0.25, 0.125]])
    actual, x, y = _train(reg.L1(0.17), weights, accumulation, 3, use_amp)
    w = to_torch(weights, requires_grad=True)
    for inputs, labels in zip(x.chunk(3), y.chunk(3), strict=True):
        loss = F.cross_entropy(F.linear(inputs, w), labels) + 0.17 * w.abs().sum()
        grad, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= 0.125 * grad
    if use_amp:
        assert isinstance(actual.data, gpu.ndarray)
        assert_close_torch(actual.data, w, atol=2e-4, rtol=1e-3)
    else:
        assert_close_torch(actual.data, w, atol=1e-12, rtol=1e-12)


def _group_lasso(w):
    # Group Lasso, https://group-lasso.readthedocs.io/en/latest/maths.html
    # lambda * sum_g sqrt(|g|) * ||W_g||_2, one row or output filter per group.
    groups = w.flatten(1)
    return 0.17 * groups.size(1)**0.5 * torch.linalg.vector_norm(groups, dim=1).sum()


def _orthogonal(w):
    matrix = w.flatten(1)
    return 0.17 * (matrix.T @ matrix - torch.eye(matrix.size(1), dtype=w.dtype)).square().sum()



_PENALTIES = [
    pytest.param(lambda: reg.L1(0.17), lambda w: 0.17 * w.abs().sum(), id="l1"),
    pytest.param(lambda: reg.L2(0.17), lambda w: 0.085 * w.square().sum(), id="l2"),
    pytest.param(lambda: reg.ElasticNet(0.17, 0.26),
                 lambda w: 0.17 * w.abs().sum() + 0.13 * w.square().sum(), id="elastic"),
    pytest.param(lambda: reg.Orthogonal(0.17), _orthogonal, id="orthogonal"),
    pytest.param(lambda: reg.NuclearNorm(0.17),
                 lambda w: 0.17 * torch.linalg.matrix_norm(w.flatten(1), ord="nuc"), id="nuclear"),
    pytest.param(lambda: reg.SpectralNorm(0.17, n_iter=32),
                 lambda w: 0.17 * torch.linalg.matrix_norm(w.flatten(1), ord=2), id="spectral"),
    pytest.param(lambda: reg.GradientHook(lambda p: ops.sum(p.to_compute() ** 3)),
                 lambda w: w.pow(3).sum(), id="hook"),
    pytest.param(lambda: reg.GroupLasso(lam=0.17), _group_lasso, id="group"),
]


def _check(actual, expected, *pairs, tol=1e-11):
    assert actual.requires_grad
    assert_close_torch(actual, expected, rtol=tol, atol=tol)
    actual.backward()
    expected.backward()
    for p, w in pairs:
        assert np.isfinite(p.grad).all()
        assert_close_torch(p.grad, w.grad, rtol=tol, atol=tol)


@pytest.mark.parametrize("factory,formula", _PENALTIES)
@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 2, 2), (1, 3)])
@pytest.mark.parametrize("on_model", [False, True])
def test_penalty(lunar, factory, formula, shape, on_model):
    values = np.random.default_rng(42).normal(size=shape)
    values[0] *= 5  # Separate the leading singular value for power iteration.
    model = Module()
    model.W = Parameter(values)
    w = to_torch(values, requires_grad=True)
    penalty = factory()
    actual = penalty(model) if on_model else penalty.loss(model.W)
    # Each normalization in the power iteration adds 1e-8 to the divisor.
    tol = 1e-8 if isinstance(penalty, reg.SpectralNorm) else 1e-11
    _check(actual, formula(w), (model.W, w), tol=tol)


@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 2, 2)])
def test_zero_group(lunar, shape):
    values = np.ones(shape)
    values[0] = 0
    p = Parameter(values)
    w = to_torch(values, requires_grad=True)
    _check(reg.GroupLasso(lam=0.17).loss(p), _group_lasso(w), (p, w))


@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 2, 2)])
# The model adapter must also handle Parameter arithmetic (K-298).
@pytest.mark.parametrize("on_model", [
    pytest.param(False),
    pytest.param(True),
])
def test_information_bottleneck(lunar, shape, on_model):
    rng = np.random.default_rng(6)
    model = Module()
    model.mu = Parameter(rng.normal(size=shape))
    model.logvar = Parameter(rng.normal(size=shape))
    mu, logvar = (to_torch(p.data, requires_grad=True) for p in (model.mu, model.logvar))
    expected = 0.085 * (mu.square() + logvar.exp() - logvar - 1).sum()
    penalty = reg.InformationBottleneck(0.17)
    actual = penalty(model) if on_model else penalty.loss(model.mu, model.logvar)
    _check(actual, expected, (model.mu, mu), (model.logvar, logvar))


def test_bias(lunar):
    layer = Dense(2)
    layer.initialize((3,))
    layer.b.data[...] = 2
    w = to_torch(layer.W.data, requires_grad=True)
    _check(reg.L1(0.17)(Sequential(layer)), 0.17 * w.abs().sum(), (layer.W, w))
    assert layer.b.grad is None or not layer.b.grad.any()


@pytest.mark.parametrize("excluded", [
    pytest.param("decay_exempt"),
    "requires_grad",
])
def test_excluded_weight(lunar, excluded):
    model = Module()
    model.W = Parameter(np.ones((2, 3)), requires_grad=excluded != "requires_grad")
    model.W.decay_exempt = excluded == "decay_exempt"
    assert reg.L1(0.17)(model).data.item() == 0


def test_shared_weight(lunar):
    first, second = Dense(2, bias=False), Dense(2, bias=False)
    first.initialize((2,))
    second.initialize((2,))
    second.W = first.W
    w = to_torch(first.W.data, requires_grad=True)
    _check(reg.L1(0.17)(Sequential(first, second)), 0.17 * w.abs().sum(), (first.W, w))


@pytest.mark.parametrize("mode", ["override", "additive"])
@pytest.mark.parametrize("local", ["layer", "param"])
@pytest.mark.parametrize("composite", [
    False, pytest.param(True),
])
def test_combine(lunar, mode, local, composite):
    layer = Dense(2, bias=False)
    layer.initialize((3,))
    owner = layer if local == "layer" else layer.W
    owner.regularizer = reg.L1(0.31)
    penalty = (reg.CompositeRegularizer([reg.L1(0.1), reg.L1(0.07)], combine_mode=mode)
               if composite else reg.L1(0.17, combine_mode=mode))
    w = to_torch(layer.W.data, requires_grad=True)
    factor = 0.31 if mode == "override" else 0.48
    _check(penalty(Sequential(layer)), factor * w.abs().sum(), (layer.W, w))


@pytest.mark.parametrize("on_model", [False, True])
@pytest.mark.parametrize("operator", ["constructor", "+", "|"])
@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 1, 3)])
def test_nested_composite(lunar, on_model, operator, shape):
    model = Module()
    model.W = Parameter(np.array([[-1., 2., 3.], [1., -2., 0.5]]).reshape(shape))
    w = to_torch(model.W.data, requires_grad=True)
    left, right = reg.L1(0.13), reg.Orthogonal(0.17)
    pair = reg.CompositeRegularizer([left, right])
    extra = reg.L1(0.4)
    if operator == "+":
        penalty = pair + extra
    elif operator == "|":
        penalty = pair | extra
    else:
        penalty = reg.CompositeRegularizer([pair, extra])
    assert pair.regularizers == [left, right]
    assert penalty.regularizers == [left, right, extra]
    assert_close_torch(pair.loss(model.W), 0.13 * w.abs().sum() + _orthogonal(w))
    assert_close_torch(extra.loss(model.W), 0.4 * w.abs().sum())
    actual = penalty(model) if on_model else penalty.loss(model.W)
    _check(actual, 0.53 * w.abs().sum() + _orthogonal(w), (model.W, w))


def test_mode_and_state(lunar):
    with pytest.raises(ValueError, match="combine_mode"):
        reg.L1(combine_mode="unknown")
    restored = reg.L1()
    restored.load_state_dict(reg.L1(0.17, "additive").state_dict())
    assert restored.combine_mode == "additive"
    assert restored.loss(Parameter(np.ones((1, 1)))).data.item() == pytest.approx(0.17)


def test_sharpness_state(lunar):
    assert reg.SharpnessAware().state_dict()["combine_mode"] == "override"


@pytest.mark.parametrize("with_layer", [False, True])
@pytest.mark.parametrize("detach", [False, True])
def test_sharpness_value(lunar, with_layer, detach):
    # The derivative 2 * lam * Hessian(L) @ grad(L) needs second-order AD (D-008).
    model = Module()
    model.W = Parameter(np.array([[2., -3.]]))
    model.unused = Parameter(np.ones((2, 2)))
    w = to_torch(model.W.data, requires_grad=True)
    ops.sum(model.W.to_compute() ** 3).backward()
    grad, = torch.autograd.grad(w.pow(3).sum(), w)
    actual = reg.SharpnessAware(0.17, with_layer, detach)(model)
    assert_close_torch(actual, 0.17 * grad.square().sum())


@pytest.mark.parametrize("axis", [0, 1])
def test_max_norm_step(lunar, axis):
    weights = np.array([[3., 0.1], [0.2, 0.3]])
    actual, x, y = _train(reg.MaxNorm(1., axis), weights, 1, 1)
    w = to_torch(weights, requires_grad=True)
    grad, = torch.autograd.grad(F.cross_entropy(F.linear(x, w), y), w)
    updated = w - 0.125 * grad
    norms = torch.linalg.vector_norm(updated, dim=axis, keepdim=True)
    assert norms.min() < 1 < norms.max()
    assert_close_torch(actual.data, updated / norms.clamp_min(1), atol=1e-11, rtol=1e-11)


# K-395 also requires updating the original storage after K-298.
def test_max_norm_in_place(lunar):
    p = Parameter(np.array([[3., 4.], [0., 0.], [0.1, 0.2]]))
    data = p.data
    constraint = reg.MaxNorm(2., axis=1)
    assert constraint.loss(p).data.item() == 0
    constraint.project(p)
    assert p.data is data
    np.testing.assert_allclose(data, [[1.2, 1.6], [0., 0.], [0.1, 0.2]], atol=1e-12, rtol=1e-12)


def test_broadcast_latent_variance(lunar):
    mu = lunar.Tensor([[0.5, 0.3], [0.2, -0.8]], requires_grad=True)
    logvar = lunar.Tensor([[-0.4, 0.7]], requires_grad=True)
    m, v = (to_torch(t, requires_grad=True) for t in (mu, logvar))
    expected = 0.085 * (m.square() + v.exp() - v - 1).sum()
    _check(reg.InformationBottleneck(0.17).loss(mu, logvar), expected, (mu, m), (logvar, v))


def test_gradient_hook_after_backward(lunar):
    model = Module()
    model.W = Parameter(np.array([[1., -2.]]))
    w = to_torch(model.W.data, requires_grad=True)
    ops.sum(model.W.to_compute() ** 2).backward()
    grad, = torch.autograd.grad(w.square().sum(), w)
    hook = reg.GradientHook(lambda p: ops.sum(p.grad ** 2))
    assert_close_torch(hook(model), grad.square().sum())


def test_empty_composite(lunar):
    empty = reg.CompositeRegularizer([])
    model = Module()
    model.W = Parameter(np.ones((2, 2)))
    assert empty.loss(model.W).data.item() == 0
    assert empty(model).data.item() == 0


# ---------------------------------------------------------------- review F3.25N-C (D-076)

@pytest.mark.parametrize("setting", ["decay_exempt", "frozen"])
def test_layer_exclusion(lunar, setting):
    kept, excluded = Dense(2, bias=False), Dense(2, bias=False)
    kept.initialize((3,))
    excluded.initialize((2,))
    setattr(excluded, setting, True)
    w = to_torch(kept.W.data, requires_grad=True)
    _check(reg.L1(0.17)(Sequential(kept, excluded)), 0.17 * w.abs().sum(), (kept.W, w))
    assert excluded.W.grad is None or not excluded.W.grad.any()


# Gate weights by name. Every other recurrent parameter is a bias (K-565).
_RECURRENT_WEIGHTS = [
    (RNN, {"Wxh", "Whh"}),
    (LSTM, {"Wi", "Wf", "Wo", "Wg", "Ui", "Uf", "Uo", "Ug"}),
    (GRU, {"Wz", "Wr", "Wh", "Uz", "Ur", "Uh"}),
]


@pytest.mark.parametrize("cls,weights", _RECURRENT_WEIGHTS, ids=lambda v: getattr(v, "__name__", ""))
def test_recurrent_biases(lunar, cls, weights):
    model = Sequential(cls(3))
    model(lunar.Tensor(np.random.default_rng(4).normal(size=(2, 4, 3))))
    named = dict(model.named_parameters())
    for param in named.values():
        param.data[...] += 1  # Nonzero biases expose any bias in the penalty.
    pairs = [(p, to_torch(p.data, requires_grad=True))
             for name, p in named.items() if name.rsplit(".", 1)[-1] in weights]
    assert len(pairs) == len(weights) < len(named)
    expected = 0.17 * sum(w.abs().sum() for _, w in pairs)
    _check(reg.L1(0.17)(model), expected, *pairs)


@pytest.mark.parametrize("mode", ["override", "additive"])
def test_local_precedence_nested(lunar, mode):
    layer = Dense(2, bias=False)
    layer.initialize((3,))
    layer.regularizer = reg.L1(0.31)
    layer.W.regularizer = reg.L1(0.05)
    inner = reg.L1(0.1, combine_mode="additive") + reg.L1(0.07)
    penalty = reg.CompositeRegularizer([inner, reg.L1(0.02)], combine_mode=mode)
    # Override keeps only the parameter setting. Additive counts each level once.
    factor = 0.05 if mode == "override" else 0.19 + 0.31 + 0.05
    w = to_torch(layer.W.data, requires_grad=True)
    _check(penalty(Sequential(layer)), factor * w.abs().sum(), (layer.W, w))


def _constrained_model():
    first, second = Dense(2), Dense(2, bias=False)
    first.initialize((3,))
    second.initialize((2,))
    xp = backend.xp
    first.W.data[...] = xp.asarray([[3., 0.1, 0.], [0.2, 0.3, 0.1]])
    first.b.data[...] = xp.asarray([[5., -4.]])
    second.W.data[...] = xp.asarray([[2., 2.], [0.1, 0.1]])
    second.decay_exempt = True
    return first, second


def test_max_norm_composite_scope(lunar):
    first, second = _constrained_model()
    w1, b1, w2 = (to_torch(p.data, requires_grad=True) for p in (first.W, first.b, second.W))
    trainer = Trainer(Sequential(first, second), SGD(learning_rate=0.01), CrossEntropy(eps=0))
    trainer.regularization(reg.L1(0.0) + reg.MaxNorm(1., axis=1))
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(3, 3)), np.array([0, 1, 1])
    trainer.train(DataLoader(ArrayDataset(x, y), batch_size=3, shuffle=False))
    loss = F.cross_entropy(F.linear(F.linear(to_torch(x), w1, b1[0]), w2), to_torch(y))
    grads = torch.autograd.grad(loss, (w1, b1, w2))
    w1, b1, w2 = (t - 0.01 * g for t, g in zip((w1, b1, w2), grads, strict=True))
    # Only the global weight is projected. The bias and the exempt layer keep the SGD update.
    w1 = w1 / torch.linalg.vector_norm(w1, dim=1, keepdim=True).clamp_min(1)
    for actual, expected in zip((first.W, first.b, second.W), (w1, b1, w2), strict=True):
        assert_close_torch(actual.data, expected, atol=1e-12, rtol=1e-12)


def test_max_norm_after_skipped_step(lunar):
    first, _ = _constrained_model()
    before = first.W.data.copy()
    trainer = Trainer(Sequential(first), SGD(learning_rate=0.01), CrossEntropy(eps=0))
    trainer.regularization(reg.MaxNorm(1., axis=1))
    x = np.full((3, 3), np.nan)
    with np.errstate(invalid="ignore"):
        trainer.train(DataLoader(ArrayDataset(x, np.array([0, 1, 1])), batch_size=3, shuffle=False))
    assert trainer.trained_steps == 0
    np.testing.assert_array_equal(first.W.data, before)


@pytest.mark.gpu
def test_max_norm_after_amp_overflow(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(2.0 ** 100)  # The scaled loss overflows float16 gradients.
    first, _ = _constrained_model()
    before = gpu.asnumpy(first.W.data).copy()
    trainer = Trainer(Sequential(first), SGD(learning_rate=0.01), CrossEntropy(eps=0))
    trainer.regularization(reg.MaxNorm(1., axis=1))
    x = np.random.default_rng(0).normal(size=(3, 3))
    trainer.train(DataLoader(ArrayDataset(x, np.array([0, 1, 1])), batch_size=3, shuffle=False), train_amp=True)
    assert trainer.trained_steps == 0
    np.testing.assert_array_equal(gpu.asnumpy(first.W.data), before)


@pytest.mark.parametrize("mode", ["override", "additive"])
def test_information_bottleneck_in_composite(lunar, mode):
    rng = np.random.default_rng(8)
    layer = Dense(2, bias=False)
    layer.initialize((3,))
    layer.regularizer = reg.L1(0.31)
    model = Sequential(layer)
    # Latent statistics are activations, not parameters.
    model.mu = lunar.Tensor(rng.normal(size=(4, 2)), requires_grad=True)
    model.logvar = lunar.Tensor(rng.normal(size=(4, 2)), requires_grad=True)
    w, mu, logvar = (to_torch(t, requires_grad=True) for t in (layer.W, model.mu, model.logvar))
    penalty = reg.CompositeRegularizer(
        [reg.L2(0.2), reg.InformationBottleneck(0.17) + reg.GroupLasso(0.1)], combine_mode=mode)
    kl = 0.085 * (mu.square() + logvar.exp() - logvar - 1).sum()
    local = 0.31 * w.abs().sum()
    if mode == "additive":
        local = local + 0.1 * w.square().sum() + 0.1 * 3 ** 0.5 * torch.linalg.vector_norm(w, dim=1).sum()
    _check(penalty(model), kl + local, (layer.W, w), (model.mu, mu), (model.logvar, logvar))
