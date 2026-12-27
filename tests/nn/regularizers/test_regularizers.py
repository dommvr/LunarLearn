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
from lunarlearn.nn.transformer import MultiHeadAttention, VisionTransformer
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


@pytest.mark.parametrize("factory,formula", _PENALTIES[:2])
@pytest.mark.parametrize("vit", [False, True], ids=["attention", "vit"])
@pytest.mark.xfail(strict=True, reason="K-922")
def test_attention_biases(lunar, factory, formula, vit):
    if vit:
        model = VisionTransformer(4, 2, 3, 8, 2, n_layers=1, ff_dim=12, use_output_head=True,
                                  bias=True, patch_bias=True, patch_norm=False, norm_position="pre")
        model(lunar.Tensor(np.random.randn(2, 3, 4, 4)))
        block = model.encoder[0]
        att = block.mhattention
        weights = [model.cls_encoding.cls_token, model.pos_encoding.P, model.patch_emb.projection.W,
                   block.norm1.W, block.norm2.W, block.feedforward.dense1.W, block.feedforward.dense2.W,
                   model.cls_head[0].W, model.cls_head[1].W]
    else:
        model = att = MultiHeadAttention(8, 2, bias=True)
        model(lunar.Tensor(np.random.randn(2, 4, 8)))
        weights = []
    weights.extend([att.Wq, att.Wk, att.Wv, att.Wo])
    biases = [p for p in model.parameters() if all(p is not w for w in weights)]
    assert len(biases) == (11 if vit else 4)
    for bias in biases:
        bias.data[...] = 0.7
    pairs = [(p, to_torch(p, requires_grad=True)) for p in weights]
    _check(factory()(model), sum(formula(w) for _, w in pairs), *pairs)
    for bias in biases:
        assert bias.grad is None or not bias.grad.any()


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


_UNIT_PENALTIES = {
    reg.GroupLasso: _group_lasso,
    reg.Orthogonal: _orthogonal,
    reg.NuclearNorm: lambda w: 0.17 * torch.linalg.matrix_norm(w, ord="nuc"),
    reg.SpectralNorm: lambda w: 0.17 * torch.linalg.matrix_norm(w, ord=2),
}


def _unit_penalty(cls):
    return cls(0.17, n_iter=32) if cls is reg.SpectralNorm else cls(0.17)


def _unit_cases():
    from lunarlearn.nn.layers import Conv1D, Conv2D, Conv2DTranspose, Conv3D

    for cls in _UNIT_PENALTIES:
        for layer, dim in [(Conv1D, 1), (Conv2D, 2), (Conv3D, 3), (Conv2DTranspose, 2)]:
            for groups in (1, 2):
                yield pytest.param(cls, layer, dim, groups)
        yield cls, Dense, 0, False
        # Both singular-value penalties are invariant under matrix transposition.
        yield pytest.param(cls, Dense, 0, True)


@pytest.mark.parametrize("cls,layer_type,dim,option", list(_unit_cases()))
@pytest.mark.parametrize("on_model", [False, True])
def test_layer_units(lunar, cls, layer_type, dim, option, on_model):
    from lunarlearn.nn.layers import Conv2DTranspose

    if dim:
        layer = layer_type(4, 2, groups=option, bias=False)
    else:
        layer = Dense(4, transpose_weight=option, bias=False)
    layer.initialize((6,) + (3,) * dim)
    values = np.random.default_rng(42).normal(size=layer.W.shape)
    values.flat[0] = 50  # Separate the leading singular value in either layout.
    layer.W.data[...] = values
    w = to_torch(values, requires_grad=True)
    if dim:
        # (G, in/group, out/group, *k) -> (G, out/group, in/group, *k)
        filters = w.transpose(1, 2) if layer_type is Conv2DTranspose else w
        matrix = filters.reshape(4, 6 // option, *([2] * dim)).flatten(1)
    else:
        matrix = w.T if option else w
    penalty = _unit_penalty(cls)
    actual = penalty(Sequential(layer)) if on_model else penalty.loss(layer.W)
    _check(actual, _UNIT_PENALTIES[cls](matrix), (layer.W, w),
           tol=1e-8 if cls is reg.SpectralNorm else 1e-11)


@pytest.mark.parametrize("kind", ["dense", "conv", "transpose"])
def test_default_max_norm_step(lunar, kind):
    from lunarlearn.nn.layers import Conv2D, Conv2DTranspose, Flatten

    rng = np.random.default_rng(42)
    if kind == "dense":
        layer = Dense(4, bias=False)
        shape, axes = (6,), (1,)
    elif kind == "conv":
        layer = Conv2D(4, 2, groups=2, bias=False)
        shape, axes = (6, 3, 3), (2, 3, 4)
    else:
        layer = Conv2DTranspose(4, 2, groups=2, bias=False)
        shape, axes = (6, 3, 3), (1, 3, 4)
    layer.initialize(shape)
    layer.W.data[...] = rng.normal(size=layer.W.shape)
    layer.W.data[0] *= 0.01
    w = to_torch(layer.W.data.copy(), requires_grad=True)
    x, y = rng.normal(size=(3, *shape)), np.array([0, 1, 2])
    trainer = Trainer(Sequential(layer, Flatten()), SGD(learning_rate=0.1), CrossEntropy(eps=0))
    trainer.regularization(reg.MaxNorm(1.5))
    trainer.train(DataLoader(ArrayDataset(x, y), batch_size=3, shuffle=False))
    assert trainer.trained_steps == 1
    if kind == "dense":
        logits = F.linear(to_torch(x), w)
    else:
        conv = F.conv2d if kind == "conv" else F.conv_transpose2d
        logits = conv(to_torch(x), w.flatten(0, 1), groups=2).flatten(1)
    grad, = torch.autograd.grad(F.cross_entropy(logits, to_torch(y)), w)
    updated = w - 0.1 * grad
    norms = torch.linalg.vector_norm(updated, dim=axes, keepdim=True)
    assert norms.min() < 1.5 < norms.max()
    assert_close_torch(layer.W.data, updated / (norms / 1.5).clamp_min(1), atol=1e-11, rtol=1e-11)


def test_max_norm_tuple(lunar):
    p = Parameter(np.random.default_rng(42).normal(size=(2, 3, 4)))
    w = to_torch(p.data.copy())
    reg.MaxNorm(2, axis=(0, 2)).project(p)
    norms = torch.linalg.vector_norm(w, dim=(0, 2), keepdim=True)
    assert_close_torch(p.data, w / (norms / 2).clamp_min(1), atol=1e-12, rtol=1e-12)


def test_local_group_vector(lunar):
    model = Module()
    model.b = Parameter(np.array([3., 4.]))
    model.b.unit_axes = ()
    model.b.regularizer = reg.GroupLasso(0.17)
    w = to_torch(model.b.data, requires_grad=True)
    _check(reg.L2()(model), _group_lasso(w[None]), (model.b, w))


def test_local_vector_unit(lunar):
    model = Module()
    model.b = Parameter(np.array([3., 4.]))
    model.b.unit_axes = ()
    model.b.regularizer = reg.MaxNorm(2)
    reg.L2()._project_model(model)
    np.testing.assert_allclose(model.b.data, [1.2, 1.6], atol=1e-12, rtol=1e-12)


@pytest.mark.gpu
def test_max_norm_switch_device(lunar, gpu):
    constraint = reg.MaxNorm(2., axis=1)
    values = np.array([[3., 4.], [0.1, 0.2]])
    cpu = Parameter(values.copy())
    constraint.project(cpu)
    lunar.use_gpu(warmup=False)
    p = Parameter(gpu.asarray(values))
    constraint.project(p)
    assert isinstance(p.data, gpu.ndarray)
    np.testing.assert_allclose(gpu.asnumpy(p.data), cpu.data, atol=1e-12, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _UNIT_PENALTIES)
def test_penalty_switch_device(lunar, gpu, cls):
    penalty = _unit_penalty(cls)
    values = np.random.default_rng(42).normal(size=(3, 5))
    values[0] *= 10
    cpu = Parameter(values.copy())
    expected = penalty.loss(cpu)
    expected.backward()
    lunar.use_gpu(warmup=False)
    p = Parameter(gpu.asarray(values))
    actual = penalty.loss(p)
    actual.backward()
    assert isinstance(p.data, gpu.ndarray)
    tol = 1e-8 if cls is reg.SpectralNorm else 1e-11
    for result, reference in [(actual.data, expected.data), (p.grad, cpu.grad)]:
        assert isinstance(result, gpu.ndarray)
        np.testing.assert_allclose(gpu.asnumpy(result), reference, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("lam", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("cls", [reg.L1, reg.L2, reg.ElasticNet, reg.GroupLasso, reg.Orthogonal,
                                 reg.NuclearNorm, reg.CompositeRegularizer])
@pytest.mark.parametrize("enabled", [False, pytest.param(True)])
def test_autocast_penalty(lunar, gpu, monkeypatch, lam, cls, enabled):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1)
    rng = np.random.default_rng(42)
    model = Module()
    values = rng.normal(scale=0.05, size=(16, 8)).astype(np.float32)
    model.W = Parameter(gpu.asarray(values))
    w = to_torch(values.astype(np.float64), requires_grad=True)
    pairs = [(model.W, w)]
    if cls is reg.CompositeRegularizer:
        model.mu, model.logvar = (lunar.Tensor(gpu.asarray(a), requires_grad=True) for a in values[:2])
        mu, logvar = (to_torch(a.astype(np.float64), requires_grad=True) for a in values[:2])
        pairs.extend([(model.mu, mu), (model.logvar, logvar)])
        penalty = reg.L2(lam) + reg.InformationBottleneck(lam)
        expected = 0.5 * (w.square().sum() + (mu.square() + logvar.exp() - logvar - 1).sum())
    else:
        penalty = cls(lam, lam) if cls is reg.ElasticNet else cls(lam)
        if cls is reg.L1:
            expected = w.abs().sum()
        elif cls is reg.L2:
            expected = 0.5 * w.square().sum()
        elif cls is reg.ElasticNet:
            expected = w.abs().sum() + 0.5 * w.square().sum()
        else:
            expected = _UNIT_PENALTIES[cls](w) / 0.17
    with amp.autocast(enabled=enabled):
        assert model.W.to_compute().dtype == (gpu.float16 if enabled else gpu.float32)
        actual = penalty(model)
        assert amp.STATE.enabled == enabled
    assert actual.dtype == gpu.float32
    # Compare in units of lambda so absolute tolerance cannot hide underflow.
    actual.backward()
    expected.backward()
    assert_close_torch(actual.data / lam, expected, rtol=2e-5, atol=2e-6)
    for param, ref in pairs:
        assert_close_torch(param.grad / lam, ref.grad, rtol=2e-5, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("lam", [1e-4, 1e-8])
def test_autocast_information_bottleneck(lunar, gpu, monkeypatch, lam):
    # Review F3.25a-C: the composite case above cannot see InformationBottleneck's own __call__.
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1)
    values = np.random.default_rng(42).normal(scale=0.05, size=(2, 8)).astype(np.float32)
    model = Module()
    model.mu, model.logvar = (lunar.Tensor(gpu.asarray(a), requires_grad=True) for a in values)
    mu, logvar = (to_torch(a.astype(np.float64), requires_grad=True) for a in values)
    with amp.autocast():
        actual = reg.InformationBottleneck(lam)(model)
        assert amp.STATE.enabled
    assert actual.dtype == gpu.float32
    actual.backward()
    expected = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum()
    expected.backward()
    # Units of lambda: a float16 product lam * KL would underflow to zero at 1e-8.
    assert_close_torch(actual.data / lam, expected, rtol=2e-5, atol=2e-6)
    for param, ref in [(model.mu, mu), (model.logvar, logvar)]:
        assert_close_torch(param.grad / lam, ref.grad, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("cls,vector", [
    pytest.param(reg.GroupLasso, True),
    pytest.param(reg.Orthogonal, True),
    (reg.NuclearNorm, True), (reg.SpectralNorm, True),
    *((cls, False) for cls in _UNIT_PENALTIES),
])
def test_unmarked_units(lunar, cls, vector):
    values = np.array([3., 4.] if vector else [[3., 4.], [0.2, -0.1]])
    p = Parameter(values)
    assert p.unit_axes is None
    w = to_torch(values, requires_grad=True)
    expected = _UNIT_PENALTIES[cls](w[None] if vector else w)
    tol = 1e-8 if cls is reg.SpectralNorm else 1e-11
    _check(_unit_penalty(cls).loss(p), expected, (p, w), tol=tol)


@pytest.mark.parametrize("vector,axis", [
    pytest.param(True, None),
    (True, 0), (False, None),
])
def test_unmarked_max_norm(lunar, vector, axis):
    values = np.array([3., 4.] if vector else [[3., 4.], [0.2, -0.1]])
    p = Parameter(values.copy())
    constraint = reg.MaxNorm(2) if axis is None else reg.MaxNorm(2, axis=axis)
    constraint.project(p)
    w = to_torch(values)
    norms = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    assert_close_torch(p.data, w / (norms / 2).clamp_min(1), atol=1e-12, rtol=1e-12)


_WEIGHT_CASES = [reg.L1, reg.L2, reg.ElasticNet, reg.Orthogonal, reg.NuclearNorm,
                 reg.SpectralNorm, reg.CompositeRegularizer]


def _weight_penalty(cls, lam):
    if cls is reg.ElasticNet:
        return cls(lam, 2 * lam)
    if cls is reg.CompositeRegularizer:
        return reg.L1(lam) + (reg.L2(2 * lam) + reg.GroupLasso(lam))
    if cls is reg.SpectralNorm:
        return cls(lam, n_iter=32)
    return cls(lam)


def _check_weight_penalty(actual, p, cls, lam, gpu):
    w = to_torch(gpu.asnumpy(p.data).astype(np.float64), requires_grad=True)
    if cls is reg.L1:
        expected = w.abs().sum()
    elif cls is reg.L2:
        expected = 0.5 * w.square().sum()
    elif cls in (reg.ElasticNet, reg.CompositeRegularizer):
        expected = w.abs().sum() + w.square().sum()
        if cls is reg.CompositeRegularizer:
            expected = expected + _group_lasso(w) / 0.17
    else:
        expected = _UNIT_PENALTIES[cls](w) / 0.17
    assert isinstance(actual.data, gpu.ndarray)
    assert actual.dtype == gpu.float32
    actual.backward()
    expected.backward()
    assert isinstance(p.grad, gpu.ndarray)
    assert p.grad.dtype == gpu.float32
    assert_close_torch(actual.data / lam, expected, rtol=2e-5, atol=2e-6)
    assert_close_torch(p.grad / lam, w.grad, rtol=2e-5, atol=2e-6)


def _gpu_dense(gpu):
    layer = Dense(3, bias=False)
    layer.initialize((4,))
    values = np.random.default_rng(42).normal(scale=0.1, size=(3, 4))
    values[0] *= 5  # Separate the leading singular value.
    layer.W.data[...] = gpu.asarray(values)
    return layer


@pytest.mark.gpu
@pytest.mark.parametrize("cls", _WEIGHT_CASES)
def test_penalty_switch_precision(lunar, gpu, cls):
    penalty = _weight_penalty(cls, 0.17)
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    layer = _gpu_dense(gpu)
    _check_weight_penalty(penalty(layer), layer.W, cls, 0.17, gpu)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [reg.L1, reg.L2, *_UNIT_PENALTIES])
def test_strength_state(lunar, gpu, cls):
    state = cls(0.17).state_dict()
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    restored = cls()
    restored.load_state_dict(state)
    assert restored.lam == 0.17
    assert restored.state_dict()["lam"] == 0.17


@pytest.fixture
def _gpu_amp(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    lunar.set_scaling_factor(1)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [*_WEIGHT_CASES, reg.GroupLasso])
@pytest.mark.parametrize("lam", [1e-4, 1e-6, 1e-8])
def test_direct_autocast_penalty(_gpu_amp, gpu, cls, lam):
    penalty = _weight_penalty(cls, lam)
    p = _gpu_dense(gpu).W
    with amp.autocast():
        assert p.to_compute().dtype == gpu.float16
        actual = penalty.loss(p)
        assert amp.STATE.enabled
    _check_weight_penalty(actual, p, cls, lam, gpu)


@pytest.mark.gpu
def test_loss_exception_restores_autocast(_gpu_amp, gpu):
    def fail(param):
        assert not amp.STATE.enabled
        raise RuntimeError("penalty failed")

    with amp.autocast():
        with pytest.raises(RuntimeError, match="penalty failed"):
            reg.GradientHook(fail).loss(_gpu_dense(gpu).W)
        assert amp.STATE.enabled


@pytest.mark.gpu
@pytest.mark.parametrize("lam", [1e-4, 1e-8])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("path", ["model", "composite", "direct"])
def test_half_latent_statistics(_gpu_amp, lunar, gpu, lam, enabled, path):
    model = _gpu_dense(gpu)
    x = lunar.Tensor(gpu.eye(4, dtype=gpu.float32))
    with amp.autocast():
        model.mu = model(x)
        model.logvar = model(-x)
    for stat in (model.mu, model.logvar):
        assert stat.dtype == gpu.float16
        stat.retain_grad()
    mu, logvar = (to_torch(gpu.asnumpy(stat.data).astype(np.float64), requires_grad=True)
                  for stat in (model.mu, model.logvar))
    expected = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum()
    penalty = reg.InformationBottleneck(lam)
    if path == "composite":
        penalty = reg.L2(lam) + penalty
        expected = expected + 0.5 * to_torch(gpu.asnumpy(model.W.data).astype(np.float64)).square().sum()
    with amp.autocast(enabled=enabled):
        actual = penalty.loss(model.mu, model.logvar) if path == "direct" else penalty(model)
        assert amp.STATE.enabled == enabled
    assert actual.dtype == gpu.float32
    assert_close_torch(actual.data / lam, expected, rtol=2e-5, atol=2e-6)
    if lam == 1e-4:
        actual.backward()
        expected.backward()
        for stat, ref in [(model.mu, mu), (model.logvar, logvar)]:
            # One half-precision rounding at the encoder output, before division by lambda.
            assert_close_torch(stat.grad.astype(gpu.float64) / lam, ref.grad, rtol=5e-4, atol=3e-4)



@pytest.mark.parametrize("kind", [reg.L1, reg.L2, reg.GroupLasso])
def test_flat_penalty_state(kind):
    state = kind(0.17).state_dict()
    assert state == {"combine_mode": "override", "lam": 0.17}
    target = kind(0.01)
    target.load_state_dict(state)
    assert target.lam == 0.17


def _combined(a, b):
    return reg.L1(a) + (reg.L2(b) + reg.GroupLasso(a))


@pytest.mark.parametrize("factory", [reg.ElasticNet, _combined])
def test_legacy_penalty_state(factory):
    target = factory(0.01, 0.02)
    target.load_state_dict({"combine_mode": "additive"})
    assert target.combine_mode == "additive"
    assert target.state_dict() == {**factory(0.01, 0.02).state_dict(), "combine_mode": "additive"}


@pytest.mark.parametrize("factory", [reg.ElasticNet, _combined])
def test_nested_penalty_state(lunar, factory):
    source = factory(0.17, 0.34)
    target = factory(0.01, 0.02)
    target.load_state_dict(source.state_dict())
    values = np.array([[1., -2., 3.], [-4., 1., 2.]])
    p = Parameter(values)
    w = to_torch(values, requires_grad=True)
    expected = 0.17 * w.abs().sum() + 0.17 * w.square().sum()
    if factory is reg.ElasticNet:
        assert (target.l1.lam, target.l2.lam) == (0.17, 0.34)
    else:
        assert [r.lam for r in target.regularizers] == [0.17, 0.34, 0.17]
        expected = expected + _group_lasso(w)
    _check(target.loss(p), expected, (p, w))


def _wrong_components():
    return (reg.L1(0.17) + reg.L2(0.34) + reg.L1(0.17)).state_dict()


def test_penalty_component_mismatch():
    target = _combined(0.01, 0.02)
    before = target.state_dict()
    with pytest.raises(ValueError, match=r"regularizers\.2"):
        target.load_state_dict(_wrong_components())
    assert target.state_dict() == before


# K-595: once K-574 detects the mismatch, validation must precede all writes.
@pytest.mark.parametrize("parameter", [True, False])
@pytest.mark.parametrize("strict", [True, False])
def test_penalty_load_is_atomic(lunar, parameter, strict):
    first, last = Dense(3), Dense(2)
    model = Sequential(first, last)
    first.initialize((4,))
    last.initialize((3,))
    owner = last.W if parameter else last
    owner.regularizer = _combined(0.01, 0.02)
    before = model.state_dict()
    state = model.state_dict()
    state["0"]["W"]["master_data"].fill(42)
    entry = state["1"]["W"] if parameter else state["1"]
    entry["regularizer"] = _wrong_components()
    path = r"1\.W\." if parameter else r"1\."
    with pytest.raises(ValueError, match=path + r"regularizer\.regularizers\.2"):
        model.load_state_dict(state, strict=strict)
    np.testing.assert_equal(model.state_dict(), before)


def test_attached_penalties_restore(lunar):
    layer = Dense(2)
    layer.initialize((3,))
    layer.regularizer = reg.ElasticNet(0.17, 0.34)
    layer.W.regularizer = _combined(0.17, 0.34)
    state = layer.state_dict()
    layer.regularizer = reg.ElasticNet(0.01, 0.02)
    layer.W.regularizer = _combined(0.01, 0.02)
    layer.load_state_dict(state)
    assert (layer.regularizer.l1.lam, layer.regularizer.l2.lam) == (0.17, 0.34)
    assert [r.lam for r in layer.W.regularizer.regularizers] == [0.17, 0.34, 0.17]
