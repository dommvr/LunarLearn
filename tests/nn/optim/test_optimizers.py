"""Optimizer updates against independent PyTorch CPU references."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.batchnorm import BatchNorm
from lunarlearn.nn.layers.conv_nd import Conv2D
from lunarlearn.nn.layers.conv_transpose_nd import Conv2DTranspose
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.groupnorm import GroupNorm
from lunarlearn.nn.layers.grucell import GRUCell
from lunarlearn.nn.layers.instancenorm import InstanceNorm
from lunarlearn.nn.layers.layernorm import LayerNorm
from lunarlearn.nn.layers.lstmcell import LSTMCell
from lunarlearn.nn.layers.rmsnorm import RMSNorm
from lunarlearn.nn.layers.rnncell import RNNCell
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import (
    AdaFactor, Muon, Shampoo, Sophia,
    AdaNorm, Adan, Lion, QHAdam, QHAdamW, Ranger, Ranger21,
    LAMB, SGD, AdaBound, AdaDelta, AdaGrad, Adam, AdamW, Nadam, RAdam, RAdamW, RMSProp, SGDMomentum,
)
from lunarlearn.nn.optim.schedulers import CosineAnnealing, OneCycleLR
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler
from tests.helpers import assert_close_torch, to_torch
from tests.helpers.optimizers import (
    AdaBoundReference, AdaNormReference, AdanReference, LAMBReference,
    LionReference, QHAdamReference, RangerReference, ShampooReference, SophiaReference,
)

_WEIGHTS = [[1.75, -0.75], [0.125, -2.5]]
_GRADIENTS = (
    [[0.35, -0.8], [0.0, 0.5]],
    [[-0.6, 0.125], [0.225, -0.25]],
    [[0.9, 0.0], [-0.75, 0.125]],
    [[0.1, -0.45], [0.3, -0.875]],
    [[-0.25, 0.65], [-0.175, 0.4]],
)
_SCALAR_GRADIENTS = (0.25, -0.7, 0.001, 0.9, -0.4)

# Lunar factories and PyTorch factories take separate kwargs because their defaults
# and parameter names differ. F3 can add new optimizer configurations here.
# SGDMomentum's EMA buffer is (1 - beta) times the PyTorch momentum buffer.
# Scale the reference LR so that this holds from the first update.
OPTIMIZER_CASES = (
    pytest.param(SGD, {}, torch.optim.SGD, {"lr": 0.01}, id="sgd"),
    pytest.param(
        SGDMomentum, {}, torch.optim.SGD,
        {"lr": 0.01 * (1 - 0.9), "momentum": 0.9}, id="momentum-default",
    ),
    pytest.param(
        SGDMomentum, {"learning_rate": 0.07, "beta": 0.6}, torch.optim.SGD,
        {"lr": 0.07 * (1 - 0.6), "momentum": 0.6}, id="momentum-custom",
    ),
    pytest.param(Adam, {}, torch.optim.Adam, {}, id="adam-default"),
    pytest.param(
        Adam, {"learning_rate": 0.07, "beta1": 0.55, "beta2": 0.85, "epsilon": 0.04},
        torch.optim.Adam, {"lr": 0.07, "betas": (0.55, 0.85), "eps": 0.04},
        id="adam-custom",
    ),
    pytest.param(AdamW, {}, torch.optim.AdamW, {}, id="adamw-default"),
    pytest.param(
        AdamW, {"learning_rate": 0.1, "weight_decay": 0.5},
        torch.optim.AdamW, {"lr": 0.1, "weight_decay": 0.5}, id="adamw-with-decay",
    ),
    pytest.param(
        AdamW, {"weight_decay": 0}, torch.optim.AdamW, {"weight_decay": 0},
        id="adamw-no-decay",
    ),
    pytest.param(
        AdamW,
        {"learning_rate": 0.07, "beta1": 0.65, "beta2": 0.8, "epsilon": 0.03, "weight_decay": 0},
        torch.optim.AdamW, {"lr": 0.07, "betas": (0.65, 0.8), "eps": 0.03, "weight_decay": 0},
        id="adamw-custom-no-decay",
    ),
)


def _parameter_pair(lunar, values):
    param = lunar.Parameter(values)
    return param, to_torch(np.asarray(values, dtype=param.data.dtype), requires_grad=True)


def _set_gradients(pairs, gradients):
    for (param, reference), values in zip(pairs, gradients, strict=True):
        if values is None:
            param.zero_grad()
            reference.grad = None
        else:
            param.master.grad = backend.xp.array(values, dtype=param.data.dtype)
            reference.grad = to_torch(values, dtype=reference.dtype)


def _step_and_compare(optimizer, reference_optimizer, pairs, gradients, *, params=None):
    _set_gradients(pairs, gradients)
    data = [param.data for param, _ in pairs]
    optimizer.step([param for param, _ in pairs] if params is None else params)
    reference_optimizer.step()
    for (param, reference), original_data, values in zip(pairs, data, gradients, strict=True):
        assert param.data is original_data
        assert_close_torch(param.data, reference)
        if values is None:
            assert param.grad is None
        else:
            expected_grad = np.asarray(values, dtype=param.data.dtype)
            backend.xp.testing.assert_array_equal(param.grad, backend.xp.asarray(expected_grad))


def _run_five_steps(lunar, factory, kwargs, torch_factory, torch_kwargs):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    reference_optimizer = torch_factory([ref for _, ref in pairs], **torch_kwargs)
    optimizer = factory(**kwargs)
    history = []
    for gradients in zip(_GRADIENTS, _SCALAR_GRADIENTS, strict=True):
        _step_and_compare(optimizer, reference_optimizer, pairs, gradients)
        for param, _ in pairs:
            assert isinstance(param.data, backend.xp.ndarray)
            assert param.data.dtype == backend.DTYPE
        history.append(tuple(to_torch(param.data) for param, _ in pairs))
    return history


@pytest.mark.parametrize("factory,kwargs,torch_factory,torch_kwargs", OPTIMIZER_CASES)
def test_optimizer_five_steps_match_torch(lunar, factory, kwargs, torch_factory, torch_kwargs):
    _run_five_steps(lunar, factory, kwargs, torch_factory, torch_kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("factory,kwargs,torch_factory,torch_kwargs", OPTIMIZER_CASES)
def test_optimizer_float32_matches_torch_and_cpu(
    lunar, device, factory, kwargs, torch_factory, torch_kwargs,
):
    backend.set_dtype("float32")
    cpu_history = _run_five_steps(lunar, factory, kwargs, torch_factory, torch_kwargs)
    if device == "gpu":
        lunar.use_gpu(warmup=False)
        backend.set_dtype("float32")
        gpu_history = _run_five_steps(lunar, factory, kwargs, torch_factory, torch_kwargs)
        for cpu_step, gpu_step in zip(cpu_history, gpu_history, strict=True):
            for cpu_weights, gpu_weights in zip(cpu_step, gpu_step, strict=True):
                assert_close_torch(gpu_weights, cpu_weights)


@pytest.mark.parametrize(
    "factory,torch_factory,kwargs",
    (
        pytest.param(Adam, torch.optim.Adam, {}, id="adam"),
        pytest.param(AdamW, torch.optim.AdamW, {"weight_decay": 0}, id="adamw"),
    ),
)
def test_adaptive_optimizer_counts_steps_for_each_parameter(lunar, factory, torch_factory, kwargs):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer = factory(learning_rate=0.1, **kwargs)
    reference = torch_factory([ref for _, ref in pairs], lr=0.1, **kwargs)
    late_gradients = (None, None, 0.25, None, -0.7)
    for gradients in zip(_GRADIENTS, late_gradients, strict=True):
        _step_and_compare(optimizer, reference, pairs, gradients)


def test_adam_skips_a_missing_gradient_after_building_momentum(lunar):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer = Adam(learning_rate=0.1)
    reference = torch.optim.Adam([ref for _, ref in pairs], lr=0.1)
    # Give both parameters momentum, then leave the second gradient absent.
    for gradients in zip(_GRADIENTS, (0.25, None, None, None, None), strict=True):
        _step_and_compare(optimizer, reference, pairs, gradients)


@pytest.mark.parametrize(
    "weight_decay,enable",
    (
        pytest.param(
            0.1, None, id="automatic",
        ),
        pytest.param(
            0.5, True, id="decay-before-update",
        ),
        pytest.param(0.5, False, id="explicitly-disabled"),
    ),
)
def test_adamw_weight_decay_matches_torch(lunar, weight_decay, enable):
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = AdamW(learning_rate=0.1, weight_decay=weight_decay)
    if enable is not None:
        optimizer.enable_weight_decay = enable
    reference = torch.optim.AdamW(
        [pair[1]], lr=0.1, weight_decay=0.0 if enable is False else weight_decay,
    )
    gradients = _GRADIENTS
    if enable is None:
        # A zero first gradient isolates automatic decay from update ordering.
        gradients = (np.zeros_like(_WEIGHTS), *_GRADIENTS[1:])
    for gradient in gradients:
        _step_and_compare(optimizer, reference, (pair,), (gradient,))


def test_sgd_parameter_weight_decay_matches_torch(lunar):
    param, ref = _parameter_pair(lunar, _WEIGHTS)
    param.weight_decay = 0.5
    optimizer = SGD(learning_rate=0.1)
    optimizer.enable_weight_decay = True
    reference = torch.optim.SGD([ref], lr=0.1, weight_decay=0.5)
    for gradient in _GRADIENTS:
        _step_and_compare(optimizer, reference, ((param, ref),), (gradient,))


@pytest.mark.parametrize("factory", [SGDMomentum, Adam], ids=["momentum", "adam"])
def test_sgd_momentum_and_adam_decay_the_old_weights(lunar, factory):
    pair = _parameter_pair(lunar, _WEIGHTS)
    param, ref = pair
    lr, weight_decay = 0.1, 0.5
    param.weight_decay = weight_decay
    optimizer = factory(learning_rate=lr)
    optimizer.enable_weight_decay = True
    if factory is SGDMomentum:
        reference = torch.optim.SGD([ref], lr=lr * (1 - 0.9), momentum=0.9)
    else:
        reference = torch.optim.AdamW([ref], lr=lr, weight_decay=weight_decay)
    for gradient in _GRADIENTS:
        if factory is SGDMomentum:
            # Decay the old weights using the actual LR before the scaled EMA update.
            with torch.no_grad():
                ref.mul_(1 - lr * weight_decay)
        _step_and_compare(optimizer, reference, (pair,), (gradient,))


def _layer_parameter(lunar, values):
    model = Module()
    layer = model.layer = BaseLayer(trainable=True)
    pair = _parameter_pair(lunar, values)
    layer.W = pair[0]
    return model, layer, pair


@pytest.mark.parametrize("owner", ["parameter", "layer"])
@pytest.mark.parametrize(
    "setting,value,expected_lr",
    (
        pytest.param("base_lr", 0.2, 0.2, id="base-lr"),
        pytest.param("lr_scale", 0.5, 0.05, id="lr-scale"),
    ),
)
def test_adamw_weight_decay_uses_effective_learning_rate(lunar, owner, setting, value, expected_lr):
    model, layer, pair = _layer_parameter(lunar, 1.75)
    setattr(pair[0] if owner == "parameter" else layer, setting, value)
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    reference = torch.optim.AdamW([pair[1]], lr=expected_lr, weight_decay=0.5)
    params = model.parameters(with_layer=True)
    for gradient in _SCALAR_GRADIENTS:
        _step_and_compare(optimizer, reference, (pair,), (gradient,), params=params)


@pytest.mark.parametrize(
    "param_settings,layer_settings,expected_lr",
    (
        pytest.param({}, {}, 0.1, id="global-default"),
        pytest.param({}, {"base_lr": 0.2}, 0.2, id="layer-base"),
        pytest.param({"base_lr": 0.3}, {"base_lr": 0.2}, 0.3, id="parameter-base"),
        pytest.param({"base_lr": 0.0}, {"base_lr": 0.2}, 0.0, id="zero-parameter-base"),
        pytest.param({}, {"base_lr": 0.2, "lr_scale": 0.5}, 0.1, id="layer-scale"),
        pytest.param({"lr_scale": 0.25}, {"base_lr": 0.2}, 0.05, id="parameter-scale"),
        pytest.param(
            {"lr_scale": 0.25}, {"base_lr": 0.2, "lr_scale": 0.5}, 0.05,
            id="parameter-scale-overrides-layer",
        ),
    ),
)
def test_sgd_learning_rate_priority(lunar, param_settings, layer_settings, expected_lr):
    model, layer, pair = _layer_parameter(lunar, -0.6)
    for name, value in param_settings.items():
        setattr(pair[0], name, value)
    for name, value in layer_settings.items():
        setattr(layer, name, value)
    optimizer = SGD(learning_rate=0.1)
    reference = torch.optim.SGD([pair[1]], lr=expected_lr)
    for gradient in _SCALAR_GRADIENTS:
        _step_and_compare(
            optimizer, reference, (pair,), (gradient,), params=model.parameters(with_layer=True),
        )


@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_sgd_lr_scale_does_not_change_the_global_rate(lunar, owner):
    model, layer, scaled = _layer_parameter(lunar, 1.25)
    unscaled = _parameter_pair(lunar, -0.75)
    model.unscaled = unscaled[0]
    owner = scaled[0] if owner == "parameter" else layer
    owner.lr_scale = 0.5
    params = model.parameters(with_layer=True)
    optimizer = SGD(learning_rate=0.1)
    reference = torch.optim.SGD([{"params": [scaled[1]], "lr": 0.05}, {"params": [unscaled[1]]}], lr=0.1)
    for _ in range(5):
        previous = float(scaled[0].data)
        _step_and_compare(optimizer, reference, (scaled, unscaled), (1.0, 1.0), params=params)
        assert float(scaled[0].data) == pytest.approx(previous - 0.05)
        assert float(optimizer.learning_rate) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "param_settings,layer_settings,expected_decay",
    (
        pytest.param({}, {}, 0.5, id="optimizer-default"),
        pytest.param({}, {"weight_decay": 0.4}, 0.4, id="layer-decay"),
        pytest.param({"weight_decay": 0.3}, {"weight_decay": 0.4}, 0.3, id="parameter-decay"),
        pytest.param({"weight_decay_scale": 0.25}, {"weight_decay": 0.4}, 0.1, id="parameter-scale"),
        pytest.param(
            {"weight_decay": 0.4}, {"weight_decay_scale": 0.5}, 0.2, id="layer-scale",
        ),
        pytest.param(
            {"weight_decay": 0.4, "weight_decay_scale": 0.25},
            {"weight_decay_scale": 0.5}, 0.05, id="combined-scales",
        ),
    ),
)
def test_adamw_weight_decay_priority_and_scales(lunar, param_settings, layer_settings, expected_decay):
    model, layer, pair = _layer_parameter(lunar, 1.75)
    for name, value in param_settings.items():
        setattr(pair[0], name, value)
    for name, value in layer_settings.items():
        setattr(layer, name, value)
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer.enable_weight_decay = True
    reference = torch.optim.AdamW([pair[1]], lr=0.1, weight_decay=expected_decay)
    for _ in range(5):
        _step_and_compare(
            optimizer, reference, (pair,), (0.0,), params=model.parameters(with_layer=True),
        )


@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_adamw_decay_scale_does_not_change_the_optimizer_default(lunar, owner):
    model, layer, scaled = _layer_parameter(lunar, 1.75)
    unscaled = _parameter_pair(lunar, -2.5)
    model.unscaled = unscaled[0]
    settings = scaled[0] if owner == "parameter" else layer
    settings.weight_decay_scale = 0.5
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer.enable_weight_decay = True
    reference = torch.optim.AdamW(
        [{"params": [scaled[1]], "weight_decay": 0.25}, {"params": [unscaled[1]]}],
        lr=0.1, weight_decay=0.5,
    )
    params = model.parameters(with_layer=True)
    for _ in range(5):
        _step_and_compare(optimizer, reference, (scaled, unscaled), (0.0, 0.0), params=params)
        assert float(optimizer.weight_decay) == pytest.approx(0.5)


@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_adamw_decay_exemption_keeps_the_gradient_update(lunar, owner):
    model, layer, pair = _layer_parameter(lunar, 1.75)
    settings = pair[0] if owner == "parameter" else layer
    settings.decay_exempt = True
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer.enable_weight_decay = True
    reference = torch.optim.AdamW([pair[1]], lr=0.1, weight_decay=0.0)
    for gradient in _SCALAR_GRADIENTS:
        _step_and_compare(
            optimizer, reference, (pair,), (gradient,), params=model.parameters(with_layer=True),
        )


def test_adamw_explicit_zero_decay_overrides_layer_and_optimizer(lunar):
    model, layer, pair = _layer_parameter(lunar, 1.75)
    layer.weight_decay = 0.4
    pair[0].weight_decay = 0.0
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer.enable_weight_decay = True
    reference = torch.optim.AdamW([pair[1]], lr=0.1, weight_decay=0.0)
    for gradient in _SCALAR_GRADIENTS:
        _step_and_compare(
            optimizer, reference, (pair,), (gradient,), params=model.parameters(with_layer=True),
        )


@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_frozen_parameters_skip_both_the_update_and_weight_decay(lunar, owner):
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    param, reference = pair
    owner = param if owner == "parameter" else layer
    owner.frozen = True
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer.enable_weight_decay = True
    params = model.parameters(with_layer=True)
    data = param.data
    for gradient in _GRADIENTS:
        _set_gradients((pair,), (gradient,))
        optimizer.step(params)
        assert param.data is data
        assert_close_torch(param.data, reference)
        np.testing.assert_array_equal(param.grad, gradient)


@pytest.mark.parametrize("factory,kwargs,torch_factory,torch_kwargs", OPTIMIZER_CASES)
def test_optimizer_delegates_to_parameter_and_layer_optimizers(
    lunar, factory, kwargs, torch_factory, torch_kwargs,
):
    model, layer, parameter_pair = _layer_parameter(lunar, _WEIGHTS)
    layer_pair = _parameter_pair(lunar, 1.75)
    global_pair = _parameter_pair(lunar, -0.6)
    layer.b, model.offset = layer_pair[0], global_pair[0]
    parameter_pair[0].optimizer = SGDMomentum(learning_rate=0.2, beta=0.6)
    layer.optimizer = Adam(learning_rate=0.15)
    optimizer = factory(**kwargs)
    references = (
        torch.optim.SGD([parameter_pair[1]], lr=0.2 * (1 - 0.6), momentum=0.6),
        torch.optim.Adam([layer_pair[1]], lr=0.15),
        torch_factory([global_pair[1]], **torch_kwargs),
    )
    pairs = parameter_pair, layer_pair, global_pair
    params = model.parameters(with_layer=True)
    for gradient, scalar_gradient in zip(_GRADIENTS, _SCALAR_GRADIENTS, strict=True):
        _set_gradients(pairs, (gradient, scalar_gradient, -scalar_gradient))
        optimizer.step(params)
        for (param, ref), reference_optimizer in zip(pairs, references, strict=True):
            reference_optimizer.step()
            assert_close_torch(param.data, ref)


@pytest.mark.parametrize("factory", [SGD, SGDMomentum, Adam, AdamW])
@pytest.mark.parametrize("owner", ["parameter", "layer"])
@pytest.mark.parametrize(
    "param_settings,layer_settings,expected_lr,expected_decay",
    (
        pytest.param({}, {}, 0.1, 0.5, id="custom-optimizer-defaults"),
        pytest.param(
            {}, {"decay_exempt": True}, 0.1, 0.0, id="layer-decay-exempt",
        ),
        pytest.param(
            {}, {"weight_decay": 0.4}, 0.1, 0.4, id="layer-decay",
        ),
        pytest.param(
            {}, {"weight_decay_scale": 0.5}, 0.1, 0.25, id="layer-decay-scale",
        ),
        pytest.param(
            {}, {"lr_scale": 0.5}, 0.05, 0.5, id="layer-lr-scale",
        ),
        pytest.param(
            {}, {"base_lr": 0.2}, 0.2, 0.5, id="layer-base-lr",
        ),
        pytest.param(
            {"base_lr": 0.3, "weight_decay": 0.25}, {"base_lr": 0.2, "weight_decay": 0.4},
            0.3, 0.25, id="parameter-overrides-layer",
        ),
        # A zero reference LR keeps the weights fixed while both receive gradients.
        pytest.param({}, {"frozen": True}, 0.0, 0.5, id="layer-frozen"),
    ),
)
def test_optimizer_preserves_layer_settings_when_delegating(
    lunar, factory, owner, param_settings, layer_settings, expected_lr, expected_decay,
):
    _check_delegation(lunar, factory, owner, param_settings, layer_settings, expected_lr, expected_decay)


def _check_delegation(lunar, factory, owner, param_settings, layer_settings, expected_lr, expected_decay):
    model, layer, pair = _layer_parameter(lunar, 1.75)
    param, ref = pair
    for name, value in param_settings.items():
        setattr(param, name, value)
    for name, value in layer_settings.items():
        setattr(layer, name, value)
    optimizer_owner = param if owner == "parameter" else layer
    optimizer_owner.optimizer = AdamW(learning_rate=0.1, weight_decay=0.5)
    optimizer = factory(learning_rate=0.07)
    reference = torch.optim.AdamW([ref], lr=expected_lr, weight_decay=expected_decay)
    params = model.parameters(with_layer=True)
    for gradient in _SCALAR_GRADIENTS:
        _step_and_compare(optimizer, reference, (pair,), (gradient,), params=params)


@pytest.mark.parametrize(
    "with_layer",
    (
        pytest.param(
            False, id="parameters",
        ),
        pytest.param(
            True, id="parameters-with-layer",
        ),
    ),
)
def test_optimizer_zero_grad_clears_backward_gradients(lunar, with_layer):
    model, _, pair = _layer_parameter(lunar, _WEIGHTS)
    param, reference = pair
    model.offset, ref_offset = _parameter_pair(lunar, -0.6)
    (param.to_compute().sum() * 2 - model.offset.to_compute()).backward()
    (reference.sum() * 2 - ref_offset).backward()
    assert_close_torch(param.grad, reference.grad)
    assert_close_torch(model.offset.grad, ref_offset.grad)

    SGD().zero_grad(model.parameters(with_layer=with_layer))
    torch.optim.SGD([reference, ref_offset], lr=0.01).zero_grad(set_to_none=True)
    assert param.grad is reference.grad is None
    assert model.offset.grad is ref_offset.grad is None


@pytest.mark.parametrize("clear,tracking,frozen", [
    pytest.param(clear, tracking, frozen)
    for clear in ("module", "optimizer", "with_layer")
    for tracking, frozen in ((True, True), (False, True), (False, False))
])
def test_zero_grad_after_freeze(lunar, clear, tracking, frozen):
    model, layer, (weight, _) = _layer_parameter(lunar, _WEIGHTS)
    model.offset = lunar.Parameter(-0.6)
    (weight.to_compute().sum() + model.offset.to_compute()).backward()
    assert weight.grad is not None and model.offset.grad is not None
    weight.requires_grad = tracking
    if frozen:
        layer.freeze()
    assert weight.frozen is frozen and not model.offset.frozen
    if clear == "module":
        model.zero_grad()
    else:
        SGD().zero_grad(model.parameters(with_layer=clear == "with_layer"))
    assert weight.grad is model.offset.grad is None
    layer.unfreeze()
    assert not weight.frozen and weight.requires_grad is tracking


# F3.20 uses the same factory columns as OPTIMIZER_CASES. A wider epsilon
# makes its placement visible even in float32.
_BETAS = (0.65, 0.9)
_CUSTOM = dict(learning_rate=0.07, beta1=0.65, beta2=0.9, epsilon=0.03)
_TORCH_CUSTOM = dict(lr=0.07, betas=_BETAS, eps=0.03)
_DEFAULTS = {
    AdaGrad: (torch.optim.Adagrad, dict(lr=0.001, eps=1e-8)),
    AdaDelta: (torch.optim.Adadelta, dict(rho=0.95, eps=1e-8)),
    RMSProp: (torch.optim.RMSprop, dict(lr=0.001, alpha=0.9)),
    LAMB: (LAMBReference, dict(lr=0.001)),
    AdaBound: (AdaBoundReference, dict(lr=0.001)),
    Nadam: (torch.optim.NAdam, dict(lr=0.001, momentum_decay=0.004)),
    RAdam: (torch.optim.RAdam, {}),
    RAdamW: (torch.optim.RAdam, dict(decoupled_weight_decay=True, weight_decay=0.01)),
}


_RANGER21 = dict(weight_decay=0.01, use_gc=True, use_norm_loss=True, clip_value=1., ema_decay=0.999)
_EXTRA = {
    Adan: (AdanReference, dict(lr=0.001)),
    QHAdam: (QHAdamReference, dict(lr=0.001)),
    QHAdamW: (QHAdamReference, dict(lr=0.001, betas=(0.95, 0.999), weight_decay=0.01)),
    Lion: (LionReference, dict(lr=0.01)),
    AdaNorm: (AdaNormReference, dict(lr=0.001)),
    Ranger: (RangerReference, dict(lr=0.001)),
    Ranger21: (RangerReference, dict(lr=0.001, **_RANGER21)),
}
_DECAY_ARG = (RMSProp, RAdamW, Adan, QHAdamW, Ranger21)
_DEFAULTS.update(_EXTRA)


def _default_rows():
    return [
        pytest.param(factory, {}, reference, options, id=factory.__name__.lower())
        for factory, (reference, options) in _DEFAULTS.items()
    ]


# At beta2=0.999, rho_5 is 4.996 and rho_6 is 5.994.
_ADAPTIVE_CASES = _default_rows()
_CUSTOM_CASES = [
    pytest.param(Adan, dict(**_CUSTOM, beta3=0.8, weight_decay=0.2), AdanReference,
                 dict(lr=0.07, betas=(*_BETAS, 0.8), eps=0.03, weight_decay=0.2), id="adan-custom"),
    pytest.param(Lion, dict(learning_rate=0.07, beta1=0.65, beta2=0.9), LionReference,
                 dict(lr=0.07, betas=_BETAS), id="lion-custom"),
    pytest.param(AdaNorm, dict(**_CUSTOM, rms_beta=0.4, bias_correction=False), AdaNormReference,
                 dict(**_TORCH_CUSTOM, gamma=0.4, bias_correction=False), id="adanorm-custom"),
    pytest.param(Ranger, dict(**_CUSTOM, k=3, alpha=0.25), RangerReference,
                 dict(**_TORCH_CUSTOM, k=3, alpha=0.25), id="ranger-custom"),
    pytest.param(Ranger21, dict(**_CUSTOM, k=3, alpha=0.25, use_radam=False, use_gc=False,
                                use_norm_loss=False, clip_norm=0.3, clip_value=0.4, ema_decay=0.8),
                 RangerReference, dict(**_TORCH_CUSTOM, k=3, alpha=0.25, use_radam=False,
                                       weight_decay=0.01, clip_norm=0.3, clip_value=0.4, ema_decay=0.8),
                 id="ranger21-custom"),
    *[
        pytest.param(factory, dict(**_CUSTOM, nu1=0.4, nu2=0.6), QHAdamReference,
                     dict(**_TORCH_CUSTOM, nus=(0.4, 0.6), weight_decay=wd), id=f"{factory.__name__}-custom")
        for factory, wd in [(QHAdam, 0), (QHAdamW, 0.01)]
    ],
    pytest.param(
        AdaGrad, dict(learning_rate=0.07, epsilon=0.03), torch.optim.Adagrad,
        dict(lr=0.07, eps=0.03), id="adagrad-custom",
    ),
    pytest.param(
        AdaDelta, dict(learning_rate=0.07, rho=0.75, epsilon=0.03), torch.optim.Adadelta,
        dict(lr=0.07, rho=0.75, eps=0.03), id="adadelta-custom",
    ),
    pytest.param(
        RMSProp, dict(learning_rate=0.07, beta=0.75, epsilon=0.03), torch.optim.RMSprop,
        dict(lr=0.07, alpha=0.75, eps=0.03), id="rmsprop-custom",
    ),
    pytest.param(LAMB, _CUSTOM, LAMBReference, _TORCH_CUSTOM, id="lamb-custom"),
    # First gradient includes coordinates below, inside and above the bounds.
    pytest.param(
        AdaBound, dict(**_CUSTOM, final_lr=0.31, gamma=3.0), AdaBoundReference,
        dict(**_TORCH_CUSTOM, final_lr=0.31, gamma=3.0), id="adabound-custom",
    ),
    pytest.param(
        Nadam, _CUSTOM, torch.optim.NAdam, dict(**_TORCH_CUSTOM, momentum_decay=0.004),
        id="nadam-custom",
    ),
    pytest.param(
        RAdam, _CUSTOM, torch.optim.RAdam, _TORCH_CUSTOM, id="radam-custom",
    ),
    pytest.param(
        RAdamW, dict(weight_decay=0), torch.optim.RAdam,
        dict(decoupled_weight_decay=True, weight_decay=0), id="radamw-no-decay",
    ),
    pytest.param(
        RAdamW, dict(**_CUSTOM, weight_decay=0.25), torch.optim.RAdam,
        dict(**_TORCH_CUSTOM, decoupled_weight_decay=True, weight_decay=0.25), id="radamw-custom",
    ),
]
_STRUCTURED = (AdaFactor, Sophia, Shampoo, Muon)
# K-222 masks K-381. For alternating gradients also check K-288 after
# correcting the moment schedule and the Shampoo roots (K-382).
_STRUCTURED_CASES = [
    pytest.param(AdaFactor, {}, torch.optim.Adafactor, dict(lr=0.001), id="AdaFactor"),
    pytest.param(Sophia, dict(learning_rate=0.1, beta1=0.7, beta2=0.8, rho=2., epsilon=0.03),
                 SophiaReference, dict(lr=0.1, betas=(0.7, 0.8), rho=2., eps=0.03), id="Sophia"),
    pytest.param(Sophia, dict(mode="h"), SophiaReference, dict(lr=0.001, mode="H"), id="Sophia-H"),
    pytest.param(Shampoo, dict(learning_rate=0.1, update_freq=1, graft="sgd", epsilon=0.02),
                 ShampooReference, dict(lr=0.1, eps=0.02), id="Shampoo"),
    pytest.param(Shampoo, dict(learning_rate=0.1, update_freq=2, beta=0.7, beta2=0.8, epsilon=0.01),
                 ShampooReference, dict(lr=0.1, freq=2, graft="adam", betas=(0.7, 0.8), eps=0.01),
                 id="Shampoo-adam"),
]
_COLUMNS = "factory,kwargs,torch_factory,torch_kwargs"
_SIX_GRADS = (*_GRADIENTS, [[0.55, -0.2], [0.35, -0.6]])


def _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, *, steps, alternate=False):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, [0.125, -0.5]))
    optimizer = factory(**kwargs)
    reference = torch_factory([ref for _, ref in pairs], **torch_kwargs)
    history = []
    for i, matrix in enumerate(_SIX_GRADS[:steps]):
        vector = matrix[1]
        if alternate:
            # Tiny unequal coordinates keep LAMB's second-moment correction
            # visible after normalization. Stop the other parameter before rho_5.
            if factory is LAMB:
                vector = np.array(vector) * 1e-6
            if i % 2 == 0:
                vector = None
            if i >= 4:
                matrix = None
        _step_and_compare(optimizer, reference, pairs, (matrix, vector))
        for param, _ in pairs:
            assert isinstance(param.data, backend.xp.ndarray)
            assert param.data.dtype == backend.DTYPE
        history.append(tuple(to_torch(param.data) for param, _ in pairs))
    return history


@pytest.mark.parametrize(_COLUMNS, _ADAPTIVE_CASES + _CUSTOM_CASES + _STRUCTURED_CASES)
def test_adaptive_six_steps(lunar, factory, kwargs, torch_factory, torch_kwargs):
    _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=6)


@pytest.mark.parametrize(_COLUMNS, _default_rows() + _STRUCTURED_CASES)
def test_adaptive_alternating_gradient(lunar, factory, kwargs, torch_factory, torch_kwargs):
    _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=6, alternate=True)


@pytest.mark.gpu
@pytest.mark.parametrize(_COLUMNS, _ADAPTIVE_CASES + _CUSTOM_CASES + _STRUCTURED_CASES)
def test_adaptive_float32_matches_torch_and_cpu(lunar, factory, kwargs, torch_factory, torch_kwargs):
    # Exercise CuPy even when a known formula error also affects the CPU path.
    lunar.use_gpu(warmup=False)
    backend.set_dtype("float32")
    gpu = _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=5)
    lunar.use_cpu()
    backend.set_dtype("float32")
    cpu = _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=5)
    for gpu_step, cpu_step in zip(gpu, cpu, strict=True):
        for actual, expected in zip(gpu_step, cpu_step, strict=True):
            assert_close_torch(actual, expected)


_FREEZE_CASES = [
    *OPTIMIZER_CASES, *_ADAPTIVE_CASES, *_CUSTOM_CASES, *_STRUCTURED_CASES,
    pytest.param(Muon, dict(learning_rate=0.1, weight_decay=0.3), None, None, id="Muon"),
]


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(_COLUMNS, _FREEZE_CASES)
def test_random_freeze_schedule(lunar, device, factory, kwargs, torch_factory, torch_kwargs):
    # D-126: a frozen weight still has a gradient, but the optimizer treats it
    # like a PyTorch weight with requires_grad=False. Its step count and moments
    # stay, and decay skips it. A second optimizer that never sees frozen
    # weights is an oracle for Muon, which has no float64 PyTorch reference.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
        backend.set_dtype("float32")
    rng = np.random.default_rng(126)
    values = [rng.normal(size=(3, 2)), rng.normal(size=2)]

    def build():
        model = Module()
        model.layers = [BaseLayer(trainable=True) for _ in values]
        pairs = []
        for layer, value in zip(model.layers, values, strict=True):
            layer.W = lunar.Parameter(value)
            pairs.append((layer.W, to_torch(layer.W.data, requires_grad=True)))
        return model, pairs

    model, pairs = build()
    unseen, unseen_pairs = build()
    optimizer, active_only = factory(**kwargs), factory(**kwargs)
    reference = None if torch_factory is None else torch_factory([ref for _, ref in pairs], **torch_kwargs)
    for _ in range(7):
        frozen = rng.random(2) < 0.5
        owners = [layer if rng.random() < 0.5 else layer.W for layer in model.layers]
        grads = [rng.normal(size=value.shape) for value in values]
        for owner, layer, flag in zip(owners, model.layers, frozen, strict=True):
            layer.frozen = layer.W.frozen = False
            owner.frozen = bool(flag)
        for (param, ref), (twin, _), grad, flag in zip(pairs, unseen_pairs, grads, frozen, strict=True):
            param.master.grad = backend.xp.asarray(grad, dtype=backend.DTYPE)
            twin.master.grad = backend.xp.asarray(grad, dtype=backend.DTYPE)
            ref.grad = None if flag else to_torch(grad, dtype=ref.dtype)
        before = [param.data.copy() for param, _ in pairs]
        optimizer.step(model.parameters(with_layer=True))
        active_only.step([
            desc for desc, flag in zip(unseen.parameters(with_layer=True), frozen, strict=True) if not flag
        ])
        if reference is not None:
            reference.step()
        for (param, ref), (twin, _), old, flag in zip(pairs, unseen_pairs, before, frozen, strict=True):
            if flag:
                backend.xp.testing.assert_array_equal(param.data, old)
            backend.xp.testing.assert_array_equal(param.data, twin.data)
            if reference is not None:
                assert_close_torch(param.data, ref)
            state = getattr(optimizer, "state", {}).get(param, {})
            expected = getattr(active_only, "state", {}).get(twin, {})
            assert state.keys() == expected.keys()
            for key, value in state.items():
                if backend.is_array(value):
                    backend.xp.testing.assert_array_equal(value, expected[key])
                elif isinstance(value, (int, float)):
                    assert value == expected[key]
        optimizer.zero_grad(model.parameters(with_layer=True))
        assert all(param.grad is None for param, _ in pairs)


@pytest.mark.parametrize("factory,enabled", [
    pytest.param(factory, enabled)
    for factory in (*_DEFAULTS, *_STRUCTURED)
    for enabled in (True, False)
])
def test_adaptive_zero_gradient_decay(lunar, factory, enabled):
    # For AdaFactor, K-222 also masks the zero denominator in K-542.
    param, ref = _parameter_pair(lunar, _WEIGHTS)
    if factory in (*_DECAY_ARG, Muon):
        options = dict(use_norm_loss=False) if factory is Ranger21 else {}
        optimizer = factory(learning_rate=0.1, weight_decay=0.5, **options)
        if not enabled:
            optimizer.enable_weight_decay = False
    else:
        param.weight_decay = 0.5
        optimizer = factory(learning_rate=0.1)
        optimizer.enable_weight_decay = enabled
    param.master.grad = np.zeros_like(param.data)
    optimizer.step([param])
    # For LAMB the ratio cancels positive wd when the gradient is zero.
    factor = 0.9 if factory is LAMB else 0.95
    assert_close_torch(param.data, ref * (factor if enabled else 1.0))


@pytest.mark.parametrize("factory", list(_DEFAULTS))
def test_adaptive_decay_uses_old_weights(lunar, factory):
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    param, ref = pair
    layer.weight_decay = 0.5
    options = {"weight_decay": 0.2} if factory in _DECAY_ARG else {}
    if factory is Ranger21:
        options["use_norm_loss"] = False
        torch_kwargs = dict(torch_kwargs, use_norm_loss=False)
    optimizer = factory(learning_rate=0.1, **options)
    optimizer.enable_weight_decay = True
    options = dict(torch_kwargs, lr=0.1)
    if factory in (RAdamW, QHAdamW, Ranger21):
        options["weight_decay"] = 0
    if factory is LAMB:
        options["weight_decay"] = 0.5
    reference = torch_factory([ref], **options)
    _set_gradients((pair,), (_GRADIENTS[0],))
    optimizer.step(model.parameters(with_layer=True))
    old = ref.detach().clone()
    reference.step()
    # LAMB's trust ratio also uses the original weight norm.
    assert_close_torch(param.data, ref if factory is LAMB else ref - 0.1 * 0.5 * old)


@pytest.mark.parametrize("setting,value,expected_lr,expected_decay", [
    ("decay_exempt", True, 0.1, 0.0),
    ("weight_decay", 0.4, 0.1, 0.4),
])
def test_rmsprop_respects_layer_decay(lunar, setting, value, expected_lr, expected_decay):
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    setattr(layer, setting, value)
    optimizer = RMSProp(learning_rate=0.1, weight_decay=0.5)
    _set_gradients((pair,), (np.zeros_like(_WEIGHTS),))
    optimizer.step(model.parameters(with_layer=True))
    assert_close_torch(pair[0].data, pair[1] * (1 - expected_lr * expected_decay))


@pytest.mark.parametrize("factory", [
    *_DEFAULTS,
    *(pytest.param(cls) for cls in _STRUCTURED),
])
@pytest.mark.parametrize("owner", ["parameter", "layer"])
@pytest.mark.parametrize("settings,lr,decay", [
    pytest.param({"decay_exempt": True}, 0.1, 0.0, id="exempt"),
    pytest.param({"weight_decay": 0.4}, 0.1, 0.4, id="decay"),
    pytest.param({"lr_scale": 0.5}, 0.05, 0.5, id="scale"),
])
def test_adaptive_delegation(lunar, factory, owner, settings, lr, decay):
    _check_delegation(lunar, factory, owner, {}, settings, lr, decay)


def test_radam_epsilon_before_second_moment_correction(lunar):
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = RAdam(**_CUSTOM)
    reference = torch.optim.RAdam([pair[1]], **_TORCH_CUSTOM)
    # Zero updates isolate epsilon at step six from the rho threshold at five.
    for grad in [np.zeros_like(_WEIGHTS)] * 5 + [_GRADIENTS[0]]:
        _step_and_compare(optimizer, reference, (pair,), (grad,))


def test_lamb_zero_weight_norm_uses_unit_ratio(lunar):
    pair = _parameter_pair(lunar, [0.0])
    optimizer = LAMB(**_CUSTOM)
    reference = LAMBReference([pair[1]], **_TORCH_CUSTOM)
    _step_and_compare(optimizer, reference, (pair,), ([0.2],))


def test_nadam_custom_momentum_decay(lunar):
    # F3.20N exposes the exponent in mu_t = beta1 * (1 - 0.5 * 0.96**(t * decay)).
    _adaptive_history(
        lunar, Nadam, dict(**_CUSTOM, momentum_decay=0.2),
        torch.optim.NAdam, dict(**_TORCH_CUSTOM, momentum_decay=0.2), steps=6,
    )


# Without delegation each class must still read the layer's LR settings itself.
@pytest.mark.parametrize("factory", list(_DEFAULTS))
@pytest.mark.parametrize("settings,lr", [
    pytest.param({"lr_scale": 0.5}, 0.05, id="scale"),
    pytest.param({"base_lr": 0.2}, 0.2, id="base"),
])
def test_adaptive_layer_learning_rate(lunar, factory, settings, lr):
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    for name, value in settings.items():
        setattr(layer, name, value)
    optimizer = factory(learning_rate=0.1)
    reference = torch_factory([pair[1]], **dict(torch_kwargs, lr=lr))
    params = model.parameters(with_layer=True)
    for gradient in _SIX_GRADS:
        _step_and_compare(optimizer, reference, (pair,), (gradient,), params=params)


# Frozen steps change neither the weights nor the state, so the later updates
# match a reference that starts at the first unfrozen step.
@pytest.mark.parametrize("factory", list(_DEFAULTS))
@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_adaptive_frozen_steps_leave_no_state(lunar, factory, owner):
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    param, ref = pair
    holder = param if owner == "parameter" else layer
    layer.weight_decay = 0.5
    options = dict(use_norm_loss=False) if factory is Ranger21 else {}
    optimizer = factory(learning_rate=0.1, **options)
    optimizer.enable_weight_decay = True
    options = dict(torch_kwargs, lr=0.1, **options)
    if factory in (RAdamW, QHAdamW, Ranger21):
        options["weight_decay"] = 0
    if factory is LAMB:
        options["weight_decay"] = 0.5
    reference = torch_factory([ref], **options)
    params = model.parameters(with_layer=True)
    data = param.data
    holder.frozen = True
    for gradient in _SIX_GRADS[:2]:
        _set_gradients((pair,), (gradient,))
        optimizer.step(params)
        assert param.data is data
        assert_close_torch(param.data, ref)
    holder.frozen = False
    for gradient in _SIX_GRADS[2:]:
        _set_gradients((pair,), (gradient,))
        old = ref.detach().clone()
        optimizer.step(params)
        reference.step()
        if factory is not LAMB:
            # D-063: decay the old weights by lr * wd next to the update.
            with torch.no_grad():
                ref.sub_(0.1 * 0.5 * old)
        assert param.data is data
        assert_close_torch(param.data, ref)


@pytest.mark.parametrize("factory", [QHAdam, QHAdamW])
def test_qhadam_unit_nus_match_adam(lunar, factory):
    options = dict(weight_decay=0) if factory is QHAdamW else {}
    _adaptive_history(lunar, factory, dict(**_CUSTOM, **options, nu1=1., nu2=1.),
                      torch.optim.Adam, _TORCH_CUSTOM, steps=6)


def test_adan_first_difference_is_zero(lunar):
    param, _ = _parameter_pair(lunar, _WEIGHTS)
    optimizer = Adan()
    param.master.grad = np.array(_GRADIENTS[0])
    optimizer.step([param])
    assert_close_torch(optimizer.state[param]["d"], torch.zeros_like(to_torch(param.data)))


def test_adan_second_moment_uses_extrapolated_gradient(lunar):
    # Starting at zero isolates the beta2 convention from initialization.
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = Adan()
    reference = AdanReference([pair[1]], lr=0.001)
    for grad in [np.zeros_like(_WEIGHTS), *_GRADIENTS]:
        _step_and_compare(optimizer, reference, (pair,), (grad,))


def test_lion_stores_beta2_momentum(lunar):
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = Lion()
    reference = LionReference([pair[1]], lr=0.01)
    _step_and_compare(optimizer, reference, (pair,), (_GRADIENTS[0],))
    assert_close_torch(optimizer.state[pair[0]]["m"], reference.momentum[pair[1]])


@pytest.mark.parametrize("use_plus", [False, True])
def test_adanorm_small_gradient_after_large_gradient(lunar, use_plus):
    # A unit first norm isolates the boost on the subsequent small sample.
    pair = _parameter_pair(lunar, [1.])
    optimizer = AdaNorm(use_plus=use_plus, rms_beta=0.5, epsilon=0.)
    reference = AdaNormReference([pair[1]], lr=0.001, gamma=0.5, eps=0.)
    for grad in [[1.], [0.01], [0.2]]:
        _step_and_compare(optimizer, reference, (pair,), (grad,))


@pytest.mark.parametrize("factory", [Ranger, Ranger21])
def test_ranger_lookahead_and_ema(lunar, factory):
    # k=2 gives two synchronizations before the first rectification.
    pair = _parameter_pair(lunar, _WEIGHTS)
    param, ref = pair
    options = {}
    if factory is Ranger21:
        options = dict(use_gc=False, use_clip=False, use_norm_loss=False, use_radam=False,
                       weight_decay=0, ema_decay=0.7)
    optimizer = factory(k=2, alpha=0.3, **options)
    reference = RangerReference([ref], lr=0.001, k=2, alpha=0.3, use_radam=factory is Ranger, ema_decay=0.7)
    for step, grad in enumerate(_GRADIENTS[:4], 1):
        _set_gradients((pair,), (grad,))
        optimizer.step([param])
        reference.step()
        if step % 2 == 0:
            assert_close_torch(optimizer.state[param]["slow"], reference.slow[ref])
            assert_close_torch(param.data, reference.slow[ref])
        assert_close_torch(param.data, ref)
        if factory is Ranger21:
            assert_close_torch(optimizer.state[param]["ema"], reference.ema[ref])


@pytest.mark.parametrize("enabled", [False, True])
def test_ranger21_swap_ema_twice(lunar, enabled):
    pair = _parameter_pair(lunar, _WEIGHTS)
    param, ref = pair
    optimizer = Ranger21(use_ema=enabled, use_radam=False, use_norm_loss=False)
    reference = RangerReference([ref], lr=0.001, use_radam=False,
                                **dict(_RANGER21, use_norm_loss=False))
    _step_and_compare(optimizer, reference, (pair,), (_GRADIENTS[0],))
    optimizer.swap_weights_with_ema([param])
    assert_close_torch(param.data, reference.ema[ref] if enabled else ref)
    optimizer.swap_weights_with_ema([param])
    assert_close_torch(param.data, ref)


@pytest.mark.parametrize("factory,warmup", [
    pytest.param(Ranger, 0),
    pytest.param(Ranger21, 0),
    pytest.param(Ranger, 4),
    pytest.param(Ranger21, 4),
    pytest.param(Ranger, 5),
    pytest.param(Ranger21, 5),
])
def test_ranger_radam_core(lunar, factory, warmup):
    # A single nonzero gradient at t=1, 5 or 6 isolates each branch.
    options = dict(use_gc=False, use_norm_loss=False, weight_decay=0) if factory is Ranger21 else {}
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = factory(k=10, **_CUSTOM, **options)
    reference = torch.optim.RAdam([pair[1]], **_TORCH_CUSTOM)
    for grad in [np.zeros_like(_WEIGHTS)] * warmup + [_GRADIENTS[0]]:
        _step_and_compare(optimizer, reference, (pair,), (grad,))


def test_ranger21_norm_loss_without_gradient(lunar):
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = Ranger21(learning_rate=0.1, weight_decay=0)
    reference = RangerReference([pair[1]], lr=0.1, use_norm_loss=True)
    _step_and_compare(optimizer, reference, (pair,), (np.zeros_like(_WEIGHTS),))


def test_adan_previous_gradient_survives_buffer_reuse(lunar):
    # Backward stores the first contribution without copying, and user code may
    # change a gradient in place. The stored g_{t-1} must not follow that buffer.
    pair = _parameter_pair(lunar, _WEIGHTS)
    param, ref = pair
    optimizer = Adan(**_CUSTOM, beta3=0.8)
    reference = AdanReference([ref], lr=0.07, betas=(*_BETAS, 0.8), eps=0.03)
    _set_gradients((pair,), (_GRADIENTS[0],))
    for values in _GRADIENTS[1:]:
        optimizer.step([param])
        reference.step()
        assert_close_torch(param.data, ref)
        param.grad[...] = backend.xp.asarray(values, dtype=param.data.dtype)
        ref.grad = to_torch(values, dtype=ref.dtype)
    optimizer.step([param])
    reference.step()
    assert_close_torch(param.data, ref)


def test_ranger21_centralizes_before_clipping(lunar):
    # Gradients above clip_value make the order of centralization and clipping visible.
    pair = _parameter_pair(lunar, _WEIGHTS)
    options = dict(use_gc=True, clip_value=0.3, clip_norm=0.4, use_norm_loss=False, ema_decay=0.8)
    optimizer = Ranger21(learning_rate=0.07, k=3, use_radam=False, weight_decay=0, **options)
    reference = RangerReference([pair[1]], lr=0.07, k=3, use_radam=False, **options)
    for gradient in _SIX_GRADS:
        _step_and_compare(optimizer, reference, (pair,), (gradient,))


def test_ranger21_norm_loss_keeps_zero_units(lunar):
    # Zero-initialized biases and rows have unit norm 0; epsilon keeps 1/||w|| finite.
    pairs = (_parameter_pair(lunar, [[0., 0.], [0.125, -2.5]]), _parameter_pair(lunar, [0., 0.]))
    optimizer = Ranger21(learning_rate=0.1)
    reference = RangerReference([ref for _, ref in pairs], lr=0.1, **_RANGER21)
    _step_and_compare(optimizer, reference, pairs, (np.zeros((2, 2)), [0., 0.]))
    for param, _ in pairs:
        assert backend.xp.isfinite(param.data).all()
    _step_and_compare(optimizer, reference, pairs, (_GRADIENTS[0], [0.25, -0.5]))


@pytest.mark.parametrize("factory", [Adan, QHAdamW, Ranger21])
@pytest.mark.parametrize("exempt", [False, True])
def test_constructor_decay_applied_once(lunar, factory, exempt):
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    layer.decay_exempt = exempt
    layer.weight_decay = 0.4
    options = dict(use_norm_loss=False) if factory is Ranger21 else {}
    optimizer = factory(learning_rate=0.1, weight_decay=0.5, **options)
    _set_gradients((pair,), (np.zeros_like(_WEIGHTS),))
    optimizer.step(model.parameters(with_layer=True))
    assert_close_torch(pair[0].data, pair[1] * (1 if exempt else 0.96))


@pytest.mark.parametrize("setting,scale", [
    pytest.param(None, 1.), ("lr_scale", 0.25), ("base_lr", 2.),
])
def test_adabound_scheduler_bounds(lunar, setting, scale):
    model, layer, pair = _layer_parameter(lunar, [1., -1., 0.5])
    optimizer = AdaBound(learning_rate=0.1, gamma=0.5)
    scheduler = BaseScheduler(optimizer, "learning_rate")
    reference = AdaBoundReference([pair[1]], lr=0.1, gamma=0.5)
    if setting:
        setattr(layer, setting, scale if setting == "lr_scale" else 0.1 * scale)
        reference.layer_scale = scale
    params = model.parameters(with_layer=True)
    for i in range(12):
        if i == 6 and setting is None:
            scheduler.set_new_value(0.01)
            reference.lr = 0.01
        # Both clipping limits and an interior rate.
        _step_and_compare(optimizer, reference, (pair,), ([0.01, 10., 1.],), params=params)


@pytest.mark.parametrize("param_settings,layer_settings,enabled,wd", [
    pytest.param({}, {}, True, 0.4, id="layer"),
    pytest.param(dict(weight_decay=0.2), {}, True, 0.2, id="parameter"),
    pytest.param(dict(weight_decay_scale=0.5), dict(weight_decay_scale=0.25), True, 0.05, id="scales"),
    pytest.param(dict(decay_exempt=True), {}, True, 0., id="exempt-param"),
    pytest.param({}, dict(decay_exempt=True), True, 0., id="exempt-layer"),
    pytest.param({}, {}, False, 0., id="disabled"),
])
def test_lamb_decay_inside_trust_ratio(lunar, param_settings, layer_settings, enabled, wd):
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    layer.weight_decay = 0.4
    for target, settings in [(pair[0], param_settings), (layer, layer_settings)]:
        for name, value in settings.items():
            setattr(target, name, value)
    optimizer = LAMB(**_CUSTOM)
    optimizer.enable_weight_decay = enabled
    reference = LAMBReference([pair[1]], **_TORCH_CUSTOM, weight_decay=wd)
    params = model.parameters(with_layer=True)
    for grad in [None, _GRADIENTS[0], None, *_GRADIENTS[1:]]:
        _step_and_compare(optimizer, reference, (pair,), (grad,), params=params)


@pytest.mark.parametrize("factory,kwargs,shape,units,reduce_axes", [
    pytest.param(Conv2D, dict(filters=6, kernel_size=2), (4, 5, 5), (0, 1), (2, 3, 4), id="conv"),
    pytest.param(Conv2D, dict(filters=6, kernel_size=2, groups=2), (4, 5, 5), (0, 1), (2, 3, 4), id="grouped"),
    pytest.param(Conv2DTranspose, dict(filters=6, kernel_size=2, groups=2), (4, 5, 5), (0, 2), (1, 3, 4),
                 id="deconv"),
    pytest.param(Dense, dict(nodes=3, transpose_weight=True), (4,), (1,), (0,), id="dense-transposed"),
    pytest.param(None, {}, (2, 3, 4), None, (1, 2), id="unmarked-3d"),
])
def test_ranger21_unit_axes(lunar, factory, kwargs, shape, units, reduce_axes):
    rng = np.random.default_rng(539)
    model = Module()
    if factory is None:
        param = model.weight = lunar.Parameter(rng.normal(size=shape))
    else:
        model.layer = factory(**kwargs, bias=False)
        model.layer.initialize(shape)
        param = model.layer.W
    ref = to_torch(param.data, requires_grad=True)
    optimizer = Ranger21(learning_rate=0.1, weight_decay=0, use_clip=False, ema_decay=0.7)
    reference = RangerReference([ref], lr=0.1, use_gc=True, use_norm_loss=True, ema_decay=0.7,
                                unit_axes={ref: units} if units else None)
    for _ in range(6):
        grad = rng.normal(size=param.shape)
        previous = optimizer.state[param]["m"].copy() if param in optimizer.state else 0
        _step_and_compare(optimizer, reference, [(param, ref)], [grad], params=model.parameters(with_layer=True))
        # Recover the actual gradient used by the optimizer from the first moment.
        state = optimizer.state[param]
        centered = (state["m"] - 0.9 * previous) / 0.1
        np.testing.assert_allclose(centered.mean(axis=reduce_axes), 0, atol=1e-14)
        assert_close_torch(state["ema"], reference.ema[ref])


@pytest.mark.parametrize("with_layer", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_ranger21_swap_after_zero_grad(lunar, with_layer, enabled):
    model, layer, (weight, _) = _layer_parameter(lunar, _WEIGHTS)
    bias = layer.b = lunar.Parameter([1., -2.])
    unused = model.unused = lunar.Parameter([3.])
    optimizer = Ranger21(learning_rate=0.1, use_ema=enabled, ema_decay=0.6)
    weight.master.grad = np.array(_GRADIENTS[0])
    bias.master.grad = np.array([0.3, -0.5])
    params = model.parameters(with_layer=with_layer)
    optimizer.step(params)
    model.zero_grad()
    weight.frozen = True
    training = {p: p.data.copy() for p in (weight, bias, unused)}
    averages = {}
    for p in (weight, bias):
        assert p.grad is None
        if enabled:
            averages[p] = optimizer.state[p]["ema"].copy()
            assert not np.array_equal(averages[p], training[p])
    optimizer.swap_weights_with_ema(params)
    for p, values in training.items():
        np.testing.assert_array_equal(p.data, averages.get(p, values))
        if p in averages:
            np.testing.assert_array_equal(optimizer.state[p]["ema"], values)
    optimizer.swap_weights_with_ema(params)
    for p, values in training.items():
        np.testing.assert_array_equal(p.data, values)
        if p in averages:
            np.testing.assert_array_equal(optimizer.state[p]["ema"], averages[p])
    assert unused not in optimizer.state


def test_ranger21_swap_with_frozen_layer(lunar):
    # D-110: freezing the owning layer stops training, not the exchange with an existing EMA.
    model, layer, (weight, _) = _layer_parameter(lunar, _WEIGHTS)
    optimizer = Ranger21(learning_rate=0.1, ema_decay=0.6)
    weight.master.grad = np.array(_GRADIENTS[0])
    params = model.parameters(with_layer=True)
    optimizer.step(params)
    model.zero_grad()
    layer.frozen = True
    training = weight.data.copy()
    average = optimizer.state[weight]["ema"].copy()
    assert not np.array_equal(average, training)
    optimizer.swap_weights_with_ema(params)
    np.testing.assert_array_equal(weight.data, average)
    np.testing.assert_array_equal(optimizer.state[weight]["ema"], training)
    optimizer.swap_weights_with_ema(params)
    np.testing.assert_array_equal(weight.data, training)
    np.testing.assert_array_equal(optimizer.state[weight]["ema"], average)


@pytest.mark.parametrize("factory", [
    *(pytest.param(cls)
      for cls in (AdaFactor, Sophia, Shampoo)),
    # K-380 masks K-271 until Muon accepts weight_decay.
    pytest.param(Muon),
])
def test_structured_decay_uses_old_weights(lunar, factory):
    # Subtract two otherwise identical steps to isolate decay even if the
    # underlying direction is wrong. Fixed-rate AdaFactor bypasses K-222.
    options = dict(relative_step=False) if factory is AdaFactor else {}
    if factory is Muon:
        options["weight_decay"] = 0.5
    results = []
    for enabled in (False, True):
        param = lunar.Parameter(_WEIGHTS)
        param.weight_decay = 0.5
        param.master.grad = np.array(_GRADIENTS[0])
        optimizer = factory(learning_rate=0.1, **options)
        optimizer.enable_weight_decay = enabled
        optimizer.step([param])
        results.append(param.data)
    np.testing.assert_allclose(results[0] - results[1], 0.05 * np.array(_WEIGHTS))


@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_adafactor_second_moments(lunar, shape):
    param, ref = _parameter_pair(lunar, np.ones(shape))
    optimizer = AdaFactor(relative_step=False)
    reference = torch.optim.Adafactor([ref])
    rng = np.random.default_rng(381)
    for _ in range(6):
        _set_gradients([(param, ref)], [rng.normal(size=shape)])
        optimizer.step([param])
        reference.step()
        state = optimizer.state[param]
        expected = reference.state[ref]
        if len(shape) == 1:
            assert_close_torch(state["v"], expected["variance"])
        else:
            assert_close_torch(state["row_avg"], expected["row_var"].flatten())
            assert_close_torch(state["col_avg"], expected["col_var"].flatten())
            assert all(getattr(value, "shape", None) != shape for value in state.values())


def test_adafactor_zero_matrix(lunar):
    # The factored second moment is zero on both axes at initialization.
    param, ref = _parameter_pair(lunar, _WEIGHTS)
    param.master.grad = np.zeros_like(param.data)
    AdaFactor(relative_step=False).step([param])
    assert_close_torch(param.data, ref)


def test_adafactor_rms_clip(lunar):
    param = lunar.Parameter([1., -2.])
    optimizer = AdaFactor(learning_rate=0.1, relative_step=False)
    v = np.zeros(2)
    for t, grad in enumerate(([0.01, 0.02], [5., -4.], [0.1, 0.3]), 1):
        param.master.grad = np.array(grad)
        v += t ** -0.8 * (np.square(grad) - v)
        update = grad / np.sqrt(v)
        rms = np.sqrt(np.mean(update**2))
        assert (rms > 1) == (t == 2)
        old = param.data.copy()
        optimizer.step([param])
        np.testing.assert_allclose(old - param.data, 0.1 * update / max(1, rms))


def test_adafactor_relative_rate(lunar):
    # Shazeer & Stern, arXiv:1804.04235, Algorithm 5. Constant unit
    # gradients make the normalized direction exactly one at every step.
    param = lunar.Parameter([2., -4.])
    optimizer = AdaFactor(learning_rate=0.5, relative_step=True)
    for t in range(1, 7):
        param.master.grad = np.ones(2)
        old = param.data.copy()
        rate = min(0.5, t ** -0.5) * np.sqrt(np.mean(old**2))
        optimizer.step([param])
        np.testing.assert_allclose(param.data, old - rate)


def test_sophia_clips_direction(lunar):
    # m = g, h = g^2. The middle two coordinates saturate with opposite signs.
    param = lunar.Parameter(np.zeros(5))
    param.master.grad = np.array([-4., -1., 1., 4., 0.01])
    Sophia(learning_rate=0.1, beta1=0., beta2=0., rho=0.5, epsilon=0.1).step([param])
    np.testing.assert_allclose(param.data, -0.1 * np.array([-0.25, -0.5, 0.5, 0.25, 0.1]))


def test_shampoo_tensor_roots(lunar):
    pair = _parameter_pair(lunar, np.zeros((2, 3, 2)))
    optimizer = Shampoo(learning_rate=0.1, update_freq=1, epsilon=0.02, graft="sgd")
    reference = ShampooReference([pair[1]], lr=0.1, eps=0.02)
    rng = np.random.default_rng(382)
    for _ in range(6):
        _step_and_compare(optimizer, reference, [pair], [rng.normal(size=pair[0].shape)])


_VECTOR_LAYERS = [
    pytest.param(Conv2D, (4, 2), (2, 4, 4), id="conv"),
    pytest.param(Conv2DTranspose, (4, 2), (2, 4, 4), id="deconv"),
    pytest.param(Dense, (4,), (3,), id="dense"),
    *(pytest.param(cell, (4,), (3,), id=cell.__name__) for cell in (RNNCell, GRUCell, LSTMCell)),
    *(pytest.param(norm, (2,), (4, 3, 5), id=norm.__name__) for norm in (BatchNorm, GroupNorm, InstanceNorm)),
]


@pytest.mark.parametrize("factory,args,shape", [
    pytest.param(None, (), (4,), id="vector"),
    *(pytest.param(*row.values, id=row.id)
      for row in _VECTOR_LAYERS),
    pytest.param(LayerNorm, (1e-5, 1), (2, 3, 4, 5), id="ln-channel"),
    pytest.param(LayerNorm, (1e-5, 1), (2, 3, 4), id="ln-time"),
    pytest.param(RMSNorm, ((3, 4, 5),), (3, 4, 5), id="rms-3d"),
])
def test_ranger21_vectors(lunar, factory, args, shape):
    if factory is None:
        params = [lunar.Parameter(np.zeros(shape))]
    else:
        layer = factory(*args)
        layer.initialize(shape)
        params = [p for name, p in layer.named_parameters()
                  if name.startswith(("b", "ub")) or factory in (BatchNorm, GroupNorm, InstanceNorm, LayerNorm, RMSNorm)]
    assert params
    rng = np.random.default_rng(541)
    for p in params:
        p.data[...] = rng.normal(size=p.shape)
    refs = [to_torch(p.data.flatten(), requires_grad=True) for p in params]
    optimizer = Ranger21(learning_rate=0.1, weight_decay=0, use_gc=True, use_clip=False)
    reference = RangerReference(refs, lr=0.1, use_gc=True, use_norm_loss=True)
    for _ in range(6):
        for p, ref in zip(params, refs, strict=True):
            p.master.grad = rng.normal(loc=1., size=p.shape)
            ref.grad = to_torch(p.grad.flatten())
        optimizer.step(params)
        reference.step()
        for p, ref in zip(params, refs, strict=True):
            assert_close_torch(p.data.flatten(), ref)


def test_ranger21_layernorm_scale_moves(lunar):
    layer = LayerNorm(axis=1)
    layer.initialize((2, 3, 4, 5))
    scale = layer.W
    old = scale.data.copy()
    scale.master.grad = np.ones_like(old)
    Ranger21(use_gc=True, use_norm_loss=False, weight_decay=0).step([scale])
    assert np.all(scale.data < old)


def test_ranger21_conv_bias_moves(lunar):
    layer = Conv2D(4, 2)
    layer.initialize((2, 5, 5))
    bias = layer.b
    old = bias.data.copy()
    bias.master.grad = np.ones_like(old)
    Ranger21(use_gc=True, use_norm_loss=False, weight_decay=0).step([bias])
    assert np.all(bias.data < old)


def test_ranger21_conv_bias_norm_loss(lunar):
    # Disable GC to isolate the norm even before gradient centering is fixed.
    layer = Conv2D(4, 2)
    layer.initialize((2, 5, 5))
    bias = layer.b
    bias.data[:, 0] = [0.25, -0.5, 1., -2.]
    bias.master.grad = np.zeros_like(bias.data)
    ref = to_torch(bias.data.flatten(), requires_grad=True)
    ref.grad = torch.zeros_like(ref)
    Ranger21(learning_rate=0.1, weight_decay=0, use_gc=False).step([bias])
    RangerReference([ref], lr=0.1, use_norm_loss=True).step()
    assert_close_torch(bias.data.flatten(), ref)


@pytest.mark.parametrize("shape,units,axes", [
    ((4,), None, None), ((1, 4), None, (1,)), ((4, 1), None, (1,)),
    pytest.param((1, 4), (), None),
])
def test_vector_reduction_axes(lunar, shape, units, axes):
    param = lunar.Parameter(np.ones(shape))
    param.unit_axes = units
    assert Ranger21._unit_reduce_axes(param) == axes


@pytest.mark.slow
@pytest.mark.parametrize("factory", [
    pytest.param(AdaFactor),
    Sophia, Shampoo, Muon,
])
def test_structured_regression(lunar, factory):
    x = lunar.Tensor([[1., 0.], [0., 1.], [1., -1.]])
    target = lunar.Tensor([[1., -1.], [-1., 1.], [2., -2.]])
    weights = lunar.Parameter([[0.2, -0.2], [-0.2, 0.2]])
    optimizer = factory(learning_rate=0.05)
    for step in range(41):
        loss = ((x @ weights - target) ** 2).mean()
        if step == 0:
            initial = loss.data.item()
        loss.backward()
        if step < 40:
            optimizer.step([weights])
            weights.zero_grad()
    assert loss.data.item() < initial



_MUON_LAYOUTS = [
    pytest.param(None, {}, (3, 5), (0,), id="matrix"),
    pytest.param(None, {}, (3, 2, 4), (0,), id="unmarked"),
    pytest.param(Dense, dict(nodes=6, transpose_weight=True), (3,), (1,), id="dense-transposed"),
    pytest.param(Conv2D, dict(filters=6, kernel_size=2, groups=2), (4, 5, 5), (0, 1), id="conv"),
    pytest.param(Conv2DTranspose, dict(filters=6, kernel_size=2, groups=2), (4, 5, 5), (0, 2), id="deconv"),
]


@pytest.mark.parametrize("factory,kwargs,shape,units", _MUON_LAYOUTS)
@pytest.mark.parametrize("nesterov,steps", [(True, 5), (False, 3)])
def test_muon_matrix(lunar, factory, kwargs, shape, units, nesterov, steps):
    if factory is None:
        param = lunar.Parameter(np.zeros(shape))
    else:
        layer = factory(**kwargs)
        layer.initialize(shape)
        param = layer.W
    _muon_history(param, units, nesterov, steps, 6)


def _muon_history(param, units, nesterov, steps, count, alternate=False):
    # The oracle knows the logical layout independently of _unit_reduce_axes.
    def matrix(array):
        ordered = to_torch(array).movedim(units, tuple(range(len(units))))
        return ordered.flatten(0, len(units) - 1).flatten(1)

    expected = matrix(param.data).clone()
    ref = expected.clone().requires_grad_()
    momentum, lr = 0.75, 0.1
    options = dict(momentum=momentum, nesterov=nesterov, ns_steps=steps, weight_decay=0.)
    optimizer = Muon(learning_rate=lr, **options)
    reference = torch.optim.Muon([ref], lr=lr, **options)
    buf = torch.zeros_like(ref)
    rng = np.random.default_rng(380)
    history = []
    active = type(param)(backend.xp.zeros_like(param.data))
    for i in range(count):
        old = ref.detach().clone()
        if alternate and i % 2 == 0:
            param.zero_grad()
            ref.grad = None
        else:
            param.master.grad = backend.xp.asarray(rng.normal(size=param.shape), dtype=backend.DTYPE)
            ref.grad = matrix(param.grad)
        if alternate:
            active.master.grad = backend.xp.ones_like(active.data)
        optimizer.step([active, param] if alternate else [param])
        reference.step()
        if ref.grad is not None:
            buf.lerp_(ref.grad, 1 - momentum)
            update = ref.grad.lerp(buf, momentum) if nesterov else buf
            # torch.optim.Muon runs NS in bfloat16. Check its step and also
            # evaluate the same polynomial on singular values in full precision.
            u, s, vh = torch.linalg.svd(update, full_matrices=False)
            s = s / s.norm()
            for _ in range(steps):
                s = s * (3.4445 - 4.775 * s**2 + 2.0315 * s**4)
            rate = lr * np.sqrt(max(1, ref.size(0) / ref.size(1)))
            delta = rate * ((u * s) @ vh)
            actual = expected - matrix(param.data)
            assert (actual - (old - ref)).norm() < 0.12 * delta.norm()
            expected -= delta
        assert isinstance(param.data, backend.xp.ndarray)
        assert param.data.dtype == backend.DTYPE
        assert_close_torch(matrix(param.data), expected)
        history.append(matrix(param.data).clone())
    return history


@pytest.mark.gpu
def test_muon_float32(lunar, gpu):
    histories = []
    for device in ("gpu", "cpu"):
        if device == "gpu":
            lunar.use_gpu(warmup=False)
        else:
            lunar.use_cpu()
        backend.set_dtype("float32")
        histories.append(_muon_history(lunar.Parameter(np.zeros((3, 5))), (0,), True, 5, 5)
                         + _muon_vector_history(lunar.Parameter(np.zeros(4)), 5))
    for actual, expected in zip(*histories, strict=True):
        assert_close_torch(actual, expected)


def test_muon_alternating_gradient(lunar):
    _muon_history(lunar.Parameter(_WEIGHTS), (0,), True, 5, 6, alternate=True)


def test_muon_singular_values(lunar):
    param = lunar.Parameter(np.zeros((2, 3)))
    param.master.grad = np.array([[2., 0., 0.], [0., 1.6, 0.]])
    Muon(learning_rate=0.1).step([param])
    singular = np.linalg.svd(param.data / 0.1, compute_uv=False)
    assert np.all((singular > 0.65) & (singular < 1.35))
    ref = torch.zeros_like(to_torch(param.data), requires_grad=True)
    ref.grad = to_torch(param.grad)
    torch.optim.Muon([ref], lr=0.1).step()
    assert (to_torch(param.data) - ref).norm() < 0.12 * ref.norm()


@pytest.mark.parametrize("layer,shape", [
    (None, (4,)), (Dense, (3,)), (Conv2D, (2, 5, 5)),
    pytest.param(LayerNorm, (2, 3, 4, 5), id="ln-channel"),
])
def test_muon_vectors(lunar, layer, shape):
    # Vectors use undamped SGD momentum without Newton-Schulz (D-112).
    if layer is None:
        param = lunar.Parameter(np.zeros(shape))
    elif layer is LayerNorm:
        module = LayerNorm(axis=1)
        module.initialize(shape)
        param = module.W
    else:
        module = Dense(4) if layer is Dense else Conv2D(4, 2)
        module.initialize(shape)
        param = module.b
    _muon_vector_history(param, 6)


def _muon_vector_history(param, count):
    ref = to_torch(param.data.flatten(), requires_grad=True)
    optimizer = Muon(learning_rate=0.1, momentum=0.75, weight_decay=0.)
    reference = torch.optim.SGD([ref], lr=0.1, momentum=0.75, nesterov=True)
    rng = np.random.default_rng(111)
    history = []
    for _ in range(count):
        param.master.grad = backend.xp.asarray(rng.normal(size=param.shape), dtype=backend.DTYPE)
        ref.grad = to_torch(param.grad.flatten())
        optimizer.step([param])
        reference.step()
        assert_close_torch(param.data.flatten(), ref)
        history.append(to_torch(param.data))
    return history


def test_shampoo_local_adam_graft(lunar):
    # No root refresh within six steps, so only Adam's local clock matters.
    pairs = [_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, [1., -2.])]
    optimizer = Shampoo(learning_rate=0.1)
    reference = ShampooReference([ref for _, ref in pairs], lr=0.1, eps=1e-12, freq=10, graft="adam")
    for i, grad in enumerate(_SIX_GRADS):
        _step_and_compare(optimizer, reference, pairs, (grad, grad[1] if i % 2 else None))


@pytest.mark.parametrize("shape,units", [((6, 3), None), ((3, 6), (1,))])
def test_muon_decay_uses_unadjusted_rate(lunar, shape, units):
    # torch.optim.Muon decays by lr*wd*theta but steps with lr*sqrt(max(1, A/B)).
    # Both layouts have six output units and three inputs, so A/B = 2.
    rng = np.random.default_rng(113)
    weights, grad = rng.normal(size=shape), rng.normal(size=shape)
    results = []
    for enabled in (False, True):
        param = lunar.Parameter(weights)
        param.unit_axes = units
        param.master.grad = grad.copy()
        optimizer = Muon(learning_rate=0.1, weight_decay=0.5)
        optimizer.enable_weight_decay = enabled
        optimizer.step([param])
        results.append(param.data)
    np.testing.assert_allclose(results[0] - results[1], 0.05 * weights)


def test_adafactor_relative_step_zero_weights(lunar):
    # Zero-initialized weights take the parameter-scale floor eps2 = 1e-3
    # (Shazeer & Stern, Algorithm 4; eps[1] in torch.optim.Adafactor).
    pairs = (_parameter_pair(lunar, np.zeros((2, 3))), _parameter_pair(lunar, np.zeros(3)))
    optimizer = AdaFactor(learning_rate=0.01)
    reference = torch.optim.Adafactor([ref for _, ref in pairs], lr=0.01)
    rng = np.random.default_rng(222)
    for _ in range(4):
        _step_and_compare(optimizer, reference, pairs, [rng.normal(size=p.shape) for p, _ in pairs])


def test_shampoo_rank_one_default_epsilon(lunar):
    # For G = s*u v^T the only large eigenvectors of G G^T and G^T G are u and v,
    # so L^(-1/4) G R^(-1/4) is parallel to G and SGD grafting moves by lr*G.
    # The default ridge (1e-12) lies below the roundoff of the zero eigenvalues.
    u, v = np.array([3., -1., 2.]), np.array([1., 4.])
    grad = 50 * np.outer(u, v)
    param = lunar.Parameter(np.zeros((3, 2)))
    optimizer = Shampoo(learning_rate=0.1, update_freq=1, graft="sgd")
    for step in range(1, 5):
        param.master.grad = grad.copy()
        optimizer.step([param])
        np.testing.assert_allclose(param.data, -0.1 * step * grad, rtol=1e-9)


def test_adafactor_default_schedule(lunar):
    optimizer = AdaFactor()
    assert optimizer.beta2 is None
    pair = _parameter_pair(lunar, [1., -2.])
    reference = torch.optim.Adafactor([pair[1]], lr=0.001)
    for grad in _SIX_GRADS:
        _step_and_compare(optimizer, reference, [pair], [grad[0]])


def test_adafactor_capped_schedule(lunar):
    param = lunar.Parameter(np.ones(2))
    optimizer = AdaFactor(beta2=0.5)
    variance = np.zeros(2)
    for t, grad in enumerate(_GRADIENTS[:4], start=1):
        param.master.grad = np.array(grad[0])
        optimizer.step([param])
        retention = min(0.5, 1 - t ** -0.8)
        variance = retention * variance + (1 - retention) * np.square(grad[0])
        np.testing.assert_allclose(optimizer.state[param]["v"], variance, rtol=1e-12)


def test_adafactor_explicit_legacy_cap(lunar):
    # At t=10000 the schedule exceeds 0.999. Start both runs at v=4.
    for kwargs, retention in [({}, 1 - 10000 ** -0.8), ({"beta2": 0.999}, 0.999)]:
        param = lunar.Parameter(np.ones(1))
        optimizer = AdaFactor(relative_step=False, **kwargs)
        param.master.grad = np.array([2.])
        optimizer.step([param])
        optimizer.state[param]["step"] = 9999
        before = param.data.copy()
        param.master.grad = np.ones(1)
        optimizer.step([param])
        variance = 4 * retention + (1 - retention)
        np.testing.assert_allclose(optimizer.state[param]["v"], variance, rtol=1e-12)
        np.testing.assert_allclose(before - param.data, 0.001 / np.sqrt(variance), rtol=1e-12)


def _shampoo_squeezed_history(param, graft, freq):
    ref = to_torch(param.data.squeeze(), requires_grad=True)
    optimizer = Shampoo(learning_rate=0.1, update_freq=freq, epsilon=0.02, graft=graft)
    reference = ShampooReference([ref], lr=0.1, eps=0.02, freq=freq, graft=graft)
    rng = np.random.default_rng(544)
    history = []
    for step in range(6):
        grad = rng.normal(size=param.shape)
        if ref.ndim == 0 and step in (0, 3):
            grad.fill(0.)
        param.master.grad = backend.xp.asarray(grad, dtype=backend.DTYPE)
        ref.grad = to_torch(param.grad.squeeze())
        optimizer.step([param])
        reference.step()
        assert_close_torch(param.data, ref.reshape(param.shape))
        history.append(to_torch(param.data))
    return history


@pytest.mark.parametrize("graft", ["sgd", "adam"])
@pytest.mark.parametrize("freq", [1, 2])
@pytest.mark.parametrize("factory,args,shape,name", [
    pytest.param(Conv2D, (4, 2), (3, 5, 5), "W", id="conv-weight"),
    pytest.param(Conv2D, (4, 2), (3, 5, 5), "b", id="conv-bias"),
    pytest.param(Dense, (4,), (3,), "b", id="dense-bias"),
    pytest.param(BatchNorm, (2,), (4, 3, 5), "W", id="batch-scale"),
    pytest.param(None, (), (3, 1, 4), None, id="middle"),
    pytest.param(None, (), (1, 1), None, id="singletons"),
    pytest.param(None, (), (), None, id="scalar"),
])
def test_shampoo_squeezed(lunar, factory, args, shape, name, freq, graft):
    if factory is None:
        param = lunar.Parameter(np.zeros(shape))
    else:
        layer = factory(*args)
        layer.initialize(shape)
        param = getattr(layer, name)
    _shampoo_squeezed_history(param, graft, freq)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 4, 1, 1), (3, 1, 4)])
def test_shampoo_squeezed_float32(lunar, gpu, shape):
    lunar.use_gpu(warmup=False)
    backend.set_dtype("float32")
    device = _shampoo_squeezed_history(lunar.Parameter(np.zeros(shape)), "sgd", 1)
    lunar.use_cpu()
    backend.set_dtype("float32")
    host = _shampoo_squeezed_history(lunar.Parameter(np.zeros(shape)), "sgd", 1)
    for actual, expected in zip(device, host, strict=True):
        assert_close_torch(actual, expected)


def test_adafactor_capped_matrix_schedule(lunar):
    # Shazeer & Stern, arXiv:1804.04235, Algorithm 4 with retention
    # min(beta2, 1 - t**-0.8) (D-115). The cap also bounds the factored
    # row and column averages. It is active from t=3 (0.585 > 0.5).
    param = lunar.Parameter(_WEIGHTS)
    optimizer = AdaFactor(learning_rate=0.1, beta2=0.5, relative_step=False)
    rows, cols = np.zeros(2), np.zeros(2)
    for t, grad in enumerate(_GRADIENTS[:4], start=1):
        grad = np.array(grad)
        retention = min(0.5, 1 - t ** -0.8)
        rows = retention * rows + (1 - retention) * np.mean(grad**2, axis=1)
        cols = retention * cols + (1 - retention) * np.mean(grad**2, axis=0)
        update = grad / np.sqrt(np.outer(rows, cols) / np.mean(rows))
        update /= max(1, np.sqrt(np.mean(update**2)))
        old = param.data.copy()
        param.master.grad = grad
        optimizer.step([param])
        np.testing.assert_allclose(optimizer.state[param]["row_avg"], rows, rtol=1e-12)
        np.testing.assert_allclose(optimizer.state[param]["col_avg"], cols, rtol=1e-12)
        np.testing.assert_allclose(old - param.data, 0.1 * update, rtol=1e-12)


# ======================================================
# Adam: buffers updated in place (F4.10e)
# ======================================================
@pytest.fixture(params=["cpu-float64", "cpu-float32", pytest.param("gpu-float32", marks=pytest.mark.gpu)])
def precision(request, lunar):
    device, dtype = request.param.split("-")
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    backend.set_dtype(dtype)


def _random_gradients(steps, *shapes, seed=5):
    rng = np.random.default_rng(seed)
    # Different scales per step separate the two moments from the last gradient.
    return [tuple(10.0 ** rng.integers(-2, 2) * rng.normal(size=shape) for shape in shapes) for _ in range(steps)]


def test_adam_decay_and_schedule_match_torch(lunar, precision):
    values = np.random.default_rng(1).normal(size=(3, 4))
    pairs = (_parameter_pair(lunar, values), _parameter_pair(lunar, -0.6))
    optimizer = Adam(learning_rate=0.1, epsilon=0.02)
    optimizer.enable_weight_decay = True
    optimizer.weight_decay = 0.3
    scheduler = CosineAnnealing(optimizer, "learning_rate", max_epochs=9)
    reference = torch.optim.AdamW([ref for _, ref in pairs], lr=0.1, eps=0.02, weight_decay=0.3)
    rates = set()
    for epoch, gradients in enumerate(_random_gradients(9, (3, 4), ())):
        scheduler.step(epoch)
        rate = float(optimizer.learning_rate)
        rates.add(rate)
        reference.param_groups[0]["lr"] = rate
        _step_and_compare(optimizer, reference, pairs, gradients)
    assert len(rates) > 5


def test_adam_state_matches_torch(lunar, precision):
    pair = _parameter_pair(lunar, np.random.default_rng(1).normal(size=(3, 4)))
    optimizer = Adam(learning_rate=0.1, beta1=0.8, beta2=0.95)
    reference = torch.optim.Adam([pair[1]], lr=0.1, betas=(0.8, 0.95))
    for step, gradients in enumerate(_random_gradients(6, (3, 4)), start=1):
        _step_and_compare(optimizer, reference, (pair,), gradients)
        state, expected = optimizer.state[pair[0]], reference.state[pair[1]]
        # The keys and types are part of the saved format (D-123).
        assert state.keys() == {"m", "v", "step"}
        assert type(state["step"]) is int and state["step"] == step
        for key, name in (("m", "exp_avg"), ("v", "exp_avg_sq")):
            assert isinstance(state[key], backend.xp.ndarray)
            assert state[key].dtype == backend.DTYPE
            assert_close_torch(state[key], expected[name])


def test_adam_state_does_not_share_memory(lunar, precision):
    # Tied losses can hand one gradient array to two parameters.
    pairs = [_parameter_pair(lunar, _WEIGHTS) for _ in range(2)]
    optimizer = Adam(learning_rate=0.1)
    reference = torch.optim.Adam([ref for _, ref in pairs], lr=0.1)
    for gradient in _GRADIENTS:
        shared = backend.xp.asarray(gradient, dtype=backend.DTYPE)
        for param, ref in pairs:
            param.master.grad = shared
            ref.grad = to_torch(shared)
        optimizer.step([param for param, _ in pairs])
        reference.step()
        backend.xp.testing.assert_array_equal(shared, backend.xp.asarray(gradient, dtype=backend.DTYPE))
        states = [optimizer.state[param] for param, _ in pairs]
        arrays = [shared, *(p.data for p, _ in pairs), *(s[key] for s in states for key in ("m", "v"))]
        for i, a in enumerate(arrays):
            for b in arrays[:i]:
                assert not backend.xp.may_share_memory(a, b)
        before = [state[key].copy() for state in states for key in ("m", "v")]
        # zero_grad() drops the array, but user code may overwrite it instead.
        shared[...] = 100
        after = [state[key] for state in states for key in ("m", "v")]
        for old, new in zip(before, after, strict=True):
            backend.xp.testing.assert_array_equal(old, new)
        for param, ref in pairs:
            assert_close_torch(param.data, ref)


def test_adam_shared_parameter_matches_torch(lunar, precision):
    model = Module()
    model.first = Dense(3)
    model.second = model.first
    x = np.random.default_rng(8).normal(size=(5, 3)).astype(backend.DTYPE)
    model.first(lunar.Tensor(x))
    params = model.parameters(with_layer=True)
    assert len(params) == 2
    weight, bias = (to_torch(p.data, requires_grad=True) for p in (model.first.W, model.first.b))
    optimizer = Adam(learning_rate=0.05)
    reference = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(6):
        optimizer.zero_grad(params)
        reference.zero_grad()
        (model.second(model.first(lunar.Tensor(x))) ** 2).mean().backward()
        hidden = to_torch(x) @ weight.T + bias
        (hidden @ weight.T + bias).square().mean().backward()
        optimizer.step(params)
        reference.step()
        assert optimizer.state[model.first.W]["step"] == optimizer.t
        assert_close_torch(model.first.W.data, weight)
        assert_close_torch(model.first.b.data, bias)


def test_adam_snapshot_is_not_changed_by_later_steps(lunar, precision):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer = Adam(learning_rate=0.1)
    reference = torch.optim.Adam([ref for _, ref in pairs], lr=0.1)
    model = Module()
    model.a, model.b = (param for param, _ in pairs)
    gradients = _random_gradients(6, (2, 2), ())
    for values in gradients[:3]:
        _step_and_compare(optimizer, reference, pairs, values)
    saved = optimizer.state_dict(model)
    expected = deepcopy(saved["state"])
    resumed = Adam(learning_rate=0.1)
    resumed.load_state_dict(saved, model)
    # The restored buffers and the snapshot must stay separate while the updates write in place.
    for values in gradients[3:]:
        _step_and_compare(resumed, reference, pairs, values)
    for name, entry in saved["state"].items():
        for key, value in entry.items():
            backend.xp.testing.assert_array_equal(value, expected[name][key])


def test_adam_resumes_from_numpy_scalars(lunar):
    # Older snapshots hold NumPy scalars for a scalar parameter. They cannot be updated in place.
    param, ref = _parameter_pair(lunar, -0.6)
    optimizer = Adam(learning_rate=0.1)
    reference = torch.optim.Adam([ref], lr=0.1)
    for values in _SCALAR_GRADIENTS[:2]:
        _step_and_compare(optimizer, reference, ((param, ref),), (values,))
    saved = optimizer.state_dict(param)
    entry = saved["state"]["self"]
    for key in ("m", "v"):
        entry[key] = np.float64(entry[key])
    resumed = Adam(learning_rate=0.1)
    resumed.load_state_dict(saved, param)
    for values in _SCALAR_GRADIENTS[2:]:
        _step_and_compare(resumed, reference, ((param, ref),), (values,))


# ======================================================
# Optimizers with the moment update of Adam (F4.10g)
# ======================================================
# Extra options next to _CUSTOM and _TORCH_CUSTOM. With beta2=0.9 rho_t passes 5 at step six.
_ADAM_LIKE = {
    AdamW: (dict(weight_decay=0.2), torch.optim.AdamW, dict(weight_decay=0.2)),
    AdaBound: ({}, AdaBoundReference, {}),
    Adan: (dict(beta3=0.8, weight_decay=0.2), AdanReference, dict(betas=(*_BETAS, 0.8), weight_decay=0.2)),
    AdaNorm: (dict(rms_beta=0.4), AdaNormReference, dict(gamma=0.4)),
    LAMB: ({}, LAMBReference, {}),
    Nadam: ({}, torch.optim.NAdam, dict(momentum_decay=0.004)),
    QHAdam: (dict(nu1=0.4, nu2=0.6), QHAdamReference, dict(nus=(0.4, 0.6))),
    QHAdamW: (dict(nu1=0.4, nu2=0.6, weight_decay=0.2), QHAdamReference, dict(nus=(0.4, 0.6), weight_decay=0.2)),
    RAdam: ({}, torch.optim.RAdam, {}),
    RAdamW: (dict(weight_decay=0.2), torch.optim.RAdam, dict(decoupled_weight_decay=True, weight_decay=0.2)),
    Ranger: (dict(k=2, alpha=0.25), RangerReference, dict(k=2, alpha=0.25)),
    Ranger21: (dict(k=2, alpha=0.25, weight_decay=0.2, ema_decay=0.8), RangerReference,
               dict(_RANGER21, k=2, alpha=0.25, weight_decay=0.2, ema_decay=0.8)),
    Shampoo: (dict(update_freq=2), ShampooReference, dict(freq=2, graft="adam")),
}


def _adam_like(factory, refs):
    """Build an optimizer from the table together with its independent reference."""
    options, torch_factory, torch_options = _ADAM_LIKE[factory]
    options = {**_CUSTOM, **options}
    if factory is Shampoo:
        options["beta"] = options.pop("beta1")
    return factory(**options), torch_factory(refs, **{**_TORCH_CUSTOM, **torch_options})


def _state_arrays(state):
    """List every array buffer of one parameter, including Shampoo's matrix lists."""
    values = [item for value in state.values() for item in (value if isinstance(value, list) else [value])]
    return [value for value in values if backend.is_array(value)]


def _tiny_model(pairs):
    model = Module()
    model.a, model.b = (param for param, _ in pairs)
    return model


@pytest.mark.parametrize("factory", list(_ADAM_LIKE))
def test_adam_like_state_does_not_share_memory(lunar, precision, factory):
    # Tied losses can hand one gradient array to two parameters.
    pairs = [_parameter_pair(lunar, _WEIGHTS) for _ in range(2)]
    optimizer, reference = _adam_like(factory, [ref for _, ref in pairs])
    for gradient in _random_gradients(8, (2, 2)):
        shared = backend.xp.asarray(gradient[0], dtype=backend.DTYPE)
        original = shared.copy()
        for param, ref in pairs:
            param.master.grad = shared
            ref.grad = to_torch(shared)
        optimizer.step([param for param, _ in pairs])
        reference.step()
        backend.xp.testing.assert_array_equal(shared, original)
        buffers = [array for param, _ in pairs for array in _state_arrays(optimizer.state[param])]
        assert len(buffers) >= 4
        arrays = [shared, *(param.data for param, _ in pairs), *buffers]
        for i, a in enumerate(arrays):
            for b in arrays[:i]:
                assert not backend.xp.may_share_memory(a, b)
        before = [array.copy() for array in buffers]
        # zero_grad() drops the array, but user code may overwrite it instead.
        shared[...] = 100
        for old, new in zip(before, buffers, strict=True):
            backend.xp.testing.assert_array_equal(old, new)
        for param, ref in pairs:
            assert_close_torch(param.data, ref)


@pytest.mark.parametrize("factory", list(_ADAM_LIKE))
def test_adam_like_snapshot_is_not_changed_by_later_steps(lunar, precision, factory):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer, reference = _adam_like(factory, [ref for _, ref in pairs])
    model = _tiny_model(pairs)
    gradients = _random_gradients(8, (2, 2), ())
    for values in gradients[:3]:
        _step_and_compare(optimizer, reference, pairs, values)
    saved = optimizer.state_dict(model)
    expected = deepcopy(saved["state"])

    def check_snapshot():
        for name, entry in saved["state"].items():
            assert entry.keys() == expected[name].keys()
            for old, new in zip(_state_arrays(expected[name]), _state_arrays(entry), strict=True):
                backend.xp.testing.assert_array_equal(old, new)

    # First the optimizer that made the snapshot continues, then one that was loaded from it.
    _step_and_compare(optimizer, reference, pairs, gradients[3])
    check_snapshot()
    saved = optimizer.state_dict(model)
    expected = deepcopy(saved["state"])
    resumed, _ = _adam_like(factory, [ref for _, ref in pairs])
    resumed.load_state_dict(saved, model)
    for values in gradients[4:]:
        _step_and_compare(resumed, reference, pairs, values)
    check_snapshot()


@pytest.mark.parametrize("factory", list(_ADAM_LIKE))
def test_adam_like_resumes_from_an_older_snapshot(lunar, precision, factory):
    # Before F4.10g weight_decay was a 0-d array and NumPy arithmetic turned the buffers
    # of a scalar parameter and the running norm into NumPy scalars.
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer, reference = _adam_like(factory, [ref for _, ref in pairs])
    model = _tiny_model(pairs)
    gradients = _random_gradients(8, (2, 2), ())
    for values in gradients[:3]:
        _step_and_compare(optimizer, reference, pairs, values)
    saved = optimizer.state_dict(model)
    if "weight_decay" in saved:
        saved["weight_decay"] = backend.xp.array(saved["weight_decay"], dtype=backend.DTYPE)
    for entry in saved["state"].values():
        for key, value in entry.items():
            if backend.device_of(value) == "cpu" and getattr(value, "shape", None) == ():
                entry[key] = np.asarray(value)[()]
    resumed, _ = _adam_like(factory, [ref for _, ref in pairs])
    resumed.load_state_dict(saved, model)
    for values in gradients[3:]:
        _step_and_compare(resumed, reference, pairs, values)


@pytest.mark.parametrize("factory", list(_ADAM_LIKE))
def test_adam_like_shared_parameter_matches_reference(lunar, precision, factory):
    model = Module()
    model.first = Dense(3)
    model.second = model.first
    x = np.random.default_rng(8).normal(size=(5, 3)).astype(backend.DTYPE)
    model.first(lunar.Tensor(x))
    params = model.parameters(with_layer=True)
    assert len(params) == 2
    # A bias of shape (1, 3) is one vector for Ranger21 and Shampoo, so the reference is flat.
    weight, bias = (
        to_torch(data, requires_grad=True) for data in (model.first.W.data, model.first.b.data.reshape(-1))
    )
    optimizer, reference = _adam_like(factory, [weight, bias])
    for _ in range(7):
        optimizer.zero_grad(params)
        weight.grad = bias.grad = None
        (model.second(model.first(lunar.Tensor(x))) ** 2).mean().backward()
        hidden = to_torch(x) @ weight.T + bias
        (hidden @ weight.T + bias).square().mean().backward()
        optimizer.step(params)
        reference.step()
        assert optimizer.state[model.first.W]["step"] == optimizer.t
        assert_close_torch(model.first.W.data, weight)
        assert_close_torch(model.first.b.data.reshape(-1), bias)


def _set_schedule(reference, lr, beta1):
    """Give the reference the rate and the momentum that a scheduler chose for this step."""
    if isinstance(reference, ShampooReference):
        reference.lr = lr
        groups = reference.adam.param_groups
    elif isinstance(reference, RangerReference):
        groups = reference.core.param_groups
        reference.decay *= lr / groups[0]["lr"]
        groups[0]["lr"] = lr
    elif isinstance(reference, torch.optim.Optimizer):
        groups = reference.param_groups
        groups[0]["lr"] = lr
    else:
        reference.lr = lr
        reference.betas = (beta1, *reference.betas[1:])
        return
    groups[0]["betas"] = (beta1, groups[0]["betas"][1])


@pytest.mark.parametrize("factory", list(_ADAM_LIKE))
def test_adam_like_one_cycle_matches_reference(lunar, precision, factory):
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, [0.125, -0.5]))
    optimizer, reference = _adam_like(factory, [ref for _, ref in pairs])
    scheduler = OneCycleLR(optimizer, "learning_rate", max_value=0.05, total_steps=8)
    name = "beta" if factory is Shampoo else "beta1"
    seen = set()
    for step, gradients in enumerate(_random_gradients(8, (2, 2), (2,))):
        scheduler.step(step)
        beta1 = float(getattr(optimizer, name))
        seen.add(beta1)
        _set_schedule(reference, float(optimizer.learning_rate), beta1)
        _step_and_compare(optimizer, reference, pairs, gradients)
    assert len(seen) > 5


def test_adabound_without_convergence_is_adam(lunar, precision):
    # gamma=0 keeps the bounds at 0 and infinity, so clipping never changes the rate.
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = AdaBound(learning_rate=0.07, beta1=0.65, beta2=0.9, gamma=0.0, epsilon=0.0)
    reference = torch.optim.Adam([pair[1]], lr=0.07, betas=_BETAS, eps=0.0)
    with np.errstate(divide="ignore"):
        for gradients in _random_gradients(6, (2, 2)):
            _step_and_compare(optimizer, reference, (pair,), gradients)


@pytest.mark.parametrize("nus", [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)], ids=str)
def test_qhadam_zero_nus_match_reference(lunar, precision, nus):
    # A weight of zero must remove a term instead of leaving its bias correction behind.
    pair = _parameter_pair(lunar, _WEIGHTS)
    optimizer = QHAdam(**_CUSTOM, nu1=nus[0], nu2=nus[1])
    reference = QHAdamReference([pair[1]], **_TORCH_CUSTOM, nus=nus)
    for gradients in _random_gradients(6, (2, 2)):
        _step_and_compare(optimizer, reference, (pair,), gradients)


def test_ranger21_steps_after_an_ema_swap(lunar, precision):
    # The swap exchanges the arrays themselves, so the next step writes into the former average.
    pair = _parameter_pair(lunar, _WEIGHTS)
    param, ref = pair
    optimizer, reference = _adam_like(Ranger21, [ref])
    for step, (gradient,) in enumerate(_random_gradients(9, (2, 2))):
        if step in (2, 5, 6):
            optimizer.swap_weights_with_ema([param])
            with torch.no_grad():
                weights = ref.clone()
                ref.copy_(reference.ema[ref])
                reference.ema[ref].copy_(weights)
        _step_and_compare(optimizer, reference, (pair,), (gradient,))
        average = optimizer.state[param]["ema"]
        assert not backend.xp.may_share_memory(average, param.data)
        assert_close_torch(average, reference.ema[ref])


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("factory", [RAdam, RAdamW, Ranger, Ranger21])
def test_rectified_step_is_accurate_in_float32(lunar, device, factory):
    # rho_t = rho_inf - 2t * beta2**t / (1 - beta2**t) subtracts two numbers near 2000 and
    # leaves about 6 at step six. In float32 this alone costs three decimal digits.
    if device == "gpu":
        lunar.use_gpu(warmup=False)
    backend.set_dtype("float32")
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    options = {}
    if factory in (Ranger, Ranger21):
        # A synchronization at step six would average the first rectified update away.
        options = dict(k=5)
    values = 0.01 * np.array(_WEIGHTS)
    param, ref = lunar.Parameter(values), torch.tensor(np.float32(values).astype("float64"), requires_grad=True)
    optimizer = factory(learning_rate=0.1, **options)
    reference = torch_factory([ref], **dict(torch_kwargs, lr=0.1, **options))
    largest = 0.0
    for step, (gradient,) in enumerate(_random_gradients(12, (2, 2)), start=1):
        param.master.grad = backend.xp.asarray(gradient, dtype="float32")
        ref.grad = torch.tensor(np.float32(gradient).astype("float64"))
        optimizer.step([param])
        reference.step()
        expected = ref.detach().numpy()
        largest = max(largest, np.abs(expected).max())
        # Decay and the update each round the weights by at most half of eps * |w|.
        error = np.abs(backend.to_device(param.data, "cpu") - expected).max()
        assert error <= step * np.finfo("float32").eps * largest, f"step {step}"


@pytest.mark.parametrize(("factory", "options", "torch_factory", "torch_options"), [
    pytest.param(Ranger21, dict(use_gc=False, use_clip=False, use_norm_loss=False), RangerReference,
                 dict(weight_decay=0.01, ema_decay=0.999), id="Ranger21"),
    pytest.param(Shampoo, dict(update_freq=1, graft="sgd"), ShampooReference, dict(eps=1e-12), id="Shampoo"),
])
def test_step_only_reads_an_unprocessed_gradient(lunar, precision, factory, options, torch_factory, torch_options):
    # Without centralization and clipping Ranger21 works on the gradient array itself, and
    # with graft="sgd" the whole step of a scalar in Shampoo is that array.
    pairs = (_parameter_pair(lunar, _WEIGHTS), _parameter_pair(lunar, -0.6))
    optimizer = factory(learning_rate=0.07, **options)
    reference = torch_factory([ref for _, ref in pairs], lr=0.07, **torch_options)
    for gradients in _random_gradients(7, (2, 2), ()):
        # Also checks that param.grad still holds the values set before the step.
        _step_and_compare(optimizer, reference, pairs, gradients)
