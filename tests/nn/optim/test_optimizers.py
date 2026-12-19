"""Optimizer updates against independent PyTorch CPU references."""

import numpy as np
import pytest
import torch

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.conv_nd import Conv2D
from lunarlearn.nn.layers.conv_transpose_nd import Conv2DTranspose
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import (
    AdaNorm, Adan, Lion, QHAdam, QHAdamW, Ranger, Ranger21,
    LAMB, SGD, AdaBound, AdaDelta, AdaGrad, Adam, AdamW, Nadam, RAdam, RAdamW, RMSProp, SGDMomentum,
)
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler
from tests.helpers import assert_close_torch, to_torch
from tests.helpers.optimizers import (
    AdaBoundReference, AdaNormReference, AdanReference, LAMBReference,
    LionReference, QHAdamReference, RangerReference,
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


@pytest.mark.parametrize(_COLUMNS, _ADAPTIVE_CASES + _CUSTOM_CASES)
def test_adaptive_six_steps(lunar, factory, kwargs, torch_factory, torch_kwargs):
    _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=6)


@pytest.mark.parametrize(_COLUMNS, _default_rows())
def test_adaptive_alternating_gradient(lunar, factory, kwargs, torch_factory, torch_kwargs):
    _adaptive_history(lunar, factory, kwargs, torch_factory, torch_kwargs, steps=6, alternate=True)


@pytest.mark.gpu
@pytest.mark.parametrize(_COLUMNS, _ADAPTIVE_CASES + _CUSTOM_CASES)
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


@pytest.mark.parametrize("factory,enabled", [
    pytest.param(factory, enabled)
    for factory in _DEFAULTS
    for enabled in (True, False)
])
def test_adaptive_zero_gradient_decay(lunar, factory, enabled):
    param, ref = _parameter_pair(lunar, _WEIGHTS)
    if factory in _DECAY_ARG:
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


@pytest.mark.parametrize("factory", list(_DEFAULTS))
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
