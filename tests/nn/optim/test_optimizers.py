"""Optimizer updates against independent PyTorch CPU references."""

import numpy as np
import pytest
import torch

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.module import Module
from lunarlearn.nn.optim.optimizers import (
    LAMB, SGD, AdaBound, AdaDelta, AdaGrad, Adam, AdamW, Nadam, RAdam, RAdamW, RMSProp, SGDMomentum,
)
from tests.helpers import assert_close_torch, to_torch
from tests.helpers.optimizers import AdaBoundReference, LAMBReference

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


def _default_rows():
    return [
        pytest.param(factory, {}, reference, options, id=factory.__name__.lower())
        for factory, (reference, options) in _DEFAULTS.items()
    ]


# At beta2=0.999, rho_5 is 4.996 and rho_6 is 5.994.
_ADAPTIVE_CASES = _default_rows()
_CUSTOM_CASES = [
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
    if factory in (RMSProp, RAdamW):
        optimizer = factory(learning_rate=0.1, weight_decay=0.5)
        if not enabled:
            optimizer.enable_weight_decay = False
    else:
        param.weight_decay = 0.5
        optimizer = factory(learning_rate=0.1)
        optimizer.enable_weight_decay = enabled
    param.master.grad = np.zeros_like(param.data)
    optimizer.step([param])
    assert_close_torch(param.data, ref * (0.95 if enabled else 1.0))


@pytest.mark.parametrize("factory", [
    pytest.param(factory)
    for factory in _DEFAULTS
])
def test_adaptive_decay_uses_old_weights(lunar, factory):
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    param, ref = pair
    layer.weight_decay = 0.5
    options = {"weight_decay": 0.2} if factory in (RMSProp, RAdamW) else {}
    optimizer = factory(learning_rate=0.1, **options)
    optimizer.enable_weight_decay = True
    options = dict(torch_kwargs, lr=0.1)
    if factory is RAdamW:
        options["weight_decay"] = 0
    reference = torch_factory([ref], **options)
    _set_gradients((pair,), (_GRADIENTS[0],))
    optimizer.step(model.parameters(with_layer=True))
    old = ref.detach().clone()
    reference.step()
    # LAMB's trust ratio also uses the original weight norm.
    assert_close_torch(param.data, ref - 0.1 * 0.5 * old)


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


@pytest.mark.parametrize("factory", _DEFAULTS.keys())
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
@pytest.mark.parametrize("factory", _DEFAULTS.keys())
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
@pytest.mark.parametrize("factory", _DEFAULTS.keys())
@pytest.mark.parametrize("owner", ["parameter", "layer"])
def test_adaptive_frozen_steps_leave_no_state(lunar, factory, owner):
    torch_factory, torch_kwargs = _DEFAULTS[factory]
    model, layer, pair = _layer_parameter(lunar, _WEIGHTS)
    param, ref = pair
    holder = param if owner == "parameter" else layer
    layer.weight_decay = 0.5
    optimizer = factory(learning_rate=0.1)
    optimizer.enable_weight_decay = True
    options = dict(torch_kwargs, lr=0.1)
    if factory is RAdamW:
        options["weight_decay"] = 0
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
        with torch.no_grad():
            # D-063: decay the old weights by lr * wd next to the update.
            ref.sub_(0.1 * 0.5 * old)
        assert param.data is data
        assert_close_torch(param.data, ref)
