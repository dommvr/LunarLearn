"""BaseLayer lifecycle, independent state snapshots and model inspection."""

import re

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.dropout import Dropout
from lunarlearn.nn.module import Module
from tests.helpers import assert_close_torch, to_torch


_WEIGHTS = [[0.25, 0.5, -0.75], [-0.5, 0.125, 0.25]]
_BATCH = [[0.5, -1.0, 0.25], [-0.5, 0.75, 1.0]]


def _dense():
    return Dense(2, activation="tanh", w_init="he", bias=False)


def _torch_dense(batch):
    linear = nn.Linear(3, 2, bias=False).double()
    linear.weight = nn.Parameter(to_torch(_WEIGHTS))
    return torch.tanh(linear(to_torch(batch))), linear.weight


@pytest.fixture
def initialized_dense(lunar):
    layer = _dense()
    layer.initialize((3,))
    layer.W.data[...] = _WEIGHTS
    return layer


@pytest.mark.parametrize(
    "initialized",
    [
        pytest.param(True, id="initialized"),
        pytest.param(False, id="lazy"),
    ],
)
def test_loaded_sequential_state_is_used_on_first_forward(lunar, initialized):
    source_layer, target_layer = _dense(), _dense()
    source = Sequential(source_layer)
    target = Sequential(target_layer)
    source_layer.initialize((3,))
    source_layer.W.data[...] = _WEIGHTS
    if initialized:
        target_layer.initialize((3,))
        target_layer.W.data.fill(0)
    else:
        assert not target_layer.is_initialized()
    expected, _ = _torch_dense(_BATCH)
    batch = lunar.Tensor(_BATCH)

    target.load_state_dict(source.state_dict())
    result = target(batch)

    assert_close_torch(result, expected)
    np.testing.assert_array_equal(result.data, source(batch).data)
    assert target_layer.is_initialized()
    assert target_layer.W is not source_layer.W
    assert not np.shares_memory(target_layer.W.data, source_layer.W.data)


def test_lazy_load_copies_weights_before_first_forward(lunar, initialized_dense):
    target = _dense()
    state = initialized_dense.state_dict()
    expected, ref_weight = _torch_dense(_BATCH)

    target.load_state_dict(state)
    assert not target.is_initialized()
    state["W"]["master_data"].fill(0)
    output = target(lunar.Tensor(_BATCH))

    assert_close_torch(target.W.data, ref_weight)
    assert_close_torch(output, expected)


def test_lazy_snapshot_can_be_loaded_into_a_third_layer(lunar, initialized_dense):
    source, pending, target = initialized_dense, _dense(), _dense()
    batch = lunar.Tensor(_BATCH)
    expected, _ = _torch_dense(_BATCH)

    pending.load_state_dict(source.state_dict())
    target.load_state_dict(pending.state_dict())
    assert not pending.is_initialized()
    assert not target.is_initialized()

    result = target(batch)

    assert_close_torch(result, expected)
    np.testing.assert_array_equal(result.data, source(batch).data)


def test_state_snapshot_survives_weight_step_and_gradient_update(lunar):
    source, target = _dense(), _dense()
    source.initialize((3,))
    target.initialize((3,))
    source.W.data[...] = _WEIGHTS
    batch = lunar.Tensor(_BATCH)
    expected, ref_weight = _torch_dense(_BATCH)
    expected.sum().backward()
    source(batch).sum().backward()
    assert_close_torch(source.W.grad, ref_weight.grad)

    state = source.state_dict()
    rate = 0.1
    source.W.data[...] -= rate * source.W.grad
    assert_close_torch(source.W.data, ref_weight - rate * ref_weight.grad)
    source.W.grad.fill(0)
    target.load_state_dict(state)

    assert_close_torch(target.W.data, ref_weight)
    assert_close_torch(target.W.grad, ref_weight.grad)
    assert_close_torch(target(batch), expected)
    assert not np.shares_memory(target.W.data, source.W.data)
    assert not np.shares_memory(target.W.grad, source.W.grad)


@pytest.mark.gpu
def test_sequential_state_loads_between_cpu_and_gpu_in_both_directions(lunar, gpu):
    expected, ref_weight = _torch_dense(_BATCH)
    expected.sum().backward()
    for source_device, target_device in (("gpu", "cpu"), ("cpu", "gpu")):
        if source_device == "gpu":
            lunar.use_gpu(warmup=False)
        else:
            lunar.use_cpu()
        source_layer = _dense()
        source = Sequential(source_layer)
        source_layer.initialize((3,))
        source_layer.W.data[...] = np.array(_WEIGHTS) if source_device == "cpu" else gpu.asarray(_WEIGHTS)
        source(lunar.Tensor(_BATCH)).sum().backward()
        state = source.state_dict()

        if target_device == "gpu":
            lunar.use_gpu(warmup=False)
        else:
            lunar.use_cpu()
        target_layer = _dense()
        target = Sequential(target_layer)
        target_layer.initialize((3,))
        target_layer.W.data.fill(0)
        target.load_state_dict(state)
        result = target(lunar.Tensor(_BATCH))

        xp = gpu if target_device == "gpu" else np
        assert target_layer.W.master.device == result.device == target_device
        assert isinstance(target_layer.W.data, xp.ndarray)
        assert isinstance(target_layer.W.grad, xp.ndarray)
        assert_close_torch(target_layer.W.data, ref_weight)
        assert_close_torch(target_layer.W.grad, ref_weight.grad)
        assert_close_torch(result, expected)


def test_set_param_applies_settings_when_dense_initializes(lunar):
    layer = _dense()
    assert not layer.is_initialized()
    assert layer.set_param("W", lr_scale=0.25) is layer
    layer.set_param("W", decay_exempt=True)

    layer(lunar.Tensor(_BATCH))

    assert layer.is_initialized()
    assert layer.W.lr_scale == 0.25
    assert layer.W.decay_exempt is True


@pytest.mark.parametrize(
    "child",
    [
        pytest.param(BaseLayer, id="layer"),
        pytest.param(Module, id="module"),
    ],
)
def test_freeze_and_unfreeze_include_custom_and_child_parameters(lunar, child):
    layer = BaseLayer(trainable=True)
    layer.W = lunar.Parameter([0.75])
    layer.b = lunar.Parameter([0.25])
    layer.offset = lunar.Parameter([-0.5])
    layer.child = BaseLayer(trainable=True) if child is BaseLayer else Module()
    layer.child.scale = lunar.Parameter([2.0, 3.0])
    params = [layer.W, layer.b, layer.offset, layer.child.scale]

    layer.freeze()
    assert all(param.frozen for param in params)
    layer.unfreeze()
    assert all(not param.frozen for param in params)


@pytest.fixture
def inspection_model(lunar, kind):
    layer = BaseLayer(trainable=True)
    reference = nn.Module()
    layer.offset = lunar.Parameter([0.25, -0.5])
    layer.gain = lunar.Parameter([[1.0, 2.0], [3.0, 4.0]])
    reference.offset = nn.Parameter(to_torch([0.25, -0.5]))
    reference.gain = nn.Parameter(to_torch([[1.0, 2.0], [3.0, 4.0]]))
    if kind == "module":
        holder, ref_holder = Module(), nn.Module()
        holder.direct = lunar.Parameter([2.0])
        ref_holder.direct = nn.Parameter(to_torch([2.0]))
        holder.layer, ref_holder.layer = layer, reference
        return holder, ref_holder
    if kind == "sequential":
        return Sequential(layer), nn.Sequential(reference)
    return layer, reference


@pytest.mark.parametrize(
    "kind",
    [
        "layer",
        pytest.param("module"),
        pytest.param("sequential"),
    ],
)
def test_repr_includes_model_class(inspection_model):
    model, _ = inspection_model
    assert type(model).__name__ in repr(model)


@pytest.mark.parametrize("kind", ["layer", "module", "sequential"])
def test_count_parameters_matches_torch_numel(inspection_model):
    model, reference = inspection_model
    assert model.count_parameters() == sum(p.numel() for p in reference.parameters())


@pytest.mark.parametrize("as_dict", [True, False], ids=["dict", "printed"])
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("layer"),
        pytest.param("module"),
        pytest.param("sequential"),
    ],
)
def test_summary_reports_matching_parameter_count(inspection_model, as_dict, capsys):
    model, reference = inspection_model
    expected = sum(p.numel() for p in reference.parameters())
    summary = model.summary(as_dict=True) if as_dict else model.summary()

    if as_dict:
        assert summary["total_params"] == expected
        assert summary["trainable_params"] == expected
        assert summary["non_trainable_params"] == 0
    else:
        assert summary is None
        assert f"Total params: {expected}" in " ".join(capsys.readouterr().out.split())


def test_sequential_summary_infers_output_shape(lunar):
    model = Sequential(_dense())
    expected, weight = _torch_dense([[0.0, 0.0, 0.0]])

    summary = model.summary(input_shape=(3,), as_dict=True)

    assert summary["total_params"] == weight.numel()
    assert tuple(summary["layers"][-1]["output_shape"]) == tuple(expected.shape)


def test_summary_restores_each_modules_training_mode(lunar):
    active, inactive = _dense(), Dropout(keep_prob=0.5)
    nested = Sequential(inactive)
    model = Sequential(active, nested)
    model.train()
    inactive.eval()

    model.summary(input_shape=(3,), as_dict=True)

    assert (model.training, active.training, nested.training, inactive.training) == (
        True, True, True, False,
    )


@pytest.mark.parametrize("kind", ["module"])
def test_parameter_counts_include_disabled_layers_and_frozen_weights(lunar, inspection_model):
    model, reference = inspection_model
    model.disabled = BaseLayer(trainable=False)
    model.disabled.W = lunar.Parameter([1.0, 2.0, 3.0])
    model.layer.gain.frozen = True
    reference.disabled = nn.Module()
    reference.disabled.W = nn.Parameter(to_torch([1.0, 2.0, 3.0]), requires_grad=False)
    reference.layer.gain.requires_grad_(False)
    total = sum(param.numel() for param in reference.parameters())
    trainable = sum(param.numel() for param in reference.parameters() if param.requires_grad)

    assert model.count_parameters() == total
    summary = model.summary(as_dict=True)

    assert summary["total_params"] == total
    assert summary["trainable_params"] == trainable
    assert summary["non_trainable_params"] == total - trainable


@pytest.mark.xfail(strict=True, reason="K-303", raises=AssertionError)
def test_lazy_sequential_weights_receive_gradients_after_summary(lunar):
    layer = _dense()
    model = Sequential(layer)

    assert not layer.is_initialized()
    model.summary(input_shape=(3,), as_dict=True)
    layer.W.data[...] = _WEIGHTS
    batch = lunar.Tensor(_BATCH, requires_grad=True)
    expected, ref_weight = _torch_dense(_BATCH)

    output = model(batch)
    assert_close_torch(output, expected)
    output.sum().backward()
    expected.sum().backward()

    assert layer.W.grad is not None
    assert_close_torch(layer.W.grad, ref_weight.grad)


@pytest.mark.xfail(strict=True, reason="K-307", raises=AssertionError)
def test_base_layer_repr_includes_named_children_and_nested_classes(lunar):
    model = BaseLayer()
    model.stage = BaseLayer()
    model.stage.dropout = Dropout()
    model.projection = _dense()

    representation = repr(model)

    assert re.search(r"\(stage\):\s+BaseLayer\b", representation)
    assert re.search(r"\(dropout\):\s+Dropout\b", representation)
    assert re.search(r"\(projection\):\s+Dense\b", representation)
