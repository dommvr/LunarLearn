"""Sequential, ModuleList and SharedBlock container contracts."""

import re

import numpy as np
import pytest
from torch import nn

from lunarlearn.nn.container import ModuleList, Sequential, SharedBlock
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.dropout import Dropout
from lunarlearn.nn.module import Module
from tests.helpers import assert_close_torch, to_torch


@pytest.mark.parametrize("mode", [None, "list", "dict", "both"], ids=["output-only", "list", "dict", "both"])
def test_sequential_add_and_return_activations(lunar, mode):
    layers = [
        Dense(2, activation="tanh", w_init="he", bias=False),
        Dense(2, activation="tanh", w_init="he", bias=False),
    ]
    weights = ([[0.5, 0.25, -0.5], [0.25, 0.0, 0.75]], [[0.5, -0.25], [0.75, 0.25]])
    reference = nn.Sequential()
    for i, (layer, weight) in enumerate(zip(layers, weights, strict=True)):
        weight = np.array(weight)
        layer.initialize((weight.shape[1],))
        layer.W.data[...] = weight
        linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False).double()
        linear.weight = nn.Parameter(to_torch(weight))
        reference.add_module(str(i), nn.Sequential(linear, nn.Tanh()))

    model = Sequential(layers[0])
    model.add(layers[1])
    batch = [[1.0, -0.5, 0.25], [-0.5, 0.25, 0.75]]
    x = lunar.Tensor(batch, requires_grad=True)
    ref_x = to_torch(batch, requires_grad=True)
    ref_hidden = reference[0](ref_x)
    ref_output = reference(ref_x)

    if mode is None:
        output = model(x)
    else:
        output, *activations = model(x, return_activations=True, activations_mode=mode)
        assert len(activations) == (2 if mode == "both" else 1)
        if mode in ("list", "both"):
            ordered = activations[0]
            assert isinstance(ordered, list)
            assert len(ordered) == 2
            assert_close_torch(ordered[0], ref_hidden)
            assert_close_torch(ordered[1], ref_output)
        if mode in ("dict", "both"):
            by_name = activations[-1]
            assert isinstance(by_name, dict)
            assert list(by_name) == ["dense", "dense_1"]
            assert_close_torch(by_name["dense"], ref_hidden)
            assert_close_torch(by_name["dense_1"], ref_output)

    assert_close_torch(output, ref_output)
    output.sum().backward()
    ref_output.sum().backward()
    assert_close_torch(x.grad, ref_x.grad)
    for i, layer in enumerate(layers):
        assert_close_torch(layer.W.grad, reference[i][0].weight.grad)


def test_sequential_eval_disables_dropout(lunar):
    model = Sequential(Dropout(keep_prob=0.5))
    reference = nn.Sequential(nn.Dropout(p=0.5))
    batch = [[0.5, -1.0, 2.0], [1.0, 3.0, -0.25]]

    model.eval()
    reference.eval()

    assert_close_torch(model(lunar.Tensor(batch)), reference(to_torch(batch)), rtol=0, atol=0)


@pytest.mark.parametrize("container", [Sequential, ModuleList])
def test_container_uses_numeric_parameter_names(lunar, container):
    layers = [BaseLayer(trainable=True), BaseLayer(trainable=True)]
    ref_layers = [nn.Module(), nn.Module()]
    for i, (layer, ref_layer) in enumerate(zip(layers, ref_layers, strict=True)):
        layer.W = lunar.Parameter([i + 1.0])
        ref_layer.W = nn.Parameter(to_torch([i + 1.0]))
    if container is Sequential:
        model, reference = Sequential(*layers), nn.Sequential(*ref_layers)
    else:
        model, reference = ModuleList(layers), nn.ModuleList(ref_layers)

    assert list(model.parameters()) == [layer.W for layer in layers]
    expected_names = [name for name, _ in reference.named_parameters()]
    assert list(model.named_parameters()) == list(zip(expected_names, [layer.W for layer in layers], strict=True))


def test_sequential_parameter_metadata_returns_layers(lunar):
    layer = BaseLayer(trainable=True)
    layer.W = lunar.Parameter([1.0, -0.5])
    layer.b = lunar.Parameter([0.25])
    model = Sequential(layer)

    assert list(model.parameters(with_layer=True)) == [
        {"param": layer.W, "layer": layer},
        {"param": layer.b, "layer": layer},
    ]


@pytest.mark.parametrize("container", [Sequential, ModuleList])
def test_container_module_paths_use_indices_and_deduplicate(lunar, container):
    first, second = BaseLayer(), BaseLayer()
    ref_first, ref_second = nn.Module(), nn.Module()
    if container is Sequential:
        model = Sequential(first, second, first)
        reference = nn.Sequential(ref_first, ref_second, ref_first)
    else:
        model = ModuleList([first, second, first])
        reference = nn.ModuleList([ref_first, ref_second, ref_first])

    assert list(model.modules()) == [model, first, second]
    expected_names = [name for name, _ in reference.named_modules(prefix="encoder")]
    assert list(model.named_modules(prefix="encoder")) == list(
        zip(expected_names, [model, first, second], strict=True)
    )
    for path, ref_module in reference.named_modules():
        assert reference.get_submodule(path) is ref_module
        assert model.get_submodule(path) is {"": model, "0": first, "1": second}[path]
    assert model.get_submodule("2") is first


@pytest.mark.parametrize("container", [Sequential, ModuleList])
def test_containers_omit_nontrainable_layers(lunar, container):
    frozen, active = BaseLayer(trainable=False), BaseLayer(trainable=True)
    frozen.W, active.W = lunar.Parameter([0.5]), lunar.Parameter([1.5])
    model = Sequential(frozen, active) if container is Sequential else ModuleList([frozen, active])

    assert list(model.parameters()) == [active.W]
    assert list(model.named_parameters()) == [("1.W", active.W)]


def test_module_list_append_extend_index_and_iterate(lunar):
    layers = [BaseLayer(), Module(), BaseLayer(), Module()]
    ref_layers = [nn.Module() for _ in layers]
    modules, reference = ModuleList(), nn.ModuleList()
    assert len(modules) == len(reference) == 0
    assert list(modules) == list(reference) == []

    modules.append(layers[0])
    reference.append(ref_layers[0])
    assert len(modules) == len(reference) == 1
    assert modules[0] is layers[0]

    modules.extend(layers[1:])
    reference.extend(ref_layers[1:])
    assert len(modules) == len(reference)
    assert list(modules) == layers
    assert reference[-1] is ref_layers[-1]
    assert modules[-1] is layers[-1]
    assert list(modules[1:3]) == layers[1:3]
    with pytest.raises(IndexError):
        modules[4]


@pytest.mark.parametrize("container", [Sequential, ModuleList])
def test_empty_container_forward_preserves_input(lunar, container):
    x = lunar.Tensor(np.empty((0, 2)))
    output = container()(x)
    assert output.shape == (0, 2)
    np.testing.assert_array_equal(output.data, x.data)


def test_module_list_forward_and_shared_block_delegate_in_order(lunar):
    class Scale(BaseLayer):
        def forward(self, x, *, gain):
            return x * gain

    class Shift(Module):
        def forward(self, x, *, gain):
            return x + gain

    scale = Scale()
    model = ModuleList([SharedBlock(scale), Shift(), SharedBlock(scale)])
    x = [[0.5, -2.0]]
    gain = 3.0
    assert_close_torch(model(lunar.Tensor(x), gain=gain), (to_torch(x) * gain + gain) * gain)


def test_module_list_freeze_and_unfreeze_all_layer_parameters(lunar):
    first, second = BaseLayer(trainable=True), BaseLayer(trainable=True)
    first.W = lunar.Parameter([0.5])
    first.offset = lunar.Parameter([0.25])
    second.gain = lunar.Parameter([1.5])
    model = ModuleList([first, second])
    params = [first.W, first.offset, second.gain]

    model.freeze()
    assert all(param.frozen for param in params)
    model.unfreeze()
    assert all(not param.frozen for param in params)


@pytest.mark.xfail(strict=True, reason="K-307", raises=AssertionError)
def test_module_list_repr_includes_child_indices_and_nested_classes(lunar):
    model = ModuleList([ModuleList([Dropout()]), Dense(2, activation="tanh", w_init="he", bias=False)])

    representation = repr(model)

    assert re.search(r"\(0\):\s+ModuleList\b", representation)
    assert re.search(r"\(0\):\s+Dropout\b", representation)
    assert re.search(r"\(1\):\s+Dense\b", representation)


@pytest.mark.xfail(strict=True, reason="K-308", raises=AttributeError)
def test_shared_block_accepts_sequential_and_preserves_parameter_paths(lunar):
    layer = BaseLayer(trainable=True)
    layer.W = lunar.Parameter([0.5])
    ref_layer = nn.Module()
    ref_layer.W = nn.Parameter(to_torch([0.5]))
    reference = nn.Module()
    reference.block = nn.Sequential(ref_layer)
    block = Sequential(layer)

    model = SharedBlock(block)

    assert model.block is block
    assert list(model.named_parameters()) == [(name, layer.W) for name, _ in reference.named_parameters()]
