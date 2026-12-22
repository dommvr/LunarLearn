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


def test_module_list_repr_includes_child_indices_and_nested_classes(lunar):
    model = ModuleList([ModuleList([Dropout()]), Dense(2, activation="tanh", w_init="he", bias=False)])

    representation = repr(model)

    assert re.search(r"\(0\):\s+ModuleList\b", representation)
    assert re.search(r"\(0\):\s+Dropout\b", representation)
    assert re.search(r"\(1\):\s+Dense\b", representation)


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


# =====================================================================
# Own penalties of ModuleList (K-639, D-136 point 3)
# =====================================================================

@pytest.mark.xfail(strict=True, reason="K-639")
def test_module_list_activity_penalty_on_own_output(lunar):
    from lunarlearn.nn.regularizers import Activity

    layer = Dense(2, bias=False)
    layer.initialize((2,))
    layer.W.data[...] = np.eye(2)
    model = ModuleList([layer])
    model.activity_regularizer = Activity(0.5, mode="l2")
    x = [[2.0, 2.0]]
    w = to_torch(np.eye(2), requires_grad=True)
    # 0.5 * mean([[2, 2]]^2) = 2
    expected = 0.5 * nn.functional.linear(to_torch(x), w).square().mean()

    model(lunar.Tensor(x))
    penalty, = model.pop_activity_penalties()
    assert_close_torch(penalty, expected, rtol=1e-12, atol=0)
    assert penalty.item() == 2.0
    penalty.backward()
    expected.backward()
    assert_close_torch(layer.W.grad, w.grad, rtol=1e-12, atol=0)


@pytest.mark.xfail(strict=True, reason="K-639")
def test_module_list_penalty_keeps_extra_arguments_for_every_child(lunar):
    from lunarlearn.nn.regularizers import Activity

    class Scale(BaseLayer):
        def forward(self, x, *, gain):
            return x * gain

    class Shift(Module):
        def forward(self, x, *, gain):
            return x + gain

    scale = Scale()
    scale.activity_regularizer = Activity(0.25, mode="l1")
    model = ModuleList([SharedBlock(scale), Shift(), SharedBlock(scale)])
    model.activity_regularizer = Activity(0.5, mode="l2")
    x = [[0.5, -2.0]]
    gain = 3.0
    first = to_torch(x) * gain
    out = (first + gain) * gain

    output = model(lunar.Tensor(x), gain=gain)
    assert_close_torch(output, out)
    # Two calls of the shared child and one call of the list, each penalized once.
    penalties = model.pop_activity_penalties()
    expected = [0.25 * first.abs().mean(), 0.25 * ((first + gain) * gain).abs().mean(), 0.5 * out.square().mean()]
    assert sorted(p.item() for p in penalties) == pytest.approx(sorted(e.item() for e in expected), rel=1e-12)


def _penalized_list(lam, mode, weight, nested):
    from lunarlearn.nn.regularizers import L2, Activity

    layer = Dense(2, bias=False)
    layer.initialize((2,))
    container = ModuleList([layer])
    container.activity_regularizer = Activity(lam, mode=mode)
    container.regularizer = L2(weight)
    return container, (Sequential(container) if nested else container)


@pytest.mark.xfail(strict=True, reason="K-639")
@pytest.mark.parametrize("via", ["dict", "file"])
@pytest.mark.parametrize("nested", [False, True], ids=["list", "nested"])
def test_module_list_state_restores_own_penalties(lunar, tmp_path, via, nested):
    from lunarlearn.utils.state_file import load, save

    _, source = _penalized_list(0.5, "l2", 0.07, nested)
    target_list, target = _penalized_list(0.125, "l1", 0.01, nested)
    activity, weight = target_list.activity_regularizer, target_list.regularizer
    state = source.state_dict()
    own = state["0"] if nested else state
    assert own["activity_regularizer"]["lam"] == 0.5
    assert own["activity_regularizer"]["mode"] == "l2"
    assert own["regularizer"]["lam"] == 0.07
    assert "_activity_penalties" not in own
    if via == "file":
        path = tmp_path / "list.npz"
        save(state, path)
        state = load(path)

    assert target.load_state_dict(state) == ([], [])
    assert target_list.activity_regularizer is activity and target_list.regularizer is weight
    assert (activity.lam, activity.mode, weight.lam) == (0.5, "l2", 0.07)


@pytest.mark.parametrize("missing", [
    pytest.param("activity_regularizer", marks=pytest.mark.xfail(strict=True, reason="K-639")),
    pytest.param("regularizer", marks=pytest.mark.xfail(strict=True, reason="K-639")),
    "both",
])
def test_module_list_state_without_own_penalty_loads_as_before(lunar, missing):
    # Snapshots saved before D-136 have no penalties of the list itself (D-123).
    from lunarlearn.nn.regularizers import L2, Activity

    layer = Dense(2, bias=False)
    layer.initialize((2,))
    source = ModuleList([layer])
    if missing != "activity_regularizer":
        source.activity_regularizer = Activity(0.5, mode="l2")
    if missing != "regularizer":
        source.regularizer = L2(0.07)
    if missing == "both":
        source.activity_regularizer = source.regularizer = None
    target, _ = _penalized_list(0.125, "l1", 0.01, nested=False)
    state = source.state_dict()
    assert missing == "both" or missing not in state

    assert target.load_state_dict(state, strict=True) == ([], [])
    activity, weight = target.activity_regularizer, target.regularizer
    expected_activity = (0.125, "l1") if missing in ("activity_regularizer", "both") else (0.5, "l2")
    expected_weight = 0.01 if missing in ("regularizer", "both") else 0.07
    assert (activity.lam, activity.mode) == expected_activity
    assert weight.lam == expected_weight
    np.testing.assert_array_equal(target[0].W.data, layer.W.data)
