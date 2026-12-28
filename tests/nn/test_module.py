"""Module traversal, parameter ownership and state across model instances."""

import re

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.nn.container import ModuleList, Sequential, SharedBlock
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.batchnorm import BatchNorm
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.module import Module
from lunarlearn.nn.normalization import WeightNorm
from tests.helpers import assert_close_torch, to_torch


@pytest.fixture
def module_tree(lunar):
    model = Module()
    reference = nn.Module()

    def layer_pair():
        layer = BaseLayer(trainable=True)
        ref_layer = nn.Module()
        weight = [[0.5, -0.75]]
        layer.W = lunar.Parameter(weight)
        ref_layer.W = nn.Parameter(to_torch(weight))
        return layer, ref_layer

    model.offset = lunar.Parameter([0.25])
    reference.offset = nn.Parameter(to_torch([0.25]))
    model.head, reference.head = layer_pair()

    model.stage, reference.stage = Module(), nn.Module()
    first, ref_first = layer_pair()
    second, ref_second = layer_pair()
    model.stage.branches = [first, second]
    reference.stage.branches = nn.ModuleList([ref_first, ref_second])

    encoded, ref_encoded = layer_pair()
    model.encoder = Sequential(encoded)
    reference.encoder = nn.Sequential(ref_encoded)
    listed, ref_listed = layer_pair()
    model.blocks = ModuleList([listed])
    reference.blocks = nn.ModuleList([ref_listed])

    shared, ref_shared = layer_pair()
    model.shared = SharedBlock(shared)
    reference.shared = nn.Module()
    reference.shared.block = ref_shared
    model.alias = model.shared.block
    reference.alias = reference.shared.block

    model.wrapper, reference.wrapper = layer_pair()
    model.wrapper.child, reference.wrapper.child = Module(), nn.Module()
    model.wrapper.child.leaf, reference.wrapper.child.leaf = layer_pair()

    objects = {
        "": model,
        "head": model.head,
        "stage": model.stage,
        "stage.branches.0": first,
        "stage.branches.1": second,
        "encoder": model.encoder,
        "encoder.0": encoded,
        "blocks": model.blocks,
        "blocks.0": listed,
        "shared": model.shared,
        "shared.block": shared,
        "wrapper": model.wrapper,
        "wrapper.child": model.wrapper.child,
        "wrapper.child.leaf": model.wrapper.child.leaf,
    }
    return model, reference, objects


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_training_mode_reaches_whole_tree(module_tree, mode):
    model, reference, objects = module_tree
    # Start every object in the opposite mode so a missed child is observable.
    initial_training = mode == "eval"
    for obj in objects.values():
        obj.training = initial_training
    reference.train(initial_training)

    getattr(model, mode)()
    getattr(reference, mode)()

    for name, obj in objects.items():
        assert obj.training is reference.get_submodule(name).training, name


@pytest.mark.parametrize("collection", ["parameters", "named_parameters"])
def test_parameters_follow_declaration_order_in_nested_tree(module_tree, collection):
    model, reference, objects = module_tree
    names = [name for name, _ in reference.named_parameters()]
    expected = []
    for name in names:
        path, _, attribute = name.rpartition(".")
        expected.append(getattr(objects[path], attribute))

    result = list(getattr(model, collection)())
    if collection == "named_parameters":
        assert [name for name, _ in result] == names
        result = [param for _, param in result]
    assert [id(param) for param in result] == [id(param) for param in expected]


@pytest.mark.parametrize("prefix", ["", "model"])
def test_parameter_metadata_identifies_owning_layer(module_tree, prefix):
    model, reference, objects = module_tree
    unprefixed_names = [name for name, _ in reference.named_parameters()]
    expected_names = [name for name, _ in reference.named_parameters(prefix=prefix)]
    named = list(model.named_parameters(prefix=prefix, with_layer=True))
    assert [name for name, _ in named] == expected_names
    payloads = [payload for _, payload in named]

    assert list(model.parameters(with_layer=True)) == payloads
    for name, payload in zip(unprefixed_names, payloads, strict=True):
        path, _, attribute = name.rpartition(".")
        assert set(payload) == {"param", "layer"}
        assert payload["param"] is getattr(objects[path], attribute)
        assert payload["layer"] is (objects[path] if path else None)


def test_parameter_paths_resolve_to_their_owners(module_tree):
    model, reference, objects = module_tree
    for name, _ in reference.named_parameters():
        path, _, _ = name.rpartition(".")
        assert model.get_submodule(path) is objects[path]


def test_tuple_children_have_parameter_paths_and_enter_eval_mode(module_tree):
    model, reference, objects = module_tree
    model.stage.branches = tuple(model.stage.branches)

    assert [name for name, _ in model.named_parameters()] == [
        name for name, _ in reference.named_parameters()
    ]
    model.eval()
    reference.eval()
    for i, ref_layer in enumerate(reference.stage.branches):
        path = f"stage.branches.{i}"
        layer = model.get_submodule(path)
        assert layer is objects[path]
        assert layer.training is ref_layer.training


@pytest.mark.parametrize("kind", [Module, BaseLayer], ids=["module", "layer"])
def test_nested_lists_include_child_parameters_modules_and_modes(lunar, kind):
    model = kind(trainable=True) if kind is BaseLayer else kind()
    first, second = BaseLayer(trainable=True), BaseLayer(trainable=True)
    first.W, second.W = lunar.Parameter([0.5]), lunar.Parameter([1.5])
    model.g = [[first], [second]]
    reference = nn.Module()
    ref_first, ref_second = nn.Module(), nn.Module()
    ref_first.W = nn.Parameter(to_torch([0.5]))
    ref_second.W = nn.Parameter(to_torch([1.5]))
    reference.g = nn.ModuleList([nn.ModuleList([ref_first]), nn.ModuleList([ref_second])])

    names = [name for name, _ in reference.named_parameters()]
    assert list(model.named_parameters()) == list(zip(names, [first.W, second.W], strict=True))
    # Plain Python lists do not add module nodes to the tree.
    assert list(model.modules()) == [model, first, second]
    model.eval()
    reference.eval()
    assert model.training is reference.training
    assert first.training is ref_first.training
    assert second.training is ref_second.training


@pytest.fixture
def tied_layers(lunar):
    class Scale(BaseLayer):
        def __init__(self, weight):
            super().__init__(trainable=True)
            self.W = weight

        def forward(self, x):
            return x * self.W.to_compute()

    model, reference = Module(), nn.Module()
    values = [0.5, -0.25]
    weight = lunar.Parameter(values)
    ref_weight = nn.Parameter(to_torch(values))
    model.first, model.second = Scale(weight), Scale(weight)
    reference.first, reference.second = nn.Module(), nn.Module()
    reference.first.W = reference.second.W = ref_weight
    return model, reference


def test_shared_parameter_accumulates_gradient_from_both_uses(lunar, tied_layers):
    model, reference = tied_layers
    batch = [[1.0, -2.0], [3.0, 0.25]]
    x = lunar.Tensor(batch, requires_grad=True)
    ref_x = to_torch(batch, requires_grad=True)

    actual = model.second(model.first(x))
    expected = (ref_x * reference.first.W) * reference.second.W
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(actual, expected)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(model.first.W.grad, reference.first.W.grad)


def test_two_layers_share_one_parameter(tied_layers):
    model, reference = tied_layers
    weight = model.first.W
    assert list(model.parameters()) == [weight]
    assert list(model.named_parameters()) == [(name, weight) for name, _ in reference.named_parameters()]


def test_parameters_omit_nontrainable_layers(lunar):
    model = Module()
    model.disabled = BaseLayer(trainable=False)
    model.disabled.W = lunar.Parameter([1.0])
    model.enabled = BaseLayer(trainable=True)
    model.enabled.W = lunar.Parameter([2.0])

    assert list(model.parameters()) == [model.enabled.W]
    assert list(model.named_parameters()) == [("enabled.W", model.enabled.W)]


def _weighted_layer(lunar, value=1.0, trainable=True):
    layer = BaseLayer(trainable=trainable)
    layer.W = lunar.Parameter([value])
    return layer


@pytest.mark.parametrize("prefix", ["", "net"])
def test_nested_sequences_have_parameter_paths(lunar, prefix):
    a, b, c, d = (_weighted_layer(lunar) for _ in range(4))
    scale, bias = lunar.Parameter([0.5]), lunar.Parameter([0.25])
    model = Module()
    # Parameters may lie next to modules, other items keep their index,
    # and a repeated layer or weight keeps only its first path.
    model.stages = [(a, [b, 3, scale]), None, [[c], b, scale]]
    model.bias = bias
    model.tail = (a, d, bias)

    expected = [
        ("stages.0.0.W", a.W), ("stages.0.1.0.W", b.W), ("stages.0.1.2", scale),
        ("stages.2.0.0.W", c.W), ("bias", bias), ("tail.1.W", d.W),
    ]
    start = f"{prefix}." if prefix else ""
    assert model.named_parameters(prefix=prefix) == [(start + name, param) for name, param in expected]
    layers = [a, b, None, c, None, d]
    assert model.parameters(with_layer=True) == [
        {"param": param, "layer": layer} for (_, param), layer in zip(expected, layers, strict=True)
    ]


def test_parameters_end_at_sequence_cycles(lunar):
    model, first, last = Module(), _weighted_layer(lunar), _weighted_layer(lunar)
    items = [first]
    items.extend([items, (items, model), last])
    model.items = items
    first.parent = model

    assert model.named_parameters() == [("items.0.W", first.W), ("items.3.W", last.W)]
    assert first.named_parameters() == [("W", first.W), ("parent.items.3.W", last.W)]


def test_child_holding_its_own_list_names_sibling_parameters_first(lunar):
    model, first, last = Module(), _weighted_layer(lunar), _weighted_layer(lunar)
    model.items = [first, last]
    first.siblings = model.items
    first.offset = lunar.Parameter([0.0])

    # The depth-first walk reaches last through first, before offset and before index 1 of items.
    assert model.named_parameters() == [
        ("items.0.W", first.W), ("items.0.siblings.1.W", last.W), ("items.0.offset", first.offset),
    ]


def test_parameters_reflect_later_changes(lunar):
    model, first, second = Module(), _weighted_layer(lunar), _weighted_layer(lunar)
    model.items = [first]
    assert model.named_parameters() == [("items.0.W", first.W)]

    model.items.append(second)
    first.b = lunar.Parameter([0.0])
    model.scale = lunar.Parameter([2.0])
    assert model.named_parameters() == [
        ("items.0.W", first.W), ("items.0.b", first.b), ("items.1.W", second.W), ("scale", model.scale),
    ]
    first.trainable = False
    del model.scale
    assert model.named_parameters() == [("items.1.W", second.W)]


def test_nontrainable_layer_hides_its_children(lunar):
    model = Module()
    model.disabled = _weighted_layer(lunar, trainable=False)
    model.disabled.child = _weighted_layer(lunar)
    model.disabled.blocks = [Sequential(_weighted_layer(lunar))]
    model.active = _weighted_layer(lunar)

    assert model.named_parameters() == [("active.W", model.active.W)]
    assert model.disabled.parameters() == []
    # Counting and module paths ignore trainable: four weights of size 1.
    assert model.count_parameters() == 4
    assert [name for name, _ in model.named_modules()] == [
        "", "disabled", "disabled.child", "disabled.blocks.0", "disabled.blocks.0.0", "active",
    ]


def test_layer_under_nontrainable_parent_is_found_through_another_path(lunar):
    model, shared = Module(), _weighted_layer(lunar)
    model.disabled = _weighted_layer(lunar, trainable=False)
    model.disabled.child = shared
    model.active = _weighted_layer(lunar)
    model.active.child = shared

    assert model.named_parameters() == [("active.W", model.active.W), ("active.child.W", shared.W)]
    assert model.count_parameters() == 3


def test_weight_norm_scale_follows_its_weight(lunar):
    first, second = _weighted_layer(lunar, 3.0), _weighted_layer(lunar, 4.0)
    model = Module()
    model.blocks = [first, second]
    first.b = lunar.Parameter([0.0])
    scale = WeightNorm(first.W).g
    second.V = first.W

    expected = [
        ("blocks.0.W", first.W, first), ("blocks.0.W.norm.g", scale, first),
        ("blocks.0.b", first.b, first), ("blocks.1.W", second.W, second),
    ]
    assert model.named_parameters() == [(name, param) for name, param, _ in expected]
    assert model.named_parameters(with_layer=True) == [
        (name, {"param": param, "layer": layer}) for name, param, layer in expected
    ]
    assert model.count_parameters() == 4


def test_modules_collect_each_object_once_and_paths_round_trip(module_tree):
    model, reference, objects = module_tree
    # PyTorch registers the reference list itself; a Python list has no module node.
    expected_paths = {name for name, _ in reference.named_modules()} - {"stage.branches"}
    named = list(model.named_modules())
    modules = list(model.modules())

    assert len(named) == len(modules) == len(expected_paths)
    assert {name for name, _ in named} == expected_paths
    assert {id(obj) for obj in modules} == {id(obj) for obj in objects.values()}
    for name, obj in named:
        assert obj is objects[name]
        assert model.get_submodule(name) is obj


def test_modules_follow_declaration_order(module_tree):
    model, reference, objects = module_tree
    # A plain Python list adds an index to the path, but no module of its own.
    names = [name for name, _ in reference.named_modules() if name != "stage.branches"]
    assert [name for name, _ in model.named_modules()] == names
    prefixed = [name for name, _ in reference.named_modules(prefix="net") if name != "net.stage.branches"]
    assert model.named_modules(prefix="net") == [
        (path, objects[name]) for path, name in zip(prefixed, names, strict=True)
    ]
    assert model.modules() == [objects[name] for name in names]


def test_nested_sequences_have_index_paths(lunar):
    a, b, c, d = (BaseLayer() for _ in range(4))
    model = Module()
    # Other items keep their index, and a repeated module keeps only its first path.
    model.stages = [(a, [b, 3]), None, [[c], b]]
    model.tail = (a, d)

    assert model.named_modules() == [
        ("", model), ("stages.0.0", a), ("stages.0.1.0", b), ("stages.2.0.0", c), ("tail.1", d),
    ]


def test_sequence_cycles_end(lunar):
    model, first, last = Module(), BaseLayer(), BaseLayer()
    items = [first]
    items.extend([items, (items, model), last])
    model.items = items
    first.parent = model

    assert model.named_modules() == [("", model), ("items.0", first), ("items.3", last)]
    assert first.named_modules() == [("", first), ("parent", model), ("parent.items.3", last)]


def test_child_holding_its_own_list_names_siblings_first(lunar):
    model, first, last = Module(), BaseLayer(), BaseLayer()
    model.items = [first, last]
    first.siblings = model.items

    # The depth-first walk reaches last through first before index 1 of items.
    assert model.named_modules() == [
        ("", model), ("items.0", first), ("items.0.siblings.1", last),
    ]


def test_modules_reflect_later_changes(lunar):
    model, first, second, third = Module(), BaseLayer(), BaseLayer(), BaseLayer()
    model.items = [first]
    assert model.named_modules() == [("", model), ("items.0", first)]

    model.items.append(second)
    first.child = third
    assert model.named_modules() == [
        ("", model), ("items.0", first), ("items.0.child", third), ("items.1", second),
    ]
    model.items[0] = third
    assert model.named_modules() == [("", model), ("items.0", third), ("items.1", second)]


def test_empty_module_has_only_itself_and_no_parameters(lunar):
    model, reference = Module(), nn.Module()
    assert model.get_submodule("") is model
    assert list(model.parameters()) == list(reference.parameters()) == []
    assert list(model.modules()) == [model]
    assert list(model.named_modules()) == [(name, model) for name, _ in reference.named_modules()]


def test_get_submodule_reports_missing_path(module_tree):
    model, reference, _ = module_tree
    path = "stage.branches.0.missing"
    with pytest.raises(AttributeError, match="missing"):
        reference.get_submodule(path)
    with pytest.raises(AttributeError, match="missing"):
        model.get_submodule(path)


def test_set_submodule_replaces_a_layer_in_a_nested_list(module_tree):
    model, _, objects = module_tree
    replacement = BaseLayer()
    model.set_submodule("stage.branches.1", replacement)

    assert model.get_submodule("stage.branches.1") is replacement
    assert model.stage.branches[1] is replacement
    assert model.stage.branches[0] is objects["stage.branches.0"]


class ListModel(Module):
    def __init__(self):
        super().__init__()
        self.layers = [Dense(2, activation="tanh", w_init="he", bias=False)]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_loading_state_preserves_independent_layers_in_python_list(lunar):
    source, target = ListModel(), ListModel()
    batch = [[0.5, -1.0, 2.0]]
    weights = [[0.25, 0.5, -0.5], [-0.75, 0.25, 0.5]]
    for model in (source, target):
        model.layers[0].initialize((3,))
    source.layers[0].W.data[...] = weights
    target.layers[0].W.data.fill(0)
    target_layer = target.layers[0]
    expected = torch.tanh(nn.functional.linear(to_torch(batch), to_torch(weights)))

    state = source.state_dict()
    source.layers[0].W.data[...] += 1.0
    target.load_state_dict(state)

    assert_close_torch(target(lunar.Tensor(batch)), expected)
    assert target.layers[0] is target_layer
    assert target.layers is not source.layers
    assert target_layer is not source.layers[0]
    assert not np.shares_memory(target_layer.W.data, source.layers[0].W.data)


@pytest.fixture(params=["module", "batchnorm"])
def array_state(lunar, request):
    if request.param == "batchnorm":
        model = BatchNorm(ndim=2)
        model.initialize((2, 1, 1))
        name = "running_mean"
        values = np.array([0.25, -0.75]).reshape(1, 2, 1, 1)
    else:
        model = Module()
        name = "statistics"
        values = np.array([0.25, -0.75])
    setattr(model, name, values.copy())
    return model, name, values


def test_state_snapshot_copies_plain_arrays(array_state):
    model, name, values = array_state
    state = model.state_dict()

    getattr(model, name).fill(0)

    np.testing.assert_array_equal(state[name], values)


def test_loading_state_copies_plain_arrays(array_state):
    model, name, values = array_state
    getattr(model, name).fill(0)
    state = {name: values.copy()}

    model.load_state_dict(state, strict=not isinstance(model, BatchNorm))
    state[name].fill(1)

    np.testing.assert_array_equal(getattr(model, name), values)


@pytest.mark.parametrize("model_size, state_size", [(2, 3), (3, 2)], ids=["too-many", "too-few"])
def test_loading_layer_list_state_rejects_mismatched_lengths(lunar, model_size, state_size):
    model, source = Module(), Module()
    model.encoder_stages = [BaseLayer() for _ in range(model_size)]
    source.encoder_stages = [BaseLayer() for _ in range(state_size)]

    with pytest.raises(ValueError) as error:
        model.load_state_dict(source.state_dict())

    message = str(error.value)
    assert re.search(r"\bencoder_stages\b", message)
    assert {str(model_size), str(state_size)} <= set(re.findall(r"\b\d+\b", message))


def test_loading_layer_state_rejects_missing_layer(lunar):
    model, source = Module(), Module()
    model.output_projection = None
    source.output_projection = BaseLayer()

    with pytest.raises(ValueError, match=r"\boutput_projection\b"):
        model.load_state_dict(source.state_dict())


def test_loading_numeric_list_state_allows_different_length(lunar):
    model, source = Module(), Module()
    model.values = [0.0, 0.0]
    source.values = [0.5, 1.5, -0.25]

    model.load_state_dict(source.state_dict())

    assert model.values == [0.5, 1.5, -0.25]


def test_module_zero_grad_clears_a_real_backward_gradient(lunar):
    model, reference = Module(), nn.Module()
    model.layer = BaseLayer(trainable=True)
    model.layer.W = lunar.Parameter([0.5, -0.25])
    reference.W = nn.Parameter(to_torch([0.5, -0.25]))

    (model.layer.W.to_compute() * 2).sum().backward()
    (reference.W * 2).sum().backward()
    assert_close_torch(model.layer.W.grad, reference.W.grad)

    reference.zero_grad()
    model.zero_grad()
    assert model.layer.W.grad is reference.W.grad is None
