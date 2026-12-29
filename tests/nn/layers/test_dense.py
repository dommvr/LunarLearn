"""Dense contracts against PyTorch, including lazy initialization and composition."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lunarlearn.core.backend import backend
from lunarlearn.nn.activations import ACTIVATIONS
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.dropout import Dropout
from lunarlearn.nn.layers.flatten import Flatten
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, check_grad, to_torch
from tests.nn.activations.test_activations import _REFERENCES as TORCH_ACTIVATIONS


_VALUES = np.array([[1.0, -0.5, 0.25, 2.0], [-0.75, 1.5, -2.0, 0.5]])
_WEIGHTS = np.array([
    [0.5, 0.25, -0.5, 1.0],
    [-0.5, 0.75, 0.25, -1.0],
    [1.0, -0.5, 0.75, 0.25],
])
_BIAS = np.array([[0.25, -0.5, 0.75]])


def _torch_linear(layer):
    weight = to_torch(layer.W.data)
    nodes, features = weight.shape
    linear = nn.Linear(features, nodes, bias=layer.b is not None, dtype=weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(weight)
        if layer.b is not None:
            linear.bias.copy_(to_torch(layer.b.data).reshape(nodes))
    return linear


def _backward(actual, expected):
    assert_close_torch(actual, expected)
    upstream = np.random.default_rng(42).standard_normal(expected.shape).astype(actual.dtype)
    actual.backward(backend.get_array_module(actual.data).asarray(upstream))
    expected.backward(to_torch(upstream))


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.xfail(strict=True, reason="K-996")
def test_frozen_dense_input_gradient(lunar, ops_backend, checkpointed):
    from lunarlearn.core.tensor import checkpoint

    layer = Dense(3)
    layer.initialize((4,))
    layer.freeze()
    forward = (lambda x: checkpoint(layer, x)) if checkpointed else layer
    check_grad(forward, [_VALUES])
    assert layer.W.grad is layer.b.grad is None
    output = forward(lunar.Tensor(_VALUES))
    assert not output.requires_grad and not output._prev
    assert_close_torch(output, _torch_linear(layer).requires_grad_(False)(to_torch(_VALUES)))


def test_layer_flag_preserves_parameter_tracking(lunar, ops_backend):
    layer = Dense(3)
    layer.frozen = True
    layer(lunar.Tensor(_VALUES)).sum().backward()
    assert not layer.W.frozen and not layer.b.frozen
    assert_close_torch(layer.W.grad, np.tile(_VALUES.sum(axis=0), (3, 1)))
    assert_close_torch(layer.b.grad, np.full((1, 3), len(_VALUES)))


def _assert_matches_linear(layer, x, activation):
    actual = layer(x)
    ref_x = to_torch(x, requires_grad=True)
    linear = _torch_linear(layer)
    _backward(actual, activation(linear(ref_x)))
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, linear.weight.grad)
    if layer.b is not None:
        assert_close_torch(layer.b.grad, linear.bias.grad[None, :])


def _square(x):
    return x * x


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "explicit-bias"])
def test_dense_activation_matches_torch(lunar, name, with_bias):
    layer = Dense(3, activation=name, w_init="he", bias=False)
    layer.initialize((4,))
    assert layer.W.shape == (3, 4)
    assert layer.b is None
    layer.W.data[...] = _WEIGHTS
    if with_bias:
        # K-199 fixed the default bias shape. An explicit bias isolates the gradient check.
        layer.b = lunar.Parameter(_BIAS.copy(), requires_grad=True)
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    _assert_matches_linear(layer, x, TORCH_ACTIVATIONS[name])


@pytest.mark.parametrize("batch_size", [3, 5], ids=["square-batch", "rectangular-batch"])
@pytest.mark.parametrize("options", [
    pytest.param({}, id="defaults"),
    pytest.param({"w_init": "he"}, id="explicit-initializer"),
])
def test_dense_default_bias_is_per_output_feature(lunar, batch_size, options):
    layer = Dense(3, **options)
    layer.initialize((4,))
    # Keep the allocated shape and use distinct biases to expose wrong broadcasting.
    layer.b.data.flat[:] = _BIAS.ravel()
    values = np.random.default_rng(23).normal(size=(batch_size, 4))
    _assert_matches_linear(layer, lunar.Tensor(values, requires_grad=True), nn.Identity())
    assert layer.b.shape == (1, 3)
    assert layer.count_parameters() == 15


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 5, 4)], ids=["3d", "4d"])
def test_dense_preserves_leading_axes(lunar, shape):
    layer = Dense(3, w_init="he", bias=False)
    values = np.random.default_rng(23).normal(size=shape)
    _assert_matches_linear(layer, lunar.Tensor(values, requires_grad=True), nn.Identity())
    assert layer.W.shape == (3, shape[-1])


@pytest.mark.parametrize("initialized", [False, True], ids=["lazy", "initialized"])
def test_dense_rejects_rank_one_input(lunar, initialized):
    layer = Dense(3, w_init="he", bias=False)
    if initialized:
        layer.initialize((4,))
    with pytest.raises(ValueError, match=r"(?i)dimension|rank|shape|axis|at least 2"):
        layer(lunar.Tensor(np.arange(4.0)))


def test_dense_transposed_weights(lunar):
    layer = Dense(3, w_init="he", bias=False, transpose_weight=True)
    layer.initialize((4,))
    assert layer.W.shape == (4, 3)
    layer.b = lunar.Parameter(_BIAS.copy(), requires_grad=True)
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    ref_x = to_torch(_VALUES, requires_grad=True)
    ref_weight = to_torch(layer.W.data, requires_grad=True)
    ref_bias = to_torch(_BIAS, requires_grad=True)
    _backward(layer(x), ref_x @ ref_weight + ref_bias)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, ref_weight.grad)
    assert_close_torch(layer.b.grad, ref_bias.grad)


@pytest.mark.parametrize("transpose_weight", [False, True], ids=["default", "transposed"])
def test_dense_normalizes_each_output_weight_vector(lunar, transpose_weight):
    layer = Dense(3, w_init="he", bias=False, weight_norm=True, transpose_weight=transpose_weight)
    layer.initialize((4,))
    weights = _WEIGHTS * np.array([[0.5], [2.0], [4.0]])
    layer.W.data[...] = weights.T if transpose_weight else weights
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    ref_x = to_torch(_VALUES, requires_grad=True)
    weight = to_torch(weights, requires_grad=True)
    norms = weight.square().sum(dim=1, keepdim=True).sqrt()
    _backward(layer(x), ref_x @ (weight / (norms + 1e-8)).T)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, weight.grad.T if transpose_weight else weight.grad)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_dense_dropout_follows_training_mode(lunar, training):
    keep_prob = 0.5
    layer = Dense(3, activation="tanh", w_init="he", bias=False, keep_prob=keep_prob)
    layer.initialize((4,))
    layer.W.data[...] = _WEIGHTS
    if training:
        layer.eval()
        layer.train()
    else:
        layer.eval()
    seed = 23
    backend.set_seed(seed)
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    ref_x = to_torch(_VALUES, requires_grad=True)
    linear = _torch_linear(layer)
    expected = torch.tanh(linear(ref_x))
    if training:
        mask = np.random.RandomState(seed).random_sample((2, 3)) < keep_prob
        assert mask.any() and not mask.all()
        expected = expected * to_torch(mask) / keep_prob
    _backward(layer(x), expected)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, linear.weight.grad)


def test_dense_initializes_lazily_and_reuses_weights(lunar):
    layer = Dense(3, w_init="he", bias=False)
    assert layer.W is None
    assert layer.count_parameters() == 0
    out = layer(lunar.Tensor(_VALUES.copy()))
    weights = layer.W
    assert out.shape == (2, 3)
    assert layer.output_shape == (3,)
    assert layer.count_parameters() == 12
    layer(lunar.Tensor(_VALUES[:1].copy()))
    assert layer.W is weights


@pytest.mark.parametrize("shape", [(2, 4), (2, 5, 4), (2, 5, 6, 4)], ids=["2d", "3d", "4d"])
def test_dense_records_shapes_after_first_forward(lunar, shape):
    layer = Dense(3, w_init="he", bias=False)
    out = layer(lunar.Tensor(np.zeros(shape)))
    assert layer.input_shape == shape[1:]
    assert layer.output_shape == (*shape[1:-1], 3)
    assert out.shape == (shape[0], *layer.output_shape)


@pytest.mark.parametrize("w_init", ["he", "lecun", "xavier", "auto"])
def test_dense_transposed_initialization_preserves_weights(lunar, w_init):
    options = {"activation": "relu", "w_init": w_init}
    default = Dense(3, **options)
    transposed = Dense(3, transpose_weight=True, **options)
    backend.set_seed(23)
    default.initialize((4,))
    backend.set_seed(23)
    transposed.initialize((4,))
    # D-061 defines the initializer's shape independently of the storage layout.
    np.testing.assert_array_equal(transposed.W.data, default.W.data.T)


@pytest.mark.parametrize("activation,w_init,bias_value", [
    pytest.param("relu", "he", 0.01, id="relu"),
    pytest.param("tanh", "xavier", 0.0, id="tanh"),
    pytest.param(None, "xavier", 0.0, id="linear"),
    pytest.param(_square, "xavier", 0.0, id="custom"),
])
def test_dense_auto_initializer_matches_activation(lunar, activation, w_init, bias_value):
    automatic = Dense(3, activation=activation, w_init="auto")
    explicit = Dense(3, activation=activation, w_init=w_init)
    backend.set_seed(23)
    automatic.initialize((4,))
    backend.set_seed(23)
    explicit.initialize((4,))
    np.testing.assert_array_equal(automatic.W.data, explicit.W.data)
    np.testing.assert_array_equal(automatic.b.data, np.full((1, 3), bias_value))


@pytest.mark.parametrize("uniform", [False, True], ids=["normal", "uniform"])
def test_dense_manual_and_lazy_initialization_match_seed_and_gain(lunar, uniform):
    gain = 2.5
    seed = 23
    manual = Dense(3, w_init="he", bias=False, uniform=uniform, gain=gain)
    lazy = Dense(3, w_init="he", bias=False, uniform=uniform, gain=gain)
    backend.set_seed(seed)
    manual.initialize((4,))
    backend.set_seed(seed)
    lazy(lunar.Tensor(_VALUES.copy()))
    np.testing.assert_array_equal(lazy.W.data, manual.W.data)

    rng = np.random.RandomState(seed)
    if uniform:
        bound = np.sqrt(6.0 / 4)
        expected = rng.uniform(-bound, bound, (3, 4))
    else:
        expected = rng.standard_normal((3, 4)) * np.sqrt(2.0 / 4)
    np.testing.assert_allclose(manual.W.data, expected * gain)


@pytest.mark.parametrize("argument,value,message", [
    ("nodes", 0, "nodes"),
    ("nodes", -3, "nodes"),
    ("nodes", 2.5, "nodes"),
    ("gain", 0, "gain"),
    ("gain", -1, "gain"),
    ("gain", "large", "gain"),
    ("keep_prob", 0, "keep_prob"),
    ("keep_prob", -0.5, "keep_prob"),
    ("keep_prob", 1.1, "keep_prob"),
    ("keep_prob", "half", "keep_prob"),
    ("uniform", "yes", "uniform"),
    ("activation", "missing_activation", "activation"),
    ("w_init", "missing_initializer", "initialization"),
])
def test_dense_rejects_invalid_constructor_arguments(lunar, argument, value, message):
    options = {"nodes": 3, "w_init": "he", "bias": False, argument: value}
    with pytest.raises(ValueError, match=message):
        Dense(**options)


def test_dense_accepts_none_as_linear_activation(lunar):
    layer = Dense(3, activation=None, w_init="he", bias=False)
    _assert_matches_linear(layer, lunar.Tensor(_VALUES.copy(), requires_grad=True), nn.Identity())


def test_dense_accepts_numpy_integer_width(lunar):
    layer = Dense(np.int64(3), w_init="he", bias=False)
    out = layer(lunar.Tensor(_VALUES.copy()))
    assert out.shape == (2, 3)
    assert layer.W.shape == (3, 4)


@pytest.mark.parametrize("argument,scalar_type", [
    ("keep_prob", np.float16),
    ("keep_prob", np.float32),
    ("keep_prob", np.float64),
    ("gain", np.float16),
    ("gain", np.float32),
    ("gain", np.float64),
])
def test_dense_accepts_numpy_floating_options(lunar, argument, scalar_type):
    backend.set_dtype("float32")
    value = 0.5 if argument == "keep_prob" else 2.0
    layer = Dense(3, **{argument: scalar_type(value)})
    layer.train()
    out = layer(lunar.Tensor(_VALUES.astype(np.float32)))
    assert getattr(layer, argument) == value
    assert out.dtype == np.float32


@pytest.mark.parametrize("initialized", [True, False], ids=["initialized", "lazy"])
def test_dense_rejects_legacy_column_bias(lunar, initialized):
    source = Dense(3)
    source.initialize((4,))
    state = source.state_dict()
    state["b"]["master_data"] = _BIAS.T.copy()

    target = Dense(3)
    if initialized:
        target.initialize((4,))
    with pytest.raises(ValueError, match="shape"):
        target.load_state_dict(state)
        if not initialized:
            target(lunar.Tensor(_VALUES.copy()))


def test_dense_accepts_custom_initializer(lunar):
    def initialize(shape):
        assert shape == (3, 4)
        return _WEIGHTS.copy()

    layer = Dense(3, w_init=initialize, bias=False, gain=2)
    out = layer(lunar.Tensor(_VALUES.copy()))
    np.testing.assert_allclose(layer.W.data, 2 * _WEIGHTS)
    assert_close_torch(out, F.linear(to_torch(_VALUES), to_torch(2 * _WEIGHTS)))


def test_dense_accepts_custom_activation(lunar):
    layer = Dense(3, activation=_square, w_init="he", bias=False)
    _assert_matches_linear(layer, lunar.Tensor(_VALUES.copy(), requires_grad=True), torch.square)


@pytest.mark.parametrize("ops_backend", [
    "cpu", pytest.param("gpu", marks=pytest.mark.gpu),
], indirect=True)
def test_flatten_dense_sequential_float32_matches_torch(ops_backend):
    from lunarlearn.core import Tensor

    ops_backend.set_dtype("float32")
    xp = ops_backend.xp
    values = np.random.default_rng(23).normal(size=(3, 2, 2, 3)).astype(np.float32)
    x = Tensor(values, requires_grad=True)
    first = Dense(5, activation="tanh", w_init="he", bias=False)
    second = Dense(2, w_init="he", bias=False)
    model = Sequential(Flatten(), first, second)
    actual = model(x)

    ref_x = to_torch(values, requires_grad=True)
    ref_first, ref_second = _torch_linear(first), _torch_linear(second)
    reference = nn.Sequential(nn.Flatten(), ref_first, nn.Tanh(), ref_second)
    _backward(actual, reference(ref_x))

    assert actual.device == x.device == ops_backend.get_device()
    for array in (actual.data, x.grad, first.W.grad, second.W.grad):
        assert isinstance(array, xp.ndarray)
        assert array.dtype == np.float32
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(first.W.grad, ref_first.weight.grad)
    assert_close_torch(second.W.grad, ref_second.weight.grad)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_dense_relu_and_dropout_autocast(ops_backend, lunar, monkeypatch):
    from lunarlearn.amp import amp

    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    ops_backend.set_dtype("float32")
    ops_backend.set_mixed_precision(True)
    xp = ops_backend.xp
    x = lunar.Tensor(np.random.default_rng(23).normal(size=(8, 4)).astype(np.float32))
    dense = Dense(5, activation="relu")
    dropout = Dropout(0.5)
    seed = 23

    ops_backend.set_seed(seed)
    with amp.autocast():
        activations = dense(x)
        ops_backend.set_seed(seed)
        out = dropout(activations)

    assert activations.device == out.device == "gpu"
    assert activations.dtype == out.dtype == np.float16
    mask = xp.random.RandomState(seed).rand(*activations.shape) < 0.5
    positive = activations.data > 0
    assert (positive & mask).any() and (positive & ~mask).any()
    xp.testing.assert_array_equal(out.data, activations.data * mask * 2)

    out.backward(xp.ones_like(out.data))
    for parameter in (dense.W, dense.b):
        for array in (parameter.data, parameter.grad):
            assert isinstance(array, xp.ndarray)
            assert array.dtype == np.float32
