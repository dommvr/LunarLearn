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
from lunarlearn.nn.layers.flatten import Flatten
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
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


def _assert_matches_linear(layer, x, activation):
    actual = layer(x)
    ref_x = to_torch(x, requires_grad=True)
    linear = _torch_linear(layer)
    _backward(actual, activation(linear(ref_x)))
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, linear.weight.grad)
    if layer.b is not None:
        assert_close_torch(layer.b.grad, linear.bias.grad[None, :])


@pytest.mark.parametrize("name", ACTIVATIONS)
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "explicit-bias"])
def test_dense_activation_matches_torch(lunar, name, with_bias):
    layer = Dense(3, activation=name, w_init="he", bias=False)
    layer.initialize((4,))
    assert layer.W.shape == (3, 4)
    assert layer.b is None
    layer.W.data[...] = _WEIGHTS
    if with_bias:
        # Exercise bias autograd independently of the default allocation (K-199).
        layer.b = lunar.Parameter(_BIAS.copy(), requires_grad=True)
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    _assert_matches_linear(layer, x, TORCH_ACTIVATIONS[name])


@pytest.mark.parametrize("batch_size", [3, 5], ids=["square-batch", "rectangular-batch"])
@pytest.mark.parametrize("options", [
    pytest.param({}, marks=pytest.mark.xfail(strict=True, reason="K-060"), id="defaults"),
    pytest.param({"w_init": "he"}, marks=pytest.mark.xfail(strict=True, reason="K-199"),
                 id="explicit-initializer"),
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


@pytest.mark.xfail(strict=True, reason="K-268")
@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 5, 4)], ids=["3d", "4d"])
def test_dense_preserves_leading_axes(lunar, shape):
    layer = Dense(3, w_init="he", bias=False)
    values = np.random.default_rng(23).normal(size=shape)
    _assert_matches_linear(layer, lunar.Tensor(values, requires_grad=True), nn.Identity())
    assert layer.W.shape == (3, shape[-1])


@pytest.mark.xfail(strict=True, reason="K-268")
@pytest.mark.parametrize("initialized", [False, True], ids=["lazy", "initialized"])
def test_dense_rejects_rank_one_input(lunar, initialized):
    layer = Dense(3, w_init="he", bias=False)
    if initialized:
        layer.initialize((4,))
    with pytest.raises(ValueError, match=r"(?i)dimension|rank|shape|axis|at least 2"):
        layer(lunar.Tensor(np.arange(4.0)))


@pytest.mark.xfail(strict=True, reason="K-269")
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


def test_dense_normalizes_each_output_weight_vector(lunar):
    layer = Dense(3, w_init="he", bias=False, weight_norm=True)
    layer.initialize((4,))
    layer.W.data[...] = _WEIGHTS * np.array([[0.5], [2.0], [4.0]])
    x = lunar.Tensor(_VALUES.copy(), requires_grad=True)
    ref_x = to_torch(_VALUES, requires_grad=True)
    weight = to_torch(layer.W.data, requires_grad=True)
    norms = weight.square().sum(dim=1, keepdim=True).sqrt()
    _backward(layer(x), ref_x @ (weight / (norms + 1e-8)).T)
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, weight.grad)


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


@pytest.mark.xfail(strict=True, reason="K-317")
def test_dense_records_input_shape_after_first_forward(lunar):
    layer = Dense(3, w_init="he", bias=False)
    layer(lunar.Tensor(_VALUES.copy()))
    assert layer.input_shape == (4,)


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


@pytest.mark.xfail(strict=True, reason="K-318")
def test_dense_accepts_none_as_linear_activation(lunar):
    layer = Dense(3, activation=None, w_init="he", bias=False)
    _assert_matches_linear(layer, lunar.Tensor(_VALUES.copy(), requires_grad=True), nn.Identity())


@pytest.mark.xfail(strict=True, reason="K-319")
def test_dense_accepts_numpy_integer_width(lunar):
    layer = Dense(np.int64(3), w_init="he", bias=False)
    out = layer(lunar.Tensor(_VALUES.copy()))
    assert out.shape == (2, 3)
    assert layer.W.shape == (3, 4)


@pytest.mark.xfail(strict=True, reason="K-320")
def test_dense_accepts_custom_initializer(lunar):
    def initialize(shape):
        assert shape == (3, 4)
        return _WEIGHTS.copy()

    layer = Dense(3, w_init=initialize, bias=False, gain=2)
    out = layer(lunar.Tensor(_VALUES.copy()))
    np.testing.assert_allclose(layer.W.data, 2 * _WEIGHTS)
    assert_close_torch(out, F.linear(to_torch(_VALUES), to_torch(2 * _WEIGHTS)))


@pytest.mark.xfail(strict=True, reason="K-318")
def test_dense_accepts_custom_activation(lunar):
    def square(x):
        return x * x

    layer = Dense(3, activation=square, w_init="he", bias=False)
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
