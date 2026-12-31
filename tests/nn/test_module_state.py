"""Module checkpoints: D-065 (cycles) and D-123 (validation before writes)."""

import re

import numpy as np
import pytest
import torch
from torch import nn

import lunarlearn
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import ModuleList, Sequential
from lunarlearn.nn.layers import (
    GRU, LSTM, RNN, Activation, CheckpointBlock, ConvLSTM, Flatten,
    BaseLayer, BatchNorm1D, BatchNorm2D, Conv2D, Dense, Dropout,
    GlobalAveragePool2D, LayerNorm, MaxPool2D, ReLU,
)
from lunarlearn.nn.module import Module
from lunarlearn.nn.normalization import SpectralNorm, WeightNorm
from lunarlearn.nn.transformer import MultiHeadAttention, Transformer
from tests.helpers import assert_close_torch, to_torch


def _paths(message, *paths):
    for path in paths:
        assert re.search(rf"(?<![\w.]){re.escape(path)}(?!\w|\.\w)", message), message


def _container(kind):
    layers = [Dense(3), BatchNorm1D(), Dense(2)]
    model = Sequential(*layers) if kind == "seq" else ModuleList(layers)
    model(Tensor(np.arange(12.).reshape(4, 3)))
    return model


def _reference(kind, model):
    layers = [nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Linear(3, 2)]
    ref = nn.Sequential(*layers) if kind == "seq" else nn.ModuleList(layers)
    ref.double()
    with torch.no_grad():
        for index, other in enumerate(ref):
            layer = model.get_submodule(str(index))
            for name, value in other.named_parameters():
                param = layer.W if name == "weight" else layer.b
                value.copy_(torch.from_numpy(param.data).reshape_as(value))
        for name in ("running_mean", "running_var"):
            getattr(ref[1], name).copy_(torch.from_numpy(getattr(model.get_submodule("1"), name)).flatten())
    return ref


@pytest.mark.parametrize("kind", ["seq", "list"])
@pytest.mark.parametrize("strict", [True, False])
def test_all_key_differences(lunar, kind, strict):
    source, target = _container(kind), _container(kind)
    target.get_submodule("0").b.data[...] = -2
    source.eval()
    source.get_submodule("0").lr_scale = 0.25
    source.get_submodule("0").frozen = True
    source.get_submodule("1").running_mean[...] = 7
    source.get_submodule("1").running_var[...] = 9
    state = source.state_dict()
    ref = _reference(kind, target)
    weights = _reference(kind, source).state_dict()
    del state["0"]["b"], state["1"]["running_var"]
    state["3"] = state.pop("2")
    state["0"]["extra"] = state["0"]["W"]
    state["1"]["obsolete"] = True
    del weights["0.bias"], weights["1.running_var"]
    for field in ("weight", "bias"):
        weights[f"3.{field}"] = weights.pop(f"2.{field}")
    weights["0.extra"] = weights["0.weight"]
    weights["1.obsolete"] = torch.tensor(True)

    missing = ["0.b", "1.running_var", "2"]
    extra = ["0.extra", "1.obsolete", "3"]
    if strict:
        with pytest.raises(RuntimeError) as torch_error:
            ref.load_state_dict(weights, strict=True)
        _paths(str(torch_error.value), "0.bias", "1.running_var", "2.weight", "2.bias",
               "0.extra", "1.obsolete", "3.weight", "3.bias")
        before = target.state_dict()
        with pytest.raises(KeyError) as error:
            target.load_state_dict(state, strict=True)
        _paths(str(error.value), *missing, *extra)
        np.testing.assert_equal(target.state_dict(), before)
    else:
        result = ref.load_state_dict(weights, strict=False)
        assert sorted(result.missing_keys) == ["0.bias", "1.running_var", "2.bias", "2.weight"]
        assert sorted(result.unexpected_keys) == ["0.extra", "1.obsolete", "3.bias", "3.weight"]
        absent, unexpected = target.load_state_dict(state, strict=False)
        assert sorted(absent) == missing
        assert sorted(unexpected) == extra
        actual = _reference(kind, target).state_dict()
        for key, tensor in ref.state_dict().items():
            torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0)
        assert target.get_submodule("0").frozen and not target.get_submodule("0").training
        assert target.get_submodule("0").lr_scale == 0.25


@pytest.mark.parametrize("key", ["b", "extra", "obsolete"])
def test_default_strict(lunar, key):
    model = _container("seq")
    state = model.state_dict()
    if key == "b":
        del state["0"][key]
    else:
        state["0"][key] = state["0"]["W"] if key == "extra" else 42
    with pytest.raises(KeyError) as error:
        model.load_state_dict(state)
    _paths(str(error.value), f"0.{key}")


@pytest.mark.parametrize("strict", [True, False])
def test_wrong_child_type_is_atomic(lunar, strict):
    model = _container("seq")
    before = model.state_dict()
    state = _container("seq").state_dict()
    state["0"]["training"] = False
    state["1"]["running_var"][...] = 27
    state["2"]["_type"] = "Dropout"
    with pytest.raises((ValueError, KeyError, TypeError)) as error:
        model.load_state_dict(state, strict=strict)
    _paths(str(error.value), "2")
    np.testing.assert_equal(model.state_dict(), before)


def test_missing_settings_are_optional(lunar):
    layer = _container("seq").get_submodule("0")
    state = layer.state_dict()
    settings = dict(training=False, lr_scale=0.4, frozen=True, base_lr=0.2,
                    weight_decay=0.1, weight_decay_scale=0.3, decay_exempt=True)
    for name, value in settings.items():
        state.pop(name, None)
        setattr(layer, name, value)
    state["W"]["master_data"][...] = 5
    layer.load_state_dict(state)
    for name, value in settings.items():
        assert getattr(layer, name) == value
    np.testing.assert_array_equal(layer.W.data, 5)


@pytest.mark.parametrize("strict", [True, False])
def test_complete_layer_state(lunar, strict):
    source, target = _container("seq"), _container("seq")
    layer = target.get_submodule("0")
    state = source.get_submodule("0").state_dict()
    del state["lr_scale"]
    layer.lr_scale = 0.125
    assert layer.load_state_dict(state, strict=strict) == ([], [])
    assert layer.lr_scale == 0.125
    np.testing.assert_array_equal(layer.W.data, state["W"]["master_data"])


def test_nested_module_error_is_atomic(lunar):
    model = Module()
    model.block = _container("seq")
    before = model.state_dict()
    state = model.state_dict()
    state["training"] = False
    state["block"]["0"]["W"]["master_data"][...] = 13
    state["block"]["1"]["running_mean"][...] = -5
    del state["block"]["2"]["b"]
    state["block"]["2"]["unknown"] = 42
    with pytest.raises(KeyError) as error:
        model.load_state_dict(state)
    _paths(str(error.value), "block.2.b", "block.2.unknown")
    np.testing.assert_equal(model.state_dict(), before)


@pytest.mark.parametrize("case", ["legacy", "broadcast", "bias", "gradient"])
@pytest.mark.parametrize("lazy", [False, True])
# K-592 masks K-447 until the loader accepts strict=False.
@pytest.mark.parametrize("strict", [
    pytest.param(True),
    pytest.param(False),
])
def test_shape_mismatch(lunar, case, lazy, strict):
    x = Tensor(np.arange(24.).reshape(2, 3, 4))
    if case in ("bias", "gradient"):
        layer, ref = Dense(3), nn.Linear(4, 3)
        field, saved = "b", (1,)
    else:
        axis = None if case == "broadcast" else -1
        layer = LayerNorm(axis=axis)
        ref = nn.LayerNorm((3, 4) if axis is None else 4)
        field, saved = "W", (4,) if axis is None else (1, 3, 4)
    layer(x)
    expected = getattr(layer, field).shape
    state = layer.state_dict()
    entry = "master_grad" if case == "gradient" else "master_data"
    state[field][entry] = np.ones(saved)
    state["training"] = False
    if field == "b":
        state["W"]["master_data"][...] = 12
    if case != "gradient":
        key = "bias" if field == "b" else "weight"
        weights = ref.state_dict()
        weights[key] = torch.ones(saved)
        with pytest.raises(RuntimeError, match=f"size mismatch for {key}"):
            ref.load_state_dict(weights, strict=strict)

    options = {} if strict else {"strict": False}
    if lazy:
        layer = Dense(3) if field == "b" else LayerNorm(axis=axis)
        layer.load_state_dict(state, **options)
        with pytest.raises(ValueError) as error:
            layer(x)
    else:
        before = layer.state_dict()
        with pytest.raises(ValueError) as error:
            layer.load_state_dict(state, **options)
        np.testing.assert_equal(layer.state_dict(), before)
    message = str(error.value)
    assert re.search(rf"\b{field}\b", message)
    assert str(saved) in message and str(expected) in message


class _Affine(BaseLayer):
    def __init__(self):
        super().__init__(trainable=True)
        self.scale = Parameter(np.ones(1))
        self.offset = None

    def initialize(self, input_shape):
        self.offset = Parameter(np.zeros(input_shape[-1]))

    def forward(self, x):
        if self.offset is None:
            self.initialize(x.shape)
        return x * self.scale.to_compute() + self.offset.to_compute()


def test_partly_lazy_layer(lunar):
    source, target = _Affine(), _Affine()
    x = Tensor(np.arange(6.).reshape(2, 3))
    source(x)
    source.scale.data[...] = 3
    source.offset.data[...] = [-1, 2, 4]
    target.load_state_dict(source.state_dict())
    np.testing.assert_array_equal(target.scale.data, source.scale.data)
    np.testing.assert_array_equal(target(x).data, source(x).data)
    np.testing.assert_array_equal(target.offset.data, source.offset.data)


# K-592 masks K-328 until the loader accepts strict=False.
@pytest.mark.parametrize("strict", [
    pytest.param(True),
    pytest.param(False),
])
def test_legacy_dropout(lunar, strict):
    layer = Dropout(0.5)
    state = dict(layer.state_dict(), keep_prob=0.8)
    if strict:
        with pytest.raises(KeyError, match="keep_prob"):
            layer.load_state_dict(state)
    else:
        result = layer.load_state_dict(state, strict=False)
        assert "keep_prob" not in layer.state_dict()
        layer.initialize((2, 3))
        assert "keep_prob" not in layer.state_dict()
        assert result == ([], ["keep_prob"])
    assert layer.keep_prob == 0.5


class _Parent(Module):
    def __init__(self, kind):
        super().__init__()
        self.child = Dense(2)
        self.child.parent = {
            "direct": self, "list": [self], "seq": Sequential(self), "modules": ModuleList([self]),
        }[kind]

    def forward(self, x):
        return self.child(x)


@pytest.mark.parametrize("kind", ["direct", "list", "seq", "modules"])
def test_parent_cycle(lunar, kind):
    source, target = _Parent(kind), _Parent(kind)
    x = Tensor(np.arange(6.).reshape(2, 3))
    expected = source(x)
    state = source.state_dict()
    if kind == "direct":
        assert "parent" not in state["child"]
    target.load_state_dict(state)
    np.testing.assert_array_equal(target(x).data, expected.data)
    link = target.child.parent
    if kind == "seq":
        assert link.get_submodule("0") is target
    else:
        assert (link if kind == "direct" else link[0]) is target


def test_shared_layer_has_both_paths(lunar):
    layer = Dense(3)
    model = Sequential(layer, layer)
    model(Tensor(np.eye(3)))
    state = model.state_dict()
    for path in ("0", "1"):
        np.testing.assert_array_equal(state[path]["W"]["master_data"], layer.W.data)


def _decoder():
    return Transformer(decoder_only=True, d_model=8, n_heads=2, vocab_size=17,
                       max_len=8, pos_mode="rotary", n_dec_layers=1, ff_dim=16)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("changed", [
    None,
    *[pytest.param(name)
      for name in ("linear", "enc_embedding", "dec_embedding")],
])
def test_tied_weight(lunar, warm, changed):
    source, target = _decoder(), _decoder()
    tokens = Tensor([[1, 2, 3]], dtype=np.int64)
    expected = source(tokens)[0]
    state = source.state_dict()
    if warm:
        target(tokens)
    if changed:
        before = target.state_dict()
        state[changed]["W"]["master_data"] += 1
        with pytest.raises(ValueError) as error:
            target.load_state_dict(state)
        message = str(error.value)
        paths = ["linear", "enc_embedding", "dec_embedding"]
        assert f"{changed}.W" in message
        assert any(f"{name}.W" in message for name in paths if name != changed)
        np.testing.assert_equal(target.state_dict(), before)
    else:
        target.load_state_dict(state)
        np.testing.assert_array_equal(target(tokens)[0].data, expected.data)
        assert target.linear.W is target.enc_embedding.W is target.dec_embedding.W


def _cnn():
    layers = []
    for i, filters in enumerate((32, 48, 64, 96, 128, 128), start=1):
        layers.extend([Conv2D(filters, 3, padding=1, bias=False), BatchNorm2D(), ReLU()])
        if i in (1, 3, 4):
            layers.append(MaxPool2D(2, 2))
    return Sequential(*layers, GlobalAveragePool2D(), Dense(10))


_CASES = [
    pytest.param(_cnn, (2, 3, 8, 8), id="cnn"),
    pytest.param(_decoder, (2, 4), id="decoder"),
    pytest.param(lambda: LSTM(4, return_sequences=True), (2, 3, 5), id="lstm"),
    pytest.param(BatchNorm1D, (4, 3), id="batchnorm"),
    pytest.param(lambda: Dense(3).set_param("W", normalization=WeightNorm), (4, 5), id="weightnorm"),
]


def _check_device(state, device):
    if isinstance(state, dict):
        for value in state.values():
            _check_device(value, device)
    elif isinstance(state, (list, tuple)):
        for value in state:
            _check_device(value, device)
    elif backend.is_array(state):
        assert backend.device_of(state) == device


def _round_trip(factory, shape, start, end):
    is_decoder = factory is _decoder
    data = np.random.randint(1, 17, shape) if is_decoder else np.random.randn(*shape)
    dtype = "float64" if start == end == "cpu" else "float32"

    def run(model):
        x = Tensor(data, dtype=backend.xp.int64 if is_decoder else backend.DTYPE)
        out = model(x)
        return out[0] if is_decoder else out

    if start == "gpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype(dtype)
    source = factory()
    run(source)
    if isinstance(source, Dense):
        source.W.normalization.g.data[...] *= 1.7
    source.eval()
    expected = run(source)
    state = source.state_dict()
    _check_device(state, start)
    if end == "gpu":
        backend.use_gpu(warmup=False)
    else:
        backend.use_cpu()
    backend.set_dtype(dtype)
    target = factory()
    target.load_state_dict(state)
    actual = run(target)
    assert actual.device == end
    _check_device(target.state_dict(), end)
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("factory,shape", _CASES)
def test_first_forward(lunar, factory, shape):
    _round_trip(factory, shape, "cpu", "cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("factory,shape", _CASES)
@pytest.mark.parametrize("start,end", [("cpu", "gpu"), ("gpu", "cpu")])
def test_first_forward_across_devices(lunar, gpu, factory, shape, start, end):
    _round_trip(factory, shape, start, end)


@pytest.mark.parametrize("kind", ["seq", "list", "module"])
def test_complete_state_returns_empty_lists(lunar, kind):
    if kind == "module":
        model = Module()
        model.child = _container("seq")
    else:
        model = _container(kind)
    assert model.load_state_dict(model.state_dict()) == ([], [])


def test_restored_dense_backward(lunar):
    source, target = Dense(3), Dense(3)
    x = Tensor(np.arange(8.).reshape(2, 4), requires_grad=True)
    source(x)
    target.load_state_dict(source.state_dict())
    ref = nn.Linear(4, 3).double()
    ref.load_state_dict({"weight": torch.from_numpy(source.W.data),
                         "bias": torch.from_numpy(source.b.data.flatten())})
    inputs = torch.tensor(x.data, requires_grad=True)
    expected = ref(inputs)
    actual = target(x)
    assert_close_torch(actual, expected)
    grad = np.arange(6.).reshape(2, 3)
    expected.backward(torch.from_numpy(grad))
    actual.backward(grad)
    assert_close_torch(x.grad, inputs.grad)
    assert_close_torch(target.W.grad, ref.weight.grad)
    assert_close_torch(target.b.grad, ref.bias.grad.reshape(1, 3))


# =====================================================================
# Review F4.1N-C (D-076): entries inside parameters, deferred state,
# reparametrizations and legacy recurrent state
# =====================================================================

def _dense_state():
    source = Sequential(Dense(2))
    x = Tensor(np.arange(6.).reshape(2, 3))
    source(x)
    return source, source.state_dict(), x


@pytest.mark.parametrize("strict", [True, False])
def test_parameter_entry_keys(lunar, strict):
    _, state, x = _dense_state()
    target = Sequential(Dense(2))
    target(x)
    before = target.state_dict()
    state["0"]["W"]["bogus"] = 1
    del state["0"]["b"]["master_data"]
    if strict:
        with pytest.raises(KeyError) as error:
            target.load_state_dict(state)
        _paths(str(error.value), "0.W.bogus", "0.b.master_data")
        np.testing.assert_equal(target.state_dict(), before)
    else:
        assert target.load_state_dict(state, strict=False) == (["0.b.master_data"], ["0.W.bogus"])
        np.testing.assert_array_equal(target.get_submodule("0").W.data, state["0"]["W"]["master_data"])


def test_deferred_state_is_saved_again_before_forward(lunar):
    _, state, _ = _dense_state()
    target = Sequential(Dense(2))
    target.load_state_dict(state)
    np.testing.assert_equal(target.state_dict(), state)


@pytest.mark.parametrize("case", ["missing", "shape"])
def test_deferred_error_has_model_path_and_repeats(lunar, case):
    _, state, x = _dense_state()
    if case == "missing":
        del state["0"]["b"]
        error, path = KeyError, "0.b"
    else:
        state["0"]["b"]["master_data"] = np.ones(5)
        error, path = ValueError, "0.b.master_data"
    target = Sequential(Dense(2))
    assert target.load_state_dict(state) == ([], [])
    before = target.state_dict()
    # A failed initialization must not leave weights that skip the check next time.
    for _ in range(2):
        with pytest.raises(error) as info:
            target(x)
        _paths(str(info.value), path)
        np.testing.assert_equal(target.state_dict(), before)


def test_partial_deferred_loads_are_merged(lunar):
    source, state, x = _dense_state()
    target = Sequential(Dense(2))
    for name in ("W", "b"):
        partial_state = {"_type": "Sequential", "0": {"_type": "Dense", name: state["0"][name]}}
        target.load_state_dict(partial_state, strict=False)
    np.testing.assert_array_equal(target(x).data, source(x).data)


def test_partly_lazy_layer_reports_initialization(lunar):
    layer = _Affine()
    assert not layer.is_initialized()
    layer(Tensor(np.ones((2, 3))))
    assert layer.is_initialized()


@pytest.mark.parametrize("norm,key,path", [
    (WeightNorm, "g_master_data", "0.W.normalization.g.master_data"),
    (SpectralNorm, "u_data", "0.W.normalization.u_data"),
])
def test_reparametrization_state(lunar, norm, key, path):
    def model():
        return Sequential(Dense(3).set_param("W", normalization=norm), Dense(2))

    x = Tensor(np.arange(8.).reshape(2, 4))
    source, target = model(), model()
    source(x)
    target(x)
    before = target.state_dict()

    state = source.state_dict()
    state["0"]["W"]["normalization"]["bogus"] = 1
    with pytest.raises(KeyError) as error:
        target.load_state_dict(state)
    _paths(str(error.value), "0.W.normalization.bogus")

    state = source.state_dict()
    del state["0"]["W"]["normalization"][key]
    with pytest.raises(KeyError) as error:
        target.load_state_dict(state)
    _paths(str(error.value), path)

    # The scale or singular vector of layer 0 stays unchanged after an error in layer 1.
    state = source.state_dict()
    del state["1"]["b"]
    with pytest.raises(KeyError):
        target.load_state_dict(state)
    np.testing.assert_equal(target.state_dict(), before)


def test_tied_weight_from_projection_only(lunar):
    source, target = _decoder(), _decoder()
    tokens = Tensor([[1, 2, 3]], dtype=np.int64)
    expected = source(tokens)[0]
    state = source.state_dict()
    del state["enc_embedding"], state["dec_embedding"]
    missing, unexpected = target.load_state_dict(state, strict=False)
    assert sorted(missing) == ["dec_embedding", "enc_embedding"] and unexpected == []
    np.testing.assert_array_equal(target(tokens)[0].data, expected.data)
    assert target.linear.W is target.enc_embedding.W is target.dec_embedding.W


def test_lstm_ignores_legacy_memory_in_strict_mode(lunar):
    layer = LSTM(4, stateful=True)
    layer(Tensor(np.random.randn(2, 3, 5)))
    state = layer.state_dict()
    memory = Tensor(np.zeros((2, 4))).state_dict()
    state["h_state"], state["c_state"] = (memory, memory), memory
    assert layer.load_state_dict(state) == ([], [])
    assert {"h_state", "c_state"}.isdisjoint(layer.state_dict())


# Layers that can finish a forward without initializing their own weights.
_FORWARD_CASES = {
    "relu": ReLU,
    "flatten": Flatten,
    "activation": lambda: Activation("tanh"),
    "dropout": Dropout,
    "attention": lambda: MultiHeadAttention(4, 2),
    "checkpoint": lambda: CheckpointBlock(Dense(3)),
    "rnn": lambda: RNN(3),
    "gru": lambda: GRU(3),
    "lstm": lambda: LSTM(3),
    "convlstm": lambda: ConvLSTM(2, kernel_size=1),
}
_POSITION_MODES = ("sinusoidal", "rotary")


def _forward_case(kind):
    if kind in _POSITION_MODES:
        model = Transformer(decoder_only=True, d_model=4, n_heads=2, vocab_size=7,
                            n_enc_layers=0, max_len=4, pos_mode=kind, n_dec_layers=1, ff_dim=8)
        return model, Tensor([[1, 2, 3]], dtype="int64"), "dec_pos_encoding"
    shape = (1, 2, 2, 2, 3) if kind == "convlstm" else (2, 3, 3)
    model = Sequential(Dense(4), _FORWARD_CASES[kind]())
    path = "1.attention" if kind == "attention" else "1"
    return model, Tensor(np.arange(np.prod(shape)).reshape(shape) / 10), path


def _run_forward(model, x):
    model.eval()
    result = model(x)
    return result[0] if isinstance(result, tuple) else result


def _layer_state(state, path):
    for name in path.split("."):
        state = state[name]
    return state


@pytest.mark.parametrize("kind", [*_FORWARD_CASES, *_POSITION_MODES])
@pytest.mark.parametrize("extra", ["array", "module"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("warm", [True, False], ids=["after", "before"])
def test_extra_forward_state(lunar, kind, extra, strict, warm):
    source, x, path = _forward_case(kind)
    expected = _run_forward(source, x)
    state = source.state_dict()
    surplus = np.ones(2) if extra == "array" else _dense_state()[1]["0"]
    _layer_state(state, path)["extra"] = surplus
    target, _, _ = _forward_case(kind)
    if warm:
        _run_forward(target, x)
    if strict:
        if not warm:
            target.load_state_dict(state)
        before = target.state_dict()
        for _ in range(1 if warm else 2):
            with pytest.raises(KeyError) as error:
                if warm:
                    target.load_state_dict(state, strict=True)
                else:
                    _run_forward(target, x)
            _paths(str(error.value), f"{path}.extra")
            np.testing.assert_equal(target.state_dict(), before)
    else:
        report = target.load_state_dict(state, strict=False)
        if warm:
            assert report == ([], [f"{path}.extra"])
            assert "extra" not in _layer_state(target.state_dict(), path)
        actual = _run_forward(target, x)
        assert "extra" not in _layer_state(target.state_dict(), path)
        np.testing.assert_allclose(actual.data, expected.data, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", [*_FORWARD_CASES, *_POSITION_MODES])
def test_forward_initialization_flags(lunar, kind):
    model, x, _ = _forward_case(kind)
    _run_forward(model, x)
    # LRFinder checks ownership of parameters, including in nested layers.
    expected = {"0"}
    if kind in _POSITION_MODES:
        expected = {"enc_embedding", "linear", "decoderblock.0.self_attn",
                    "decoderblock.0.norm1", "decoderblock.0.norm3",
                    "decoderblock.0.feedforward.dense1", "decoderblock.0.feedforward.dense2"}
    elif kind == "attention":
        expected.add("1")
    elif kind == "checkpoint":
        expected.add("1.block")
    elif kind == "convlstm":
        expected.add("1.cell.gate_conv")
    elif kind in ("rnn", "gru", "lstm"):
        expected.add("1.cell")
    assert {name for name, layer in model.named_modules()
            if isinstance(layer, BaseLayer) and layer.is_initialized()} == expected


@pytest.mark.parametrize("factory", [lambda: Dense(2), _Affine, lambda: LSTM(2)])
def test_forward_restores_lazy_weights(lunar, factory):
    source, target = factory(), factory()
    x = Tensor(np.arange(12.).reshape(2, 2, 3) / 10)
    source(x)
    for i, weight in enumerate(source.parameters(), start=1):
        weight.data[...] = i / 10
    target.load_state_dict(source.state_dict())
    np.testing.assert_array_equal(target(x).data, source(x).data)
    np.testing.assert_equal(target.state_dict(), source.state_dict())


# Attached optimizer and scheduler checkpoints (K-595)
def _attached_model(owner, kind, seed=42):
    from lunarlearn.nn.optim.optimizers import Adam, SGDMomentum
    from lunarlearn.nn.optim.schedulers import CosineAnnealing
    from tests.nn.optim.test_optimizer_state import _model

    model = _model(seed)
    layer = model.get_submodule("1")
    target = layer.W if owner == "parameter" else layer
    if kind == "scheduler":
        target.scheduler = CosineAnnealing(target, "lr_scale", max_epochs=6)
    elif kind == "optimizer":
        target.optimizer = SGDMomentum()
    elif kind == "adam":
        target.optimizer = Adam()
        if owner == "shared":
            model.get_submodule("0").optimizer = target.optimizer
    return model


@pytest.mark.parametrize("owner", ["layer", "parameter"])
@pytest.mark.parametrize("kind", ["optimizer", "scheduler"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("damage", ["text", "shape", "extra"])
def test_attached_validation(lunar, owner, kind, strict, damage):
    from lunarlearn.nn.optim.optimizers import SGD
    from tests.nn.optim.test_optimizer_state import _train

    model = _attached_model(owner, kind)
    _train(model, SGD(), 1)
    before = model.state_dict()
    state = model.state_dict()
    state["0"]["W"]["master_data"][...] = 42
    parameter = owner == "parameter"
    path = ("1.W." if parameter else "1.") + kind + "."
    fields = (state["1"]["W"] if parameter else state["1"])[kind]
    if damage == "extra":
        fields["unknown"] = 1
        path += "unknown"
        if not strict:
            assert model.load_state_dict(state, strict=False) == ([], [path])
            np.testing.assert_array_equal(model.get_submodule("0").W.data, 42)
            return
    elif damage == "shape" and kind == "optimizer":
        name = "self" if parameter else "W"
        fields["state"][name]["v"] = np.ones(7)
        path += f"state.{name}.v"
    else:
        key = "learning_rate" if kind == "optimizer" else "initial_value"
        fields[key] = "not a number" if damage == "text" else np.ones(7)
        path += key
    with pytest.raises(KeyError if damage == "extra" else ValueError) as exc:
        model.load_state_dict(state, strict=strict)
    _paths(str(exc.value), path)
    np.testing.assert_equal(model.state_dict(), before)


@pytest.mark.parametrize("owner", ["layer", "parameter", "shared"])
def test_attached_adam_resume(lunar, owner):
    from lunarlearn.nn.optim.optimizers import SGD
    from tests.nn.optim.test_optimizer_state import _train

    model = _attached_model(owner, "adam")
    optimizer = SGD()
    _train(model, optimizer, 2)
    saved = model.state_dict()
    restored = _attached_model(owner, "adam", seed=17)
    assert restored.load_state_dict(saved) == ([], [])
    layer = restored.get_submodule("1")
    attached = layer.W.optimizer if owner == "parameter" else layer.optimizer
    assert len(attached.state) == {"parameter": 1, "layer": 2, "shared": 4}[owner]
    _train(model, optimizer, 2)
    _train(restored, SGD(), 2)
    np.testing.assert_equal(restored.state_dict(), model.state_dict())


@pytest.mark.parametrize("scheduler", [False, True])
def test_shared_optimizer_conflict(lunar, scheduler):
    from lunarlearn.nn.optim.schedulers import CosineAnnealing

    model = _attached_model("shared", "adam")
    opt = model.get_submodule("1").optimizer
    if scheduler:
        opt.scheduler = CosineAnnealing(opt, "learning_rate", max_epochs=4)
    state = model.state_dict()
    path = "optimizer"
    if scheduler:
        state["1"]["optimizer"]["scheduler"]["epoch"] = 2
        path += ".scheduler"
    else:
        state["1"]["optimizer"]["learning_rate"] = 0.4
    with pytest.raises(ValueError, match="Conflicting shared state") as exc:
        model.load_state_dict(state)
    _paths(str(exc.value), "0." + path, "1." + path)


@pytest.mark.parametrize("missing", [False, True])
def test_parameter_optimizer_key(lunar, missing):
    plain = _attached_model("parameter", None)
    attached = _attached_model("parameter", "optimizer")
    source, target = (plain, attached) if missing else (attached, plain)
    state = source.state_dict()
    path = "1.W.optimizer"
    with pytest.raises(KeyError, match=re.escape(path)):
        target.load_state_dict(state)
    expected = ([path], []) if missing else ([], [path])
    assert target.load_state_dict(state, strict=False) == expected


def test_standalone_parameter_attachment_atomicity(lunar):
    from lunarlearn.nn.optim.schedulers import CosineAnnealing

    param = _attached_model("parameter", "optimizer").get_submodule("1").W
    param.scheduler = CosineAnnealing(param, "lr_scale", max_epochs=6)
    before = param.state_dict()
    state = param.state_dict()
    state["master_data"][...] = 42
    state["optimizer"]["learning_rate"] = 0.8
    state["scheduler"]["epoch"] = "bad"
    with pytest.raises(ValueError, match=r"Parameter\.scheduler\.epoch"):
        param.load_state_dict(state)
    np.testing.assert_equal(param.state_dict(), before)
    param.load_state_dict({"optimizer": state["optimizer"]})
    assert param.optimizer.learning_rate == 0.8


# Added in review F4.3-C, session 2 (D-076).
@pytest.mark.parametrize("kind", ["optimizer", "scheduler"])
def test_standalone_parameter_rejects_unattached_state(lunar, kind):
    source = _attached_model("parameter", kind).get_submodule("1").W
    target = _attached_model("parameter", None, seed=17).get_submodule("1").W
    before = target.state_dict()
    state = source.state_dict()
    assert kind in state and getattr(target, kind) is None
    with pytest.raises(KeyError, match=re.escape(f"Parameter.{kind}")):
        target.load_state_dict({"master_data": state["master_data"], kind: state[kind]})
    np.testing.assert_equal(target.state_dict(), before)


@pytest.mark.gpu
@pytest.mark.parametrize("destination,via_numpy", [("cpu", False), ("cpu", True), ("gpu", False)])
@pytest.mark.parametrize("array_target", [False, True])
def test_lr_scale_resume(lunar, gpu, destination, via_numpy, array_target):
    from lunarlearn.nn.optim.optimizers import SGD
    from tests.nn.optim.test_optimizer_state import _assert_tree, _model, _to_cpu, _train

    if destination == "cpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    model = _model()
    layer = model.get_submodule("1")
    layer.lr_scale = backend.xp.array(0.5, dtype="float32")
    layer.W.lr_scale = backend.xp.array(0.25, dtype="float32")
    saved = model.state_dict()
    if via_numpy:
        saved = _to_cpu(saved, gpu)
    _train(model, SGD(), 1)

    if destination == "cpu":
        backend.use_cpu()
    else:
        backend.use_gpu(warmup=False)
    restored = _model(seed=171)
    layer = restored.get_submodule("1")
    if array_target:
        for target in (layer, layer.W):
            target.lr_scale = backend.xp.array(1., dtype="float64")
    restored.load_state_dict(saved)
    for target, scale in [(layer, 0.5), (layer.W, 0.25)]:
        if array_target:
            assert isinstance(target.lr_scale, backend.xp.ndarray)
            assert target.lr_scale.dtype == np.float64
        else:
            assert isinstance(target.lr_scale, float)
        assert target.lr_scale == scale
    _train(restored, SGD(), 1)
    for name, param in restored.named_parameters():
        expected = dict(model.named_parameters())[name].data
        _assert_tree(param.data, _to_cpu(expected, gpu), exact=False)


@pytest.mark.parametrize("child", ["regularizer", "normalization"])
def test_standalone_penalty_atomicity(lunar, child):
    from lunarlearn.nn.optim.schedulers import CosineAnnealing
    from lunarlearn.nn.regularizers import L2

    param = _attached_model("parameter", "adam").get_submodule("1").W
    param.scheduler = CosineAnnealing(param, "lr_scale", max_epochs=6)
    param.regularizer = L2()
    param.normalization = WeightNorm(param)
    before = param.state_dict()
    state = param.state_dict()
    state["master_data"][...] = 42
    state["optimizer"]["learning_rate"] = 0.8
    state["scheduler"]["epoch"] = 2
    if child == "regularizer":
        state[child]["bogus"] = 1
    else:
        state[child]["g_master_data"] = np.zeros(7)
    with pytest.raises(ValueError, match=f"Parameter[.]{child}"):
        param.load_state_dict(state)
    np.testing.assert_equal(param.state_dict(), before)


# Added in review F4.3-C, session 3 (D-076).
@pytest.mark.parametrize("array_target", [False, True])
def test_zero_dim_setting_takes_destination_form(lunar, array_target):
    from tests.nn.optim.test_optimizer_state import _model

    model = _model()
    layer = model.get_submodule("1")
    layer.lr_scale = np.array(0.5, dtype=np.float32)
    layer.W.lr_scale = np.array(0.25, dtype=np.float32)
    state = model.state_dict()

    restored = _model(seed=17)
    layer = restored.get_submodule("1")
    if array_target:
        for target in (layer, layer.W):
            target.lr_scale = np.array(1., dtype=np.float64)
    restored.load_state_dict(state)
    for target, saved, scale in [(layer, state["1"]["lr_scale"], 0.5), (layer.W, state["1"]["W"]["lr_scale"], 0.25)]:
        if array_target:
            # A current array keeps its type and receives a copy.
            assert type(target.lr_scale) is np.ndarray and target.lr_scale.dtype == np.float64
            assert not np.shares_memory(target.lr_scale, saved)
        else:
            assert type(target.lr_scale) is float
        assert target.lr_scale == scale


# Added in review F4.3-C, session 3 (D-076).
@pytest.mark.parametrize("child", ["regularizer", "normalization"])
@pytest.mark.parametrize("case", ["unattached", "damaged"])
def test_standalone_penalty_without_other_attachments(lunar, child, case):
    from lunarlearn.nn.regularizers import L2

    def penalized(seed):
        param = _attached_model("parameter", None, seed=seed).get_submodule("1").W
        param.regularizer = L2()
        param.normalization = WeightNorm(param)
        return param

    source = penalized(42)
    target = _attached_model("parameter", None, seed=17).get_submodule("1").W if case == "unattached" else penalized(17)
    before = target.state_dict()
    state = source.state_dict()
    if case == "damaged":
        if child == "regularizer":
            state[child]["bogus"] = 1
        else:
            state[child]["g_master_data"] = np.zeros(7)
    # Only the weights and one penalty, without an optimizer or scheduler in the snapshot.
    with pytest.raises(KeyError if case == "unattached" else ValueError, match=f"Parameter[.]{child}"):
        target.load_state_dict({"master_data": state["master_data"], child: state[child]})
    np.testing.assert_equal(target.state_dict(), before)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("owner", ["weight", "layer", "standalone"])
@pytest.mark.parametrize("value", [0.5, "abc", 1j])
def test_invalid_setting_is_atomic(lunar, strict, owner, value):
    from tests.nn.optim.test_optimizer_state import _model

    model = _model()
    layer = model.get_submodule("1")
    target = layer if owner == "layer" else layer.W
    if value == 0.5:
        target.lr_scale = np.ones(2)

    if owner == "standalone":
        before = target.state_dict()
        with pytest.raises(ValueError, match=r"Parameter\.lr_scale"):
            target.load_state_dict({"master_data": np.full(target.shape, 42.), "lr_scale": np.array(value)})
        np.testing.assert_equal(target.state_dict(), before)
        return

    before = model.state_dict()
    state = model.state_dict()
    state["0"]["W"]["master_data"][...] = 42
    settings = state["1"] if owner == "layer" else state["1"]["W"]
    settings["lr_scale"] = np.array(value)
    path = r"1\.lr_scale" if owner == "layer" else r"1\.W\.lr_scale"
    with pytest.raises(ValueError, match=path):
        model.load_state_dict(state, strict=strict)
    np.testing.assert_equal(model.state_dict(), before)


def _mode_container(kind):
    layers = [Dense(2), Dropout(0.5)]
    if kind == "seq":
        return Sequential(*layers)
    if kind == "list":
        return ModuleList(layers)
    if kind == "seq_list":
        return Sequential(ModuleList(layers))
    return ModuleList([Sequential(*layers)])


@pytest.mark.parametrize("kind", ["seq", "list", "seq_list", "list_seq"])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("via_file", [False, True])
def test_container_mode_round_trip(lunar, tmp_path, kind, training, via_file):
    from lunarlearn.utils.state_file import load, save

    # D-123 includes the mode in checkpoints, unlike torch.nn.Module.
    model = _mode_container(kind)
    if not training:
        model.eval()
    if via_file:
        path = tmp_path / "model.npz"
        save(model, path)
        state = load(path)
    else:
        state = model.state_dict()
    assert state["training"] is training
    if kind in ("seq_list", "list_seq"):
        assert state["0"]["training"] is training

    if training:
        model.eval()
    else:
        model.train()
    assert model.load_state_dict(state) == ([], [])
    assert all(module.training is training for module in model.modules())


@pytest.mark.parametrize("training", [True, False])
def test_container_trainer_mode(lunar, training):
    from lunarlearn.nn.loss import CrossEntropy
    from lunarlearn.nn.optim.optimizers import Adam
    from lunarlearn.train.trainer import Trainer

    model = _mode_container("seq")
    model(Tensor(np.ones((2, 3))))
    trainer = Trainer(model, Adam(learning_rate=0.01), CrossEntropy())
    if not training:
        model.eval()
    state = trainer.state_dict()
    assert state["model"]["training"] is training
    if training:
        model.eval()
    else:
        model.train()
    trainer.load_state_dict(state)
    assert all(module.training is training for module in model.modules())


_LAYER_SETTINGS = {
    "lr_scale": 0.5, "base_lr": 0.03, "frozen": True,
    "weight_decay": 0.01, "weight_decay_scale": 0.25, "decay_exempt": True,
}


def test_container_layer_settings(lunar):
    source = _mode_container("list")
    for name, value in _LAYER_SETTINGS.items():
        setattr(source, name, value)
    state = source.state_dict()
    target = _mode_container("list")
    assert {"base_lr", "weight_decay"}.isdisjoint(target.state_dict())
    assert target.load_state_dict(state) == ([], [])
    for name, value in _LAYER_SETTINGS.items():
        assert state[name] == getattr(target, name) == value


@pytest.mark.parametrize("kind", ["seq", "list"])
def test_container_legacy_state(lunar, kind):
    state = _mode_container(kind).state_dict()
    state.pop("training", None)
    target = _mode_container(kind)
    target.eval()
    if kind == "list":
        for name, value in _LAYER_SETTINGS.items():
            state.pop(name, None)
            setattr(target, name, value)
    assert target.load_state_dict(state, strict=True) == ([], [])
    assert target.training is False
    assert target.get_submodule("0").training is True
    if kind == "list":
        for name, value in _LAYER_SETTINGS.items():
            assert getattr(target, name) == value


@pytest.mark.parametrize("kind", ["seq_list", "list_seq"])
def test_container_extra_key(lunar, kind):
    model = _mode_container(kind)
    state = model.state_dict()
    state["0"]["x"] = 42
    with pytest.raises(KeyError) as exc:
        model.load_state_dict(state, strict=True)
    _paths(str(exc.value), "0.x")
    assert model.load_state_dict(state, strict=False) == ([], ["0.x"])


def test_container_sequential_paths(lunar):
    model = _mode_container("seq")
    model(Tensor(np.ones((2, 3))))
    state = model.state_dict()
    assert set(state) == {"_type", "num_layers", "training", "0", "1"}
    assert state["num_layers"] == 2
    assert set(dict(model.named_parameters())) == {"0.W", "0.b"}
    assert {"W", "b"} <= state["0"].keys()


# =====================================================================
# F7.5a (D-215): loaded buffers keep the dtype and device of the model
# =====================================================================

def _use(device, dtype):
    if device == "gpu":
        backend.use_gpu(warmup=False)
    else:
        backend.use_cpu()
    backend.set_dtype(dtype)


_DTYPE_PAIRS = [
    ("float64", "float32"),
    ("float32", "float64"),
    ("float32", "float32"),
    ("float64", "float64"),
]
_DEVICE_PAIRS = [
    ("cpu", "cpu"),
    pytest.param("gpu", "gpu", marks=pytest.mark.gpu),
    pytest.param("cpu", "gpu", marks=pytest.mark.gpu),
    pytest.param("gpu", "cpu", marks=pytest.mark.gpu),
]


@pytest.mark.parametrize("warm", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("start,end", _DEVICE_PAIRS)
@pytest.mark.parametrize("saved,own", _DTYPE_PAIRS)
def test_buffers_keep_model_dtype(lunar, saved, own, start, end, warm):
    values = np.random.randn(4, 3, 2, 2)
    _use(start, saved)
    source = BatchNorm2D()
    source(Tensor(values * [[[2.]], [[3.]], [[5.]]] + 0.1, dtype=saved))
    state = source.state_dict()

    _use(end, own)
    x = Tensor(values, dtype=own)
    target = BatchNorm2D()
    if warm:
        target(x)
    # The dtype of the model decides, not the current default.
    backend.set_dtype(saved)
    assert target.load_state_dict(state) == ([], [])
    backend.set_dtype(own)
    target.eval()
    y = target(x)

    ref = nn.BatchNorm2d(3).to(getattr(torch, own))
    weights = {
        "weight": state["W"]["master_data"], "bias": state["b"]["master_data"],
        "running_mean": state["running_mean"], "running_var": state["running_var"],
    }
    # torch also casts the saved values to the dtype of its own buffers.
    ref.load_state_dict({k: to_torch(v).flatten() for k, v in weights.items()}, strict=False)
    ref.eval()
    for name in ("running_mean", "running_var"):
        buffer = getattr(target, name)
        assert backend.device_of(buffer) == end and buffer.dtype == own, name
        np.testing.assert_array_equal(
            backend.to_device(buffer, "cpu").ravel(), getattr(ref, name).numpy(), err_msg=name
        )
    assert y.device == end and y.data.dtype == own
    assert_close_torch(y, ref(to_torch(x)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("warm", [False, True], ids=["before", "after"])
def test_loaded_buffers_are_independent(lunar, device, warm):
    _use(device, "float64")
    x = Tensor(np.random.randn(4, 3, 2, 2))
    source, target = BatchNorm2D(), BatchNorm2D()
    source(x)
    if warm:
        target(x)
    state = source.state_dict()
    target.load_state_dict(state)
    target.eval()
    target(x)
    for name in ("running_mean", "running_var"):
        saved, buffer = state[name], getattr(target, name)
        expected = saved.copy()
        buffer += 1
        np.testing.assert_array_equal(backend.to_device(saved, "cpu"), backend.to_device(expected, "cpu"))
        saved[...] = -7
        np.testing.assert_array_equal(backend.to_device(buffer, "cpu"), backend.to_device(expected + 1, "cpu"))


def _on_cpu(state):
    if isinstance(state, dict):
        return {key: _on_cpu(value) for key, value in state.items()}
    return backend.to_device(state, "cpu") if backend.is_array(state) else state


class _Counter(Module):
    def __init__(self):
        super().__init__()
        self.count = backend.xp.array([3, 5], dtype=np.int64)

    def forward(self, x):
        return x


def _counting_model():
    return Sequential(Dense(2), BatchNorm1D(), _Counter())


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("path,dtype", [("1.running_var", "complex128"), ("2.count", "float64")])
def test_lossy_buffer_dtype_is_atomic(lunar, device, strict, path, dtype):
    _use(device, "float64")
    model = _counting_model()
    model(Tensor(np.random.randn(4, 3)))
    before = _on_cpu(model.state_dict())
    state = model.state_dict()
    # Valid entries before and after the wrong one must not be written either.
    state["0"]["W"]["master_data"][...] = 42
    state["1"]["running_mean"][...] = 42
    state["2"]["count"][...] = 42
    layer, name = path.split(".")
    own = state[layer][name].dtype
    state[layer][name] = state[layer][name].astype(dtype)
    with pytest.raises(ValueError) as error:
        model.load_state_dict(state, strict=strict)
    message = str(error.value)
    _paths(message, path)
    assert dtype in message and str(own) in message
    np.testing.assert_equal(_on_cpu(model.state_dict()), before)


@pytest.mark.parametrize("strict", [True, False])
def test_lossy_deferred_buffer_dtype(lunar, strict):
    x = Tensor(np.random.randn(4, 3))
    source, target = _counting_model(), _counting_model()
    source(x)
    state = source.state_dict()
    state["1"]["running_var"] = state["1"]["running_var"] + 0j
    target.load_state_dict(state, strict=strict)
    target.eval()
    # The buffer appears in the first forward, so its dtype is known only then.
    for _ in range(2):
        with pytest.raises(ValueError) as error:
            target(x)
        _paths(str(error.value), "1.running_var")
        assert target.get_submodule("1").W is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_integer_state_loads_into_buffers(lunar, device):
    _use(device, "float64")
    model = _counting_model()
    model(Tensor(np.random.randn(4, 3)))
    state = model.state_dict()
    state["1"]["running_mean"] = backend.xp.array([[-2, 7]], dtype=np.int64)
    state["2"]["count"] = backend.xp.array([8, 9], dtype=np.int32)
    assert model.load_state_dict(state) == ([], [])
    mean, count = model.get_submodule("1").running_mean, model.get_submodule("2").count
    assert mean.dtype == np.float64 and count.dtype == np.int64
    np.testing.assert_array_equal(backend.to_device(mean, "cpu"), [[-2, 7]])
    np.testing.assert_array_equal(backend.to_device(count, "cpu"), [8, 9])


# ============================================================================
# Statistics of the last forward pass are not state (D-290)
# ============================================================================

_STATISTICS = ("mu", "logvar", "last_input", "last_output")


def _statistics_model(base, declared=False, block=False, finish=lambda t: t):
    """Encoder that keeps the attributes read by InformationBottleneck and Jacobian.

    finish maps each statistic before the assignment, and block runs the whole
    encoder, including these assignments, inside CheckpointBlock.
    """
    class Encoder(base):
        def __init__(self):
            super().__init__()
            if declared:
                self.mu = self.logvar = self.last_input = self.last_output = None
            self.trainable = True
            self.to_mu, self.to_logvar = Dense(2), Dense(2)
            self.to_mu.initialize((3,))
            self.to_logvar.initialize((3,))
            self.center = Tensor(np.zeros((1, 2)))

        def forward(self, x):
            self.last_input = x
            self.mu, self.logvar = finish(self.to_mu(x)), finish(self.to_logvar(x))
            self.last_output = finish(self.mu * self.logvar)
            # A running mean is the result of an operation too, but it is state.
            self.center = 0.9 * self.center + 0.1 * self.mu.detach().mean(axis=0, keepdims=True)
            return self.last_output

    encoder = Encoder()
    return (CheckpointBlock(encoder) if block else encoder), encoder


def _run_statistics(model, batch, mode="forward"):
    x = Tensor(np.random.default_rng(batch).normal(size=(batch, 3)), requires_grad=mode != "no_grad")
    if mode == "no_grad":
        with backend.no_grad():
            model(x)
        return
    out = model(x)
    if mode == "backward":
        out.sum().backward()


def _statistics_target(target, *args, **kwargs):
    """Return a new model or one that has just seen a batch of another size."""
    model, encoder = _statistics_model(*args, **kwargs)
    if target != "new":
        _run_statistics(model, 5, target)
    return model, encoder


def _check_statistics_load(model, encoder, state, source, strict=True):
    before = {name: vars(encoder)[name] for name in _STATISTICS if name in vars(encoder)}
    values = {name: value.data.copy() for name, value in before.items() if value is not None}
    assert model.load_state_dict(state, strict=strict) == ([], [])
    after = {name: vars(encoder)[name] for name in _STATISTICS if name in vars(encoder)}
    assert after.keys() == before.keys()
    assert all(after[name] is value for name, value in before.items())
    for name, value in values.items():
        np.testing.assert_array_equal(after[name].data, value)
    for get in (lambda m: m.to_mu.W, lambda m: m.to_logvar.b, lambda m: m.center):
        np.testing.assert_array_equal(get(encoder).data, get(source).data)


@pytest.mark.parametrize("target", ["new", "forward", "no_grad"])
@pytest.mark.parametrize("mode", ["forward", "backward", "no_grad"])
@pytest.mark.parametrize("block", [False, True], ids=["plain", "checkpoint"])
@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "declared"])
@pytest.mark.parametrize("base", [Module, BaseLayer])
@pytest.mark.xfail(strict=True, reason="K-1039")
def test_forward_statistics_are_not_state(lunar, base, declared, block, mode, target):
    model, source = _statistics_model(base, declared, block)
    _run_statistics(model, 3, mode)
    state = model.state_dict()
    saved = state["block"] if block else state
    assert not saved.keys() & set(_STATISTICS)
    assert {"to_mu", "to_logvar", "center"} <= saved.keys()
    _check_statistics_load(*_statistics_target(target, base, declared, block), state, source)


@pytest.mark.parametrize("base", [
    pytest.param(Module, marks=pytest.mark.xfail(strict=True, reason="K-1039")), BaseLayer])
def test_declared_statistics_before_forward(lunar, base):
    source, _ = _statistics_model(base, declared=True)
    assert not source.state_dict().keys() & set(_STATISTICS)


# clone() and astype() return the values of an operation as well.
@pytest.mark.parametrize("finish", [Tensor.clone, lambda t: t.astype("float32")], ids=["clone", "astype"])
@pytest.mark.parametrize("mode", ["forward", "no_grad"])
@pytest.mark.parametrize("base", [Module, BaseLayer])
@pytest.mark.xfail(strict=True, reason="K-1039")
def test_copied_forward_statistics_are_not_state(lunar, base, mode, finish):
    model, source = _statistics_model(base, finish=finish)
    _run_statistics(model, 3, mode)
    state = model.state_dict()
    assert not state.keys() & set(_STATISTICS)
    _check_statistics_load(*_statistics_target("no_grad", base, finish=finish), state, source)


@pytest.mark.parametrize("entries", ["tensor", "none"])
@pytest.mark.parametrize("via_file", [False, True], ids=["dict", "npz"])
@pytest.mark.parametrize("target", ["new", "forward", "no_grad"])
@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "declared"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("base", [Module, BaseLayer])
def test_statistics_of_older_files_are_skipped(lunar, request, tmp_path, base, strict, declared, target, via_file, entries):
    if not (base is Module and declared and target == "new" and entries == "none"):
        request.applymarker(pytest.mark.xfail(strict=True, reason="K-1039"))
    source, _ = _statistics_model(base)
    _run_statistics(source, 3)
    state = source.state_dict()
    for name in _STATISTICS:
        value = np.full((3, 2), 7.)
        state[name] = None if entries == "none" else {
            "data": value, "grad": value if name == "mu" else None, "requires_grad": True}
    if via_file:
        lunarlearn.save(state, tmp_path / "old.npz")
        state = lunarlearn.load(tmp_path / "old.npz")
    model, encoder = _statistics_target(target, base, declared)
    _check_statistics_load(model, encoder, state, source, strict)


def _constant_model(base, name, value):
    class Constant(base):
        def __init__(self):
            super().__init__()
            setattr(self, name, value)

    return Constant()


def _raw(value):
    return value if isinstance(value, np.ndarray) else value.data


# A plain Tensor called last_input is always the input of the last forward pass.
@pytest.mark.parametrize("name,kind", [
    (name, kind) for name in _STATISTICS for kind in (Parameter, Tensor, np.array)
    if (name, kind) != ("last_input", Tensor)
])
@pytest.mark.parametrize("base", [Module, BaseLayer])
def test_constants_under_statistic_names_are_state(lunar, base, name, kind):
    source = _constant_model(base, name, kind([[1., -2.]]))
    target = _constant_model(base, name, kind([[0., 0.]]))
    before = getattr(target, name)
    state = source.state_dict()
    assert name in state
    assert target.load_state_dict(state) == ([], [])
    np.testing.assert_array_equal(_raw(getattr(target, name)), [[1., -2.]])
    assert type(getattr(target, name)) is type(before)

    del state[name]
    with pytest.raises(KeyError) as error:
        target.load_state_dict(state)
    _paths(str(error.value), name)
    with pytest.raises(ValueError, match="shape"):
        _constant_model(base, name, kind([0., 0., 0.])).load_state_dict(source.state_dict())


@pytest.mark.parametrize("base", [Module, BaseLayer])
def test_copied_constant_is_state(lunar, base):
    # Copying a leaf does not make it a result of the forward pass.
    source = _constant_model(base, "mu", Tensor([1., -2.]).astype("float32").clone())
    target = _constant_model(base, "mu", Tensor([0., 0.]))
    assert target.load_state_dict(source.state_dict()) == ([], [])
    np.testing.assert_array_equal(target.mu.data, [1., -2.])


@pytest.mark.parametrize("kind", [Parameter, np.array])
@pytest.mark.parametrize("base", [Module, BaseLayer])
def test_unknown_weight_under_statistic_name_is_unexpected(lunar, base, kind):
    state = _constant_model(base, "mu", kind([1., 2.])).state_dict()
    with pytest.raises(KeyError) as error:
        _constant_model(base, "other", None).load_state_dict(state)
    _paths(str(error.value), "mu")


def test_array_loads_into_declared_statistic_name(lunar):
    # A buffer created in the first forward pass has only a None placeholder before it.
    target = _constant_model(Module, "mu", None)
    state = _constant_model(Module, "mu", np.array([1., 2.])).state_dict()
    assert target.load_state_dict(state) == ([], [])
    np.testing.assert_array_equal(target.mu, [1., 2.])


class _LazyEncoder(BaseLayer):
    """Weights and statistics both appear in the first forward pass."""

    def __init__(self):
        super().__init__(trainable=True)

    def initialize(self, input_shape):
        self.W = Parameter(np.random.randn(input_shape[-1], 2))

    def forward(self, x):
        if self.W is None:
            self.initialize(x.shape)
        self.last_input, self.mu = x, x @ self.W.to_compute()
        return self.mu


@pytest.mark.parametrize("old", [False, True], ids=["current", "older"])
@pytest.mark.xfail(strict=True, reason="K-1039")
def test_deferred_load_without_statistics(lunar, old):
    source, target = _LazyEncoder(), _LazyEncoder()
    source(Tensor(np.ones((3, 4))))
    state = source.state_dict()
    if old:
        state["mu"] = {"data": np.ones((3, 2)), "grad": None, "requires_grad": True}
    assert target.load_state_dict(state) == ([], [])
    x = Tensor(np.arange(20.).reshape(5, 4))
    out = target(x)
    np.testing.assert_array_equal(target.W.data, source.W.data)
    np.testing.assert_array_equal(out.data, x.data @ source.W.data)
