"""Grouped convolutions against PyTorch, including D-071 padding and lazy state."""

from math import prod

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers.conv_nd import Conv1D, Conv2D, Conv3D
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.flatten import Flatten
from lunarlearn.nn.layers.relu import ReLU
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


_LAYERS = {Conv1D: F.conv1d, Conv2D: F.conv2d, Conv3D: F.conv3d}
_SPATIAL = {Conv1D: (11,), Conv2D: (7, 11), Conv3D: (5, 7, 8)}


def _axes(value, dim):
    return tuple(map(int, value)) if isinstance(value, tuple) else (int(value),) * dim


def _check_conv(cls, kernel_size, *, strides=1, padding=0, dilation=1, groups=1,
                bias=True, activation="linear", w_init="he", reference_activation=None, batch=2):
    spatial = _SPATIAL[cls]
    dim = len(spatial)
    channels, filters = 4, 8
    layer = cls(filters, kernel_size, strides=strides, padding=padding, dilation=dilation,
                groups=groups, bias=bias, activation=activation, w_init=w_init)
    layer.initialize((channels, *spatial))

    # Generate the same independent data on the host for both devices. LunarLearn
    # may store a separate group axis, while torch folds it into the output axis.
    xp = backend.xp
    rng = np.random.default_rng(33)
    kernel = _axes(kernel_size, dim)
    values = rng.normal(size=(batch, channels, *spatial)).astype(backend.DTYPE)
    weights = rng.normal(scale=0.2, size=(filters, channels // groups, *kernel)).astype(backend.DTYPE)
    layer.W.data[...] = xp.asarray(weights).reshape(layer.W.shape)
    ref_w = to_torch(weights, requires_grad=True)
    ref_b = None
    if bias:
        offsets = np.linspace(-0.4, 0.6, filters, dtype=backend.DTYPE)
        layer.b.data[...] = xp.asarray(offsets).reshape(layer.b.shape)
        ref_b = to_torch(offsets, requires_grad=True)
    else:
        assert layer.b is None

    ref_x = to_torch(values, requires_grad=True)
    stride = _axes(strides, dim)
    dil = _axes(dilation, dim)
    conv = _LAYERS[cls]
    if padding == "same":
        # F.pad lists the last spatial axis first. Odd totals put the extra cell on the right.
        totals = [d * (k - 1) for d, k in zip(dil, kernel, strict=True)]
        pad = [p for t in reversed(totals) for p in (t // 2, t - t // 2)]
        expected = conv(F.pad(ref_x, pad), ref_w, ref_b, stride, 0, dil, groups)
        size = tuple((n + s - 1) // s for n, s in zip(spatial, stride, strict=True))
        assert expected.shape[2:] == size
        if all(s == 1 for s in stride):
            torch.testing.assert_close(expected, conv(ref_x, ref_w, ref_b, stride, "same", dil, groups))
    else:
        expected = conv(ref_x, ref_w, ref_b, stride, _axes(padding, dim), dil, groups)
    if reference_activation is not None:
        expected = reference_activation(expected)

    x = Tensor(values, requires_grad=True)
    actual = layer(x)
    assert layer.output_shape == expected.shape[1:]
    assert_close_torch(actual, expected)
    upstream = rng.normal(size=expected.shape).astype(backend.DTYPE)
    actual.backward(xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    assert_close_torch(x.grad, ref_x.grad)
    assert_close_torch(layer.W.grad, ref_w.grad.reshape(layer.W.shape))
    arrays = [actual.data, x.grad, layer.W.data, layer.W.grad]
    if bias:
        assert_close_torch(layer.b.grad, ref_b.grad.reshape(layer.b.shape))
        arrays.extend([layer.b.data, layer.b.grad])
    for array in arrays:
        assert isinstance(array, xp.ndarray)
        assert array.dtype == backend.DTYPE


@pytest.mark.parametrize("cls,kernel,options", [
    pytest.param(Conv1D, 3, {}, id="1d-valid"),
    pytest.param(Conv1D, 4, dict(strides=2, padding=2, groups=2, dilation=2), id="1d-groups"),
    pytest.param(Conv1D, 1, dict(groups=4, bias=False, padding=(1,)), id="1d-depthwise"),
    pytest.param(Conv2D, (2, 3), dict(strides=(2, 1), dilation=(1, 2)), id="2d-rectangular"),
    pytest.param(Conv2D, (3, 2), dict(padding=(1, 2), groups=2, bias=False), id="2d-groups"),
    pytest.param(Conv2D, 3, dict(padding=1, groups=4), id="2d-depthwise"),
    pytest.param(Conv2D, 1, dict(strides=3, bias=False), id="2d-pointwise"),
    pytest.param(Conv3D, (2, 3, 4), dict(strides=(1, 2, 3), padding=1), id="3d-box"),
    pytest.param(Conv3D, (2, 1, 3), dict(dilation=(2, 1, 2), groups=2, bias=False), id="3d-groups"),
    pytest.param(Conv3D, 1, dict(padding=(0, 1, 2), groups=4), id="3d-depthwise"),
    pytest.param(Conv3D, (2, 3, 4), dict(strides=(3, 1, 2), padding="same"), id="3d-same"),
    # The stride skips inputs and leaves an uncovered end on at least one axis.
    pytest.param(Conv1D, 3, dict(strides=4, dilation=2, groups=4, batch=1), id="1d-gaps"),
    pytest.param(Conv1D, 11, dict(groups=2), id="1d-full"),
    pytest.param(Conv2D, (2, 3), dict(strides=(4, 5), dilation=(2, 1), groups=4), id="2d-gaps"),
    pytest.param(Conv2D, (7, 11), dict(batch=1), id="2d-full"),
    pytest.param(Conv3D, (2, 3, 2), dict(strides=(4, 4, 5), dilation=(1, 2, 1), groups=4), id="3d-gaps"),
    pytest.param(Conv3D, (5, 7, 8), dict(groups=2, batch=1), id="3d-full"),
])
def test_conv_matches_torch(ops_backend, cls, kernel, options):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    _check_conv(cls, kernel, **options)


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("cls,kernel,dilation", [
    (Conv1D, 3, 1), (Conv1D, 4, 1),
    (Conv2D, (2, 3), 1), (Conv2D, (3, 4), 2),
    (Conv3D, (2, 3, 4), (1, 2, 1)), (Conv3D, 3, 2),
])
def test_conv_same(lunar, cls, kernel, dilation, stride):
    _check_conv(cls, kernel, padding="same", strides=stride, dilation=dilation)


@pytest.mark.parametrize("cls,small,large", [
    (Conv1D, (16,), (21,)),
    (Conv2D, (16, 16), (20, 24)),
    (Conv3D, (4, 5, 6), (7, 6, 8)),
])
def test_conv_reuses_weights_across_shapes(lunar, cls, small, large):
    layer = cls(3, 3, strides=2, padding=1, w_init="he")
    rng = np.random.default_rng(35)
    for step, (batch, spatial) in enumerate([(2, small), (1, large), (3, small)]):
        values = rng.normal(size=(batch, 2, *spatial))
        actual = layer(Tensor(values))
        if step == 0:
            weight, bias = layer.W, layer.b
            ref_w = to_torch(weight.data).reshape(3, 2, *((3,) * len(small)))
            ref_b = to_torch(bias.data).reshape(3)
        assert layer.W is weight and layer.b is bias
        expected = _LAYERS[cls](to_torch(values), ref_w, ref_b, stride=2, padding=1)
        assert layer.output_shape == expected.shape[1:]
        assert_close_torch(actual, expected)


def _square(x):
    return x * x


@pytest.mark.parametrize("activation,reference", [
    pytest.param(None, None),
    pytest.param(_square, torch.square),
    pytest.param("tanh", torch.tanh),
])
def test_conv_activation(lunar, activation, reference):
    _check_conv(Conv2D, (2, 3), activation=activation, w_init="auto", reference_activation=reference)


@pytest.mark.parametrize("cls", _LAYERS)
def test_conv_defaults_and_lazy_state(lunar, cls):
    source = cls(3, 2)
    spatial = _SPATIAL[cls]
    source.initialize((2, *spatial))
    source.b.data[...] = np.arange(3.0).reshape(source.b.shape)
    values = np.random.default_rng(36).normal(size=(2, 2, *spatial))
    weight = to_torch(source.W.data).reshape(3, 2, *((2,) * len(spatial)))
    expected = _LAYERS[cls](to_torch(values), weight, torch.arange(3, dtype=torch.float64))
    target = cls(3, 2)
    target.load_state_dict(source.state_dict())
    assert target.W is None
    assert_close_torch(target(Tensor(values)), expected)
    assert_close_torch(source(Tensor(values)), expected)


@pytest.mark.parametrize("cls", _LAYERS)
def test_conv_parameter_settings(lunar, cls):
    layer = cls(3, 2, w_init="he")
    layer.set_param("W", frozen=True, lr_scale=0.25)
    layer.set_param("b", decay_exempt=True, lr_scale=0.5)
    layer.initialize((2, *_SPATIAL[cls]))
    assert layer.W.frozen and layer.W.lr_scale == 0.25
    assert layer.b.decay_exempt and layer.b.lr_scale == 0.5


@pytest.mark.parametrize("cls", _LAYERS)
def test_conv_constructor_preserves_options(lunar, cls):
    dim = len(_SPATIAL[cls])
    layer = cls(6, (3,) * dim, strides=(2,) * dim, padding=1, activation="relu",
                w_init="he", uniform=True, gain=1.5, groups=2, dilation=2, bias=False)
    assert layer.filters == 6
    assert layer.kernel_size == (3,) * dim
    assert layer.strides == layer.dilation == (2,) * dim
    assert layer.padding == 1
    assert layer.activation == "relu" and layer.w_init == "he"
    assert layer.uniform and layer.gain == 1.5
    assert layer.groups == 2 and not layer.bias


# K-265 is visible after K-060 and K-203, before the first forward pass.
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("w_init,activation,uniform,gain", [
    pytest.param("auto", "relu", False, 1),
    pytest.param("auto", "linear", False, 1),
    pytest.param("he", "linear", False, 1),
    pytest.param("xavier", "relu", False, 1),
    pytest.param("he", "linear", True, 1.75),
    pytest.param("xavier", "linear", True, 1.75),
])
def test_conv_initialization(lunar, groups, w_init, activation, uniform, gain):
    channels, filters, kernel = 64, 128, (3, 5)
    layer = Conv2D(filters, kernel, groups=groups, activation=activation,
                   w_init=w_init, uniform=uniform, gain=gain)
    layer.initialize((channels, 7, 9))
    fan_in = channels // groups * prod(kernel)
    fan_out = filters // groups * prod(kernel)
    he = w_init == "he" or (w_init == "auto" and activation == "relu")
    std = gain * np.sqrt(2 / (fan_in if he else fan_in + fan_out))
    weights = layer.W.data
    assert weights.size == filters * fan_in
    assert weights.std() == pytest.approx(std, rel=0.1)
    if uniform:
        assert np.abs(weights).max() <= np.sqrt(3) * std


@pytest.mark.parametrize("argument,value", [
    pytest.param("kernel_size", np.int64(2)),
    pytest.param("strides", np.int64(2)),
    pytest.param("padding", np.int64(2)),
    pytest.param("dilation", np.int64(2)),
    pytest.param("kernel_size", (np.int64(2), np.int64(1))),
    pytest.param("strides", (np.int64(2), np.int64(1))),
    pytest.param("padding", (np.int64(2), np.int64(1))),
    pytest.param("dilation", (np.int64(2), np.int64(1))),
])
def test_conv_numpy_options(lunar, argument, value):
    _check_conv(Conv2D, **{"kernel_size": 3, argument: value})


@pytest.mark.parametrize("argument,value", [
    ("kernel_size", 0), ("strides", 0), ("padding", -2), ("dilation", -1),
    ("kernel_size", (3, -2)), ("strides", (0, 2)), ("padding", (1, -3)), ("dilation", (1, 0)),
    ("kernel_size", (3,)), ("strides", (1, 2, 3)), ("padding", (2,)), ("dilation", (2,)),
    ("kernel_size", (2, 1.5)), ("strides", 1.5), ("padding", "invalid"), ("dilation", 2.5),
])
def test_conv_rejects_invalid_spatial_options(lunar, argument, value):
    with pytest.raises(ValueError) as error:
        Conv2D(4, w_init="he", **{"kernel_size": 3, argument: value})
    assert str(value) in str(error.value)


@pytest.mark.parametrize("argument,value", [("activation", "unknown_act"), ("w_init", "unknown_init")])
def test_conv_rejects_invalid_names(lunar, argument, value):
    with pytest.raises(ValueError, match=value):
        Conv2D(4, 3, **{argument: value})


@pytest.mark.parametrize("channels,filters", [(3, 4), pytest.param(4, 5)])
def test_conv_rejects_indivisible_groups(lunar, channels, filters):
    with pytest.raises(ValueError, match="groups"):
        Conv2D(filters, 3, groups=2, w_init="he").initialize((channels, 7, 9))


@pytest.mark.parametrize("argument,value", [
    ("kernel_size", True), ("strides", (1, True)), ("padding", False), ("dilation", (True, 1)),
])
def test_conv_rejects_bool_spatial_options(lunar, argument, value):
    # bool is an int subclass, so without an explicit check True would act as 1.
    with pytest.raises(ValueError, match=argument):
        Conv2D(4, w_init="he", **{"kernel_size": 3, argument: value})


@pytest.mark.parametrize("cls", _LAYERS)
def test_conv_rejects_changed_channel_count(lunar, cls):
    # With 2 groups, 5 channels still give 5 // 2 == 2 channels per group, so
    # only the check keeps the last channel from being silently ignored.
    spatial = _SPATIAL[cls]
    layer = cls(4, 1, groups=2, w_init="he")
    layer(Tensor(np.ones((1, 4, *spatial))))
    with pytest.raises(ValueError, match="channels"):
        layer(Tensor(np.ones((1, 5, *spatial))))


@pytest.mark.parametrize("w_init", ["auto", "he", "xavier"])
def test_conv_groups_draw_independent_weights(lunar, w_init):
    # Each group is a separate draw. Tiling one draw would pass the scale checks
    # in test_conv_initialization, but give every group the same filters.
    groups = 4
    layer = Conv2D(128, (3, 5), groups=groups, w_init=w_init)
    layer.initialize((64, 7, 9))
    flat = layer.W.data.reshape(groups, -1)  # 7680 weights per group
    corr = np.corrcoef(flat)
    off_diagonal = corr[~np.eye(groups, dtype=bool)]
    # Independent draws: |r| ~ 1/sqrt(7680) ~ 0.011, so 0.1 is about 9 standard deviations.
    assert np.abs(off_diagonal).max() < 0.1


@pytest.mark.parametrize("cls", _LAYERS)
@pytest.mark.parametrize("argument", ["filters", "groups"])
def test_conv_bool_channels(lunar, cls, argument):
    with pytest.raises(ValueError, match=argument):
        cls(kernel_size=3, w_init="he", **{"filters": 4, argument: True})


def _classifier():
    return Sequential(Conv2D(6, 3), ReLU(), Flatten(), Dense(3))


@pytest.mark.slow
def test_conv_overfits_one_batch(lunar):
    model = _classifier()
    optimizer = SGD(learning_rate=0.1)
    loss_fn = CrossEntropy()
    x = Tensor(np.random.default_rng(37).normal(size=(12, 2, 6, 7)))
    y = Tensor(np.arange(12) % 3, dtype="int64")
    for _ in range(60):
        model.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step(model.parameters())
    logits = model(x)
    assert loss_fn(logits, y).item() < 0.05
    np.testing.assert_array_equal(logits.data.argmax(axis=1), y.data)


@pytest.mark.gpu
def test_conv_autocast(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    model = _classifier()
    x = Tensor(np.random.default_rng(37).normal(size=(4, 2, 6, 7)).astype(np.float32))
    with amp.autocast():
        logits = model(x)
    assert logits.device == "gpu" and logits.dtype == np.float16
    assert logits.shape == (4, 3)
    assert gpu.isfinite(logits.data).all()
    logits.backward(gpu.ones_like(logits.data))
    assert len(model.parameters()) == 4
    for param in model.parameters():
        assert param.compute.dtype == np.float16
        for array in (param.data, param.grad):
            assert isinstance(array, gpu.ndarray)
            assert array.dtype == np.float32
            assert gpu.isfinite(array).all()


@pytest.mark.gpu
@pytest.mark.parametrize("cls,kernel,options", [
    pytest.param(Conv1D, 3, dict(stride=2, dilation=2), id="1d"),
    pytest.param(Conv2D, (2, 3), dict(stride=(2, 1), groups=2), id="2d"),
    pytest.param(Conv3D, (2, 1, 3), dict(stride=(1, 3, 2), groups=4), id="3d"),
])
def test_conv_autocast_matches_torch(lunar, gpu, monkeypatch, cls, kernel, options):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    spatial, groups = _SPATIAL[cls], options.get("groups", 1)
    layer = cls(8, kernel, strides=options["stride"], dilation=options.get("dilation", 1),
                groups=groups, bias=False, w_init="he")
    layer.initialize((4, *spatial))
    rng = np.random.default_rng(41)
    values = rng.normal(size=(2, 4, *spatial)).astype(np.float32)
    weights = rng.normal(scale=0.2, size=(8, 4 // groups, *_axes(kernel, len(spatial)))).astype(np.float32)
    layer.W.data[...] = gpu.asarray(weights).reshape(layer.W.shape)
    x = Tensor(values, requires_grad=True)
    ref_x, ref_w = (to_torch(v, requires_grad=True) for v in (values, weights))
    expected = _LAYERS[cls](ref_x, ref_w, **options)
    with amp.autocast():
        actual = layer(x)
    assert actual.dtype == np.float16
    upstream = rng.normal(size=expected.shape).astype(np.float16)
    actual.backward(gpu.asarray(upstream))
    expected.backward(to_torch(upstream.astype(np.float32)))
    # Sums of about 20 products of order one, each rounded to 11 significant bits.
    assert_close_torch(actual.data.astype(np.float32), expected, rtol=0, atol=0.02)
    for tensor, ref in ((x, ref_x), (layer.W, ref_w)):
        assert tensor.grad.dtype == np.float32
        assert_close_torch(tensor.grad, ref.grad.reshape(tensor.shape), rtol=5e-3, atol=0.02)


@pytest.mark.gpu
def test_depthwise_graph_keeps_one_column_buffer(lunar, gpu):
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    layer = Conv2D(96, 7, groups=96, padding=3)
    layer.initialize((96, 28, 28))
    x = Tensor(gpu.ones((4, 96, 28, 28), dtype="float32"), requires_grad=True)
    column_bytes = 49 * x.data.nbytes
    # Isolate live graph allocations from cached blocks and previous tests.
    pool = gpu.cuda.MemoryPool()
    with gpu.cuda.using_allocator(pool.malloc):
        y = layer(x)
        assert y.shape == x.shape
        assert pool.used_bytes() < 1.5 * column_bytes
