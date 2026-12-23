"""Transposed convolutions against PyTorch and the independent adjoint identity."""

from math import prod

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers.conv_nd import Conv1D, Conv2D, Conv3D
from lunarlearn.nn.layers.conv_transpose_nd import (
    Conv1DTranspose, Conv2DTranspose, Conv3DTranspose, ConvTransposeND,
)
from lunarlearn.nn.layers.depthwise_separable_conv2d_transpose import DepthwiseSeparableConv2DTranspose
from lunarlearn.nn.layers.relu import ReLU
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch


_LAYERS = {
    Conv1DTranspose: (F.conv_transpose1d, (4,), Conv1D),
    Conv2DTranspose: (F.conv_transpose2d, (4, 5), Conv2D),
    Conv3DTranspose: (F.conv_transpose3d, (3, 4, 5), Conv3D),
}


def _axes(value, dim):
    return tuple(map(int, value)) if isinstance(value, tuple) else (int(value),) * dim


def _parameter(param, values, refs):
    param.data[...] = backend.xp.asarray(values).reshape(param.shape)
    ref = to_torch(values, requires_grad=True)
    refs.append((param, ref))
    return ref


def _compare(layer, values, ref_x, expected, refs, rng):
    xp = backend.xp
    x = Tensor(values, requires_grad=True)
    actual = layer(x)
    assert_close_torch(actual, expected)
    upstream = rng.normal(size=expected.shape).astype(backend.DTYPE)
    actual.backward(xp.asarray(upstream))
    expected.backward(to_torch(upstream))
    for tensor, ref in [(x, ref_x), *refs]:
        assert_close_torch(tensor.grad, ref.grad.reshape(tensor.shape))
        for array in (tensor.data, tensor.grad):
            assert isinstance(array, xp.ndarray)
            assert array.dtype == backend.DTYPE
    assert isinstance(actual.data, xp.ndarray)
    assert actual.dtype == backend.DTYPE
    assert layer.output_shape == expected.shape[1:]


def _check(cls, kernel_size, *, strides=1, padding=0, groups=1, bias=True,
           activation="linear", filters=6, batch=2, **options):
    conv, spatial, _ = _LAYERS[cls]
    dim = len(spatial)
    kernel = _axes(kernel_size, dim)
    stride = _axes(strides, dim)
    dilation = _axes(options.get("dilation", 1), dim)
    layer = cls(filters, kernel_size, strides=strides, padding=padding, groups=groups,
                bias=bias, activation=activation, w_init="he", **options)
    layer.initialize((4, *spatial))
    rng = np.random.default_rng(37)
    values = rng.normal(size=(batch, 4, *spatial)).astype(backend.DTYPE)
    ref_x = to_torch(values, requires_grad=True)
    refs = []
    # Torch folds (G, Cin/G, Cout/G, *k) into (Cin, Cout/G, *k).
    # The channel axes stay in order. Reshape the gradient back in _compare.
    assert layer.W.shape == (groups, 4 // groups, filters // groups, *kernel)
    weights = rng.normal(scale=0.2, size=(4, filters // groups, *kernel)).astype(backend.DTYPE)
    w = _parameter(layer.W, weights, refs)
    b = None
    if bias:
        b = _parameter(layer.b, np.linspace(-0.4, 0.6, filters, dtype=backend.DTYPE), refs)
    else:
        assert layer.b is None

    spans = [d * (k - 1) for d, k in zip(dilation, kernel, strict=True)]
    full = [(n - 1) * s + t + 1 for n, s, t in zip(spatial, stride, spans, strict=True)]
    if padding == "same":
        # D-079: extend only when the requested slice would run past the full grid.
        left = [t // 2 for t in spans]
        size = tuple(n * s for n, s in zip(spatial, stride, strict=True))
        stops = [a + n for a, n in zip(left, size, strict=True)]
        extra = tuple(max(0, stop - n) for stop, n in zip(stops, full, strict=True))
        raw = conv(ref_x, w, b, stride, 0, extra, groups, dilation)
        expected = raw[(..., *(slice(a, z) for a, z in zip(left, stops, strict=True)))]
    else:
        pad = _axes(padding, dim)
        size = tuple(n - 2 * p for n, p in zip(full, pad, strict=True))
        expected = conv(ref_x, w, b, stride, pad, 0, groups, dilation)
    assert expected.shape[2:] == size
    if activation == "tanh":
        expected = torch.tanh(expected)
    _compare(layer, values, ref_x, expected, refs, rng)




# K-360 can hide K-203. After initialization K-013 hides K-162 in forward.
@pytest.mark.parametrize("cls,kernel,options", [
    pytest.param(Conv1DTranspose, 3, {},
                 id="1d"),
    pytest.param(Conv1DTranspose, 4, dict(strides=2, padding=1, groups=2, bias=False, dilation=2),
                 id="1d-dilated"),
    pytest.param(Conv2DTranspose, (2, 3), dict(strides=(2, 1), padding=(1, 0), groups=2),
                 id="2d-grouped"),
    pytest.param(Conv2DTranspose, (3, 2), dict(dilation=(2, 1), bias=False),
                 id="2d-dilated"),
    pytest.param(Conv2DTranspose, 1, dict(strides=3, activation="tanh"),
                 id="2d-pointwise"),
    pytest.param(Conv3DTranspose, (2, 3, 1), dict(strides=(1, 2, 3), padding=1, bias=False),
                 id="3d-box"),
    pytest.param(Conv3DTranspose, (2, 1, 3), dict(groups=2, dilation=(1, 2, 2)),
                 id="3d-grouped"),
    # A stride wider than the window leaves gaps, and padding >= stride crops whole windows.
    pytest.param(Conv1DTranspose, 2, dict(strides=4, groups=4, filters=8, batch=1),
                 id="1d-gaps"),
    pytest.param(Conv2DTranspose, (3, 2), dict(strides=(4, 1), padding=(5, 2), groups=4, filters=8),
                 id="2d-cropped"),
    pytest.param(Conv3DTranspose, (1, 2, 3), dict(strides=(3, 4, 2), padding=(0, 1, 3), dilation=(1, 1, 2),
                                                 groups=4, filters=4, batch=1),
                 id="3d-cropped"),
])
def test_transpose_matches_torch(ops_backend, cls, kernel, options):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    _check(cls, kernel, **options)


# K-418 after K-360/K-203 and the forward blockers above.
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("cls,kernel,options", [
    pytest.param(Conv1DTranspose, 3, {}),
    pytest.param(Conv1DTranspose, 2, {}),
    pytest.param(Conv2DTranspose, (1, 4), {}),
    pytest.param(Conv2DTranspose, (3, 2), dict(dilation=2)),
    pytest.param(Conv3DTranspose, (2, 3, 1), dict(dilation=(2, 1, 2))),
])
def test_transpose_same(lunar, cls, kernel, options, stride):
    _check(cls, kernel, strides=stride, padding="same", **options)


# Exercise K-161 through the base class independently of K-360, before forward.
def test_transpose_dilated_shape(lunar):
    layer = ConvTransposeND(2, 6, (3, 2), strides=(2, 3), padding=(1, 2), dilation=(2, 3), w_init="he")
    layer.initialize((4, 5, 6))
    assert layer.output_shape == (6, 4 * 2 - 2 + 2 * 2 + 1, 5 * 3 - 4 + 3 + 1)


@pytest.mark.parametrize("cls", _LAYERS)
def test_transpose_bias_argument(lunar, cls):
    layer = cls(6, 3, bias=False, w_init="he")
    assert layer.bias is False
    assert _axes(layer.dilation, len(_LAYERS[cls][1])) == (1,) * len(_LAYERS[cls][1])


@pytest.mark.parametrize("cls", _LAYERS)
def test_transpose_preserves_options(lunar, cls):
    dim = len(_LAYERS[cls][1])
    layer = cls(6, 3, strides=2, padding=1, activation="relu", w_init="he", uniform=True, gain=1.5, groups=2)
    assert layer.filters == 6 and layer.groups == 2
    assert layer.kernel_size == (3,) * dim and layer.strides == (2,) * dim
    assert layer.padding == 1 and layer.activation == "relu"
    assert layer.w_init == "he" and layer.uniform and layer.gain == 1.5


# K-060 hides K-203 for auto. K-265 is measurable once the options survive.
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("w_init,activation,uniform,gain", [
    pytest.param("auto", "relu", False, 1),
    pytest.param("auto", "linear", False, 1),
    pytest.param("he", "linear", False, 1),
    pytest.param("he", "linear", True, 1.75),
])
def test_transpose_initialization(lunar, groups, w_init, activation, uniform, gain):
    kernel = (3, 5)
    layer = Conv2DTranspose(128, kernel, groups=groups, w_init=w_init, activation=activation,
                            uniform=uniform, gain=gain)
    layer.initialize((64, 7, 9))
    fan_in = 64 // groups * prod(kernel)
    fan_out = 128 // groups * prod(kernel)
    std = gain * np.sqrt(2 / (fan_in if w_init == "he" or activation == "relu" else fan_in + fan_out))
    weights = layer.W.data
    assert weights.shape == (groups, 64 // groups, 128 // groups, *kernel)
    assert weights.std() == pytest.approx(std, rel=0.1)
    if uniform:
        assert np.abs(weights).max() <= np.sqrt(3) * std
    if groups > 1:
        corr = np.corrcoef(weights.reshape(groups, -1))
        assert np.abs(corr - np.eye(groups)).max() < 0.1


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
def test_transpose_numpy_options(lunar, argument, value):
    _check(Conv2DTranspose, **{"kernel_size": 3, argument: value})


def test_transpose_numpy_groups(lunar):
    _check(Conv2DTranspose, 3, groups=np.int64(2))


@pytest.mark.parametrize("channels,filters", [(3, 4), pytest.param(4, 5)])
def test_transpose_indivisible_groups(lunar, channels, filters):
    with pytest.raises(ValueError, match="groups"):
        Conv2DTranspose(filters, 3, w_init="he", groups=2).initialize((channels, 4, 5))


# K-360 hides K-432 for dilation.
@pytest.mark.parametrize("argument,value", [
    pytest.param("kernel_size", 0),
    pytest.param("kernel_size", (3, -2)),
    pytest.param("kernel_size", (2, 1.5)),
    pytest.param("kernel_size", (3,)),
    pytest.param("strides", 0),
    pytest.param("strides", -1),
    pytest.param("strides", 1.5),
    pytest.param("strides", (0, 2)),
    pytest.param("strides", (1, 2, 3)),
    pytest.param("padding", -2),
    pytest.param("padding", (1, -3)),
    pytest.param("padding", (2,)),
    pytest.param("padding", "invalid"),
    pytest.param("dilation", (1, 0)),
    pytest.param("dilation", -1),
    pytest.param("dilation", 2.5),
    pytest.param("dilation", (2,)),
])
def test_transpose_invalid_spatial_options(lunar, argument, value):
    with pytest.raises(ValueError) as exc:
        Conv2DTranspose(4, w_init="he", **{"kernel_size": 3, argument: value})
    assert argument in str(exc.value) and str(value) in str(exc.value)


@pytest.mark.parametrize("cls", _LAYERS)
@pytest.mark.parametrize("argument", ["filters", "groups"])
def test_transpose_bool_channels(lunar, cls, argument):
    with pytest.raises(ValueError, match=argument):
        cls(kernel_size=3, w_init="he", **{"filters": 4, argument: True})


@pytest.mark.parametrize("cls", [*_LAYERS, DepthwiseSeparableConv2DTranspose])
def test_transpose_parameter_settings(lunar, cls):
    layer = cls(6, 2, w_init="he")
    if cls is DepthwiseSeparableConv2DTranspose:
        layer.initialize((4, 4, 5))
        children = [layer.depthwise, layer.pointwise]
        spatial = (4, 5)
    else:
        children = [layer]
        spatial = _LAYERS[cls][1]
    for child in children:
        child.set_param("W", frozen=True, lr_scale=0.25)
        child.set_param("b", decay_exempt=True, lr_scale=0.5)
    layer(Tensor(np.ones((1, 4, *spatial))))
    for child in children:
        assert child.W.frozen and child.W.lr_scale == 0.25
        assert child.b.decay_exempt and child.b.lr_scale == 0.5


# K-060 and K-203 precede K-013/K-162. K-355 affects the second batch.
@pytest.mark.parametrize("cls", [*_LAYERS, DepthwiseSeparableConv2DTranspose])
def test_transpose_lazy_state_and_resize(lunar, cls):
    source = cls(6, 3, strides=2, padding=1)
    spatial = (4, 5) if cls is DepthwiseSeparableConv2DTranspose else _LAYERS[cls][1]
    rng = np.random.default_rng(38)
    x = Tensor(rng.normal(size=(2, 4, *spatial)))
    source(x)
    params = list(source.parameters())
    for param in params:
        param.data[...] = rng.normal(size=param.shape)
    target = cls(6, 3, strides=2, padding=1)
    target.load_state_dict(source.state_dict())
    assert not target.is_initialized()
    np.testing.assert_allclose(target(x).data, source(x).data, rtol=1e-10, atol=1e-10)
    larger = tuple(n + 2 for n in spatial)
    values = rng.normal(size=(1, 4, *larger))
    ref = to_torch(values)
    if cls is DepthwiseSeparableConv2DTranspose:
        dw, pw = source.depthwise, source.pointwise
        mid = F.conv_transpose2d(ref, to_torch(dw.W.data).reshape(4, 1, 3, 3),
                                 to_torch(dw.b.data).flatten(), 2, 1, groups=4)
        expected = F.conv_transpose2d(mid, to_torch(pw.W.data).squeeze(0).transpose(0, 1),
                                      to_torch(pw.b.data).flatten())
    else:
        expected = _LAYERS[cls][0](ref, to_torch(source.W.data).squeeze(0),
                                    to_torch(source.b.data).flatten(), 2, 1)
    assert_close_torch(source(Tensor(values)), expected)
    assert source.output_shape == expected.shape[1:]
    assert all(a is b for a, b in zip(params, source.parameters(), strict=True))


# K-203 hides K-013, K-162 and the stale output_shape (K-443).
@pytest.mark.parametrize("bias,norm_layer", [(True, None), (False, None), (True, ReLU)])
def test_transpose_separable(ops_backend, bias, norm_layer):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    rng = np.random.default_rng(39)
    values = rng.normal(size=(2, 3, 4, 5)).astype(backend.DTYPE)
    layer = DepthwiseSeparableConv2DTranspose(5, (2, 3), strides=(2, 1), padding=(0, 1),
                                              bias=bias, activation="tanh", w_init="he", norm_layer=norm_layer)
    layer(Tensor(values))
    refs = []
    ref_x = to_torch(values, requires_grad=True)
    ref = ref_x
    for child, shape, stride, pad, groups in [
        (layer.depthwise, (3, 1, 2, 3), (2, 1), (0, 1), 3),
        (layer.pointwise, (5, 3, 1, 1), 1, 0, 1),
    ]:
        w = _parameter(child.W, rng.normal(scale=0.2, size=shape).astype(backend.DTYPE), refs)
        # Ordinary 1x1 Conv2D stores (out, in, 1, 1) within its single group.
        # Transpose inside torch's graph so its leaf gradient keeps that layout.
        if child is layer.pointwise:
            w = w.transpose(0, 1)
        b = None
        if bias:
            b = _parameter(child.b, rng.normal(size=shape[0]).astype(backend.DTYPE), refs)
        else:
            assert child.b is None
        ref = F.conv_transpose2d(ref, w, b, stride, pad, groups=groups)
        if norm_layer is ReLU:
            ref = torch.relu(ref)
        ref = torch.tanh(ref)
    _compare(layer, values, ref_x, ref, refs, rng)


@pytest.mark.parametrize("cls", _LAYERS)
@pytest.mark.parametrize("padding", [1, "same"])
def test_transpose_adjoint(lunar, cls, padding):
    _, spatial, direct = _LAYERS[cls]
    # k=4, p=1, s=2 gives an exact tiling on even inputs. D-071 uses (1, 2).
    shape = tuple(2 * n for n in spatial)
    rng = np.random.default_rng(40)
    x = rng.normal(size=(2, 4, *shape))
    y = rng.normal(size=(2, 6, *spatial))
    options = dict(kernel_size=4, strides=2, padding=padding, groups=2, bias=False, w_init="he")
    conv = direct(6, **options)
    adjoint = cls(4, **options)
    ax = conv(Tensor(x))
    adjoint.initialize((6, *spatial))
    assert adjoint.b is None
    adjoint.W.data[...] = conv.W.data
    aty = adjoint(Tensor(y))
    assert aty.shape == x.shape
    np.testing.assert_allclose(np.vdot(ax.data, y), np.vdot(x, aty.data), atol=1e-10, rtol=1e-10)


# F3.7N-C (D-076): the subclasses must not bypass the K-432 checks of the base class.
@pytest.mark.parametrize("cls", [Conv1DTranspose, Conv3DTranspose])
@pytest.mark.parametrize("argument,value", [
    ("kernel_size", 1.5), ("kernel_size", 0), ("strides", 0), ("strides", True),
    ("padding", -1), ("dilation", 0), ("dilation", 2.5), ("dilation", True),
])
def test_transpose_invalid_options_1d_3d(lunar, cls, argument, value):
    # A scalar in 1D, the last axis of a tuple in 3D.
    dim = len(_LAYERS[cls][1])
    if dim > 1:
        value = (*(2,) * (dim - 1), value)
    with pytest.raises(ValueError) as exc:
        cls(4, w_init="he", **{"kernel_size": 3, argument: value})
    assert argument in str(exc.value) and str(value) in str(exc.value)


@pytest.mark.parametrize("cls", _LAYERS)
def test_transpose_rejects_changed_channel_count(lunar, cls):
    # With 2 groups, 5 channels still give 5 // 2 == 2 channels per group, so
    # only the check keeps the last channel from being silently ignored.
    spatial = _LAYERS[cls][1]
    layer = cls(4, 1, groups=2, w_init="he")
    layer(Tensor(np.ones((1, 4, *spatial))))
    with pytest.raises(ValueError, match="channels"):
        layer(Tensor(np.ones((1, 5, *spatial))))


@pytest.mark.parametrize("cls", _LAYERS)
def test_transpose_rejects_wrong_rank(lunar, cls):
    spatial = _LAYERS[cls][1]
    layer = cls(4, 1, w_init="he")
    layer(Tensor(np.ones((1, 2, *spatial))))
    with pytest.raises(ValueError, match="axes"):
        layer(Tensor(np.ones((1, 2, *spatial, 2))))


# n=2, k=1, s=1 gives a full length of 2. PyTorch also rejects an empty or negative output.
@pytest.mark.parametrize("padding", [1, 2])
def test_transpose_rejects_empty_output(lunar, padding):
    layer = Conv1DTranspose(3, 1, padding=padding, w_init="he")
    with pytest.raises(ValueError, match="padding"):
        layer(Tensor(np.ones((1, 2, 2))))
    with pytest.raises(RuntimeError):
        F.conv_transpose1d(torch.ones(1, 2, 2), torch.ones(2, 3, 1), padding=padding)


@pytest.mark.parametrize("padding, stride", [(0, 1), (0, 2), ("same", 2)])
def test_separable_initialize_shape(lunar, padding, stride):
    layer = DepthwiseSeparableConv2DTranspose(5, 3, strides=stride, padding=padding)
    layer.initialize((3, 4, 6))
    shape = layer.output_shape
    out = layer(Tensor(np.ones((2, 3, 4, 6))))
    assert shape == out.shape[1:]


@pytest.mark.parametrize("argument, value", [("filters", True), ("strides", 0), ("kernel_size", 1.5)])
def test_separable_constructor(lunar, argument, value):
    with pytest.raises(ValueError):
        DepthwiseSeparableConv2DTranspose(**{"filters": 5, "kernel_size": 3, argument: value})


@pytest.mark.gpu
@pytest.mark.parametrize("cls,kernel,options", [
    pytest.param(Conv1DTranspose, 3, dict(stride=2, dilation=2), id="1d"),
    pytest.param(Conv2DTranspose, (2, 3), dict(stride=(2, 1), padding=(1, 0), groups=2), id="2d"),
    pytest.param(Conv3DTranspose, (2, 1, 3), dict(stride=(1, 3, 2), groups=4), id="3d"),
])
def test_transpose_autocast_matches_torch(lunar, gpu, monkeypatch, cls, kernel, options):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    conv, spatial, _ = _LAYERS[cls]
    groups = options.get("groups", 1)
    layer = cls(8, kernel, strides=options["stride"], padding=options.get("padding", 0),
                dilation=options.get("dilation", 1), groups=groups, bias=False, w_init="he")
    layer.initialize((4, *spatial))
    rng = np.random.default_rng(41)
    values = rng.normal(size=(2, 4, *spatial)).astype(np.float32)
    weights = rng.normal(scale=0.2, size=(4, 8 // groups, *_axes(kernel, len(spatial)))).astype(np.float32)
    layer.W.data[...] = gpu.asarray(weights).reshape(layer.W.shape)
    x = Tensor(values, requires_grad=True)
    ref_x, ref_w = (to_torch(v, requires_grad=True) for v in (values, weights))
    expected = conv(ref_x, ref_w, **options)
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
