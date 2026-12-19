"""Residual blocks against independent functional PyTorch graphs (NCHW)."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.activations import tanh
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, GroupNorm
from lunarlearn.nn.resblocks import (
    BasicResBlock, BottleneckResBlock, PreActResBlock, ResNeXtBlock, SEResBlock, WideResBlock,
)
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch

# All configurations produce eight channels, including the two width multipliers.
BLOCKS = {
    BasicResBlock: dict(filters=8),
    BottleneckResBlock: dict(filters=2, expansion=4),
    PreActResBlock: dict(filters=8),
    ResNeXtBlock: dict(filters=8, groups=2, bottleneck_ratio=2),
    SEResBlock: dict(filters=8, reduction=2),
    WideResBlock: dict(filters=4),
}


def _input(*shape):
    return Tensor(np.random.randn(*shape).astype(backend.DTYPE), requires_grad=True)


def _reference(block, x, stride, training, norm, activate, fusion):
    pairs = []

    def weights(layer):
        w, b = (to_torch(p, requires_grad=True) for p in (layer.W, layer.b))
        pairs.extend([(layer.W, w), (layer.b, b)])
        return w, b.flatten()

    def conv(layer, z, channels, kernel, step=1, groups=1):
        w = to_torch(layer.W, requires_grad=True)
        pairs.append((layer.W, w))
        b = None
        if norm is None:
            b = to_torch(layer.b, requires_grad=True)
            pairs.append((layer.b, b))
            b = b.flatten()
        assert w.shape == (groups, channels // groups, z.shape[1] // groups, kernel, kernel)
        return F.conv2d(z, w.flatten(0, 1), b, step, kernel // 2, groups=groups)

    def normalize(layer, z):
        if norm is None:
            assert layer is None
            return z
        assert isinstance(layer, norm)
        w, b = weights(layer)
        if norm is GroupNorm:
            return F.group_norm(z, 2, w.flatten(), b)
        mean = to_torch(layer.running_mean).flatten()
        var = to_torch(layer.running_var).flatten()
        return F.batch_norm(z, mean, var, w.flatten(), b, training)

    preact = isinstance(block, (PreActResBlock, WideResBlock))
    first = activate(normalize(block.norm1, x)) if preact else x
    identity = x
    if stride != 1 or x.shape[1] != 8:
        layers = block.shortcut.modules()
        projection, = [m for m in layers if isinstance(m, Conv2D)]
        identity = conv(projection, first, 8, 1, stride)
        if preact:
            assert layers == [projection]
        elif norm is not None:
            norms = [m for m in layers if isinstance(m, norm)]
            assert len(norms) == 1, "The 1x1 projection needs normalization"
            identity = normalize(norms[0], identity)

    if preact:
        z = conv(block.conv1, first, 8, 3, stride)
        z = conv(block.conv2, activate(normalize(block.norm2, z)), 8, 3)
    elif isinstance(block, (BottleneckResBlock, ResNeXtBlock)):
        # ResNet v1.5 and ResNeXt both downsample in the 3x3.
        grouped = isinstance(block, ResNeXtBlock)
        width = 4 if grouped else 2
        z = conv(block.conv1, x, width, 1)
        z = activate(normalize(block.norm1, z))
        z = conv(block.conv2, z, width, 3, stride, 2 if grouped else 1)
        z = activate(normalize(block.norm2, z))
        z = normalize(block.norm3, conv(block.conv3, z, 8, 1))
    else:
        # Basic B(3,3) with post-activation, optionally SE-gated.
        z = conv(block.conv1, x, 8, 3, stride)
        z = activate(normalize(block.norm1, z))
        z = normalize(block.norm2, conv(block.conv2, z, 8, 3))
        if isinstance(block, SEResBlock):
            hidden = F.relu(F.linear(z.mean((2, 3)), *weights(block.fc1)))
            assert hidden.shape == (len(x), 4)
            gate = F.linear(hidden, *weights(block.fc2)).sigmoid()
            z = z * gate[:, :, None, None]

    if fusion:
        z = fusion(z, identity) if callable(fusion) else z + identity
    return (z if preact else activate(z)), pairs


def _check(block, shape, stride=1, training=True, norm=BatchNorm2D, activate=F.relu,
           fusion=True, mixed=False):
    x = _input(*shape)
    block.zero_grad()
    with amp.autocast() if mixed else nullcontext():
        y = block(x)
    assert y.device == backend.get_device()
    assert y.shape == (shape[0], 8, *((n + stride - 1) // stride for n in shape[2:]))
    if mixed:
        assert block.conv1.W.compute.dtype == np.float16
    else:
        assert y.data.dtype == backend.DTYPE
        assert all(p.compute.dtype == backend.DTYPE for p in block.parameters())
    assert all(m.training == training for m in block.modules() if isinstance(m, BatchNorm2D))
    ref = to_torch(x, requires_grad=True)
    expected, pairs = _reference(block, ref, stride, training, norm, activate, fusion)
    assert {id(p) for p in block.parameters()} == {id(p) for p, _ in pairs}
    tol = dict(atol=0.005, rtol=0.02) if mixed else {}
    assert_close_torch(y, expected, **tol)
    seed = _input(*y.shape) / np.sqrt(y.data.size)
    (y * seed).sum().backward()
    expected.backward(to_torch(seed))
    for p, target in [(x, ref), *pairs]:
        assert isinstance(p.data, backend.xp.ndarray) and p.data.dtype == backend.DTYPE
        assert p.grad is not None and target.grad is not None
        assert_close_torch(p.grad, target.grad, **tol)


@pytest.mark.parametrize("cls", BLOCKS)
@pytest.mark.parametrize("channels,stride", [
    (8, 1),
    pytest.param(4, 1),
    pytest.param(8, 2),
    pytest.param(4, 2),
])
@pytest.mark.parametrize("training", [True, False])
def test_residual(lunar, cls, channels, stride, training):
    block = cls(**BLOCKS[cls], strides=stride)
    if training:
        block.train()
    else:
        block.eval()
    _check(block, (2, channels, 5, 6), stride, training)
    _check(block, (1, channels, 4, 3), stride, training)


@pytest.mark.parametrize("cls", [
    BasicResBlock,
    pytest.param(BottleneckResBlock),
    PreActResBlock,
    ResNeXtBlock,
    SEResBlock,
    WideResBlock,
])
def test_no_norm(lunar, cls):
    block = cls(**BLOCKS[cls], strides=2, norm_layer=None, activation="tanh")
    _check(block, (1, 4, 5, 4), 2, norm=None, activate=torch.tanh)


@pytest.mark.parametrize("cls", BLOCKS)
@pytest.mark.parametrize("fusion", [False, lambda main, skip: main - 0.25 * skip])
def test_group_norm(lunar, cls, fusion):
    block = cls(**BLOCKS[cls], norm_layer=lambda: GroupNorm(2), activation=tanh)
    block.use_shortcut = fusion
    _check(block, (2, 8, 3, 5), norm=GroupNorm, activate=torch.tanh, fusion=fusion)


@pytest.mark.parametrize("cls", BLOCKS)
def test_group_projection(lunar, cls):
    block = cls(**BLOCKS[cls], norm_layer=lambda: GroupNorm(2))
    _check(block, (2, 4, 3, 5), norm=GroupNorm)


@pytest.mark.parametrize("expansion", [2, 4])
def test_expansion(lunar, expansion):
    block = BottleneckResBlock(3, expansion=expansion)
    assert block(_input(2, 4, 3, 5)).shape == (2, 3 * expansion, 3, 5)


@pytest.mark.parametrize("expansion", [2, 4])
def test_expansion_attribute(lunar, expansion):
    assert BottleneckResBlock(3, expansion=expansion).expansion == expansion


@pytest.mark.parametrize("cls", BLOCKS)
def test_settings(lunar, cls):
    block = cls(**BLOCKS[cls], norm_layer=None)
    block.conv1.set_param("W", frozen=True, lr_scale=0.25)
    block.conv1.set_param("b", decay_exempt=True)
    block(_input(2, 8, 3, 3))
    assert block.conv1.W.frozen and block.conv1.W.lr_scale == 0.25
    assert block.conv1.b.decay_exempt


@pytest.mark.parametrize("cls", BLOCKS)
def test_restore(lunar, cls):
    source = cls(**BLOCKS[cls], strides=2)
    x = _input(2, 4, 5, 6)
    with backend.no_grad():
        source(x)
        source.eval()
        expected = source(x)
        clone = cls(**BLOCKS[cls], strides=2)
        clone.load_state_dict(source.state_dict())
        clone.eval()
        actual = clone(x)
    for p, q in zip(source.shortcut.parameters(), clone.shortcut.parameters(), strict=True):
        assert_close_torch(p, q)
    assert_close_torch(actual, expected)


@pytest.mark.parametrize("training", [False, True])
def test_restore_sequential(lunar, training):
    # Projections in Basic, ResNeXt and Wide (stride 2), identities in the other three.
    def build():
        return Sequential(*(
            cls(**BLOCKS[cls], strides=2 if cls in (BasicResBlock, ResNeXtBlock, WideResBlock) else 1)
            for cls in BLOCKS
        ))

    source = build()
    x = _input(3, 4, 12, 10)
    with backend.no_grad():
        source(x)
        # Saved in training mode: the clone must switch its new projections to the requested mode.
        clone = build()
        clone.load_state_dict(source.state_dict())
        for model in (source, clone):
            model.train() if training else model.eval()
        expected = source(x)
        actual = clone(x)
    assert all(m.training == training for m in clone.modules())
    assert_close_torch(actual, expected)
    for p, q in zip(source.parameters(), clone.parameters(), strict=True):
        assert_close_torch(p, q)
    norms = [[m for m in model.modules() if isinstance(m, BatchNorm2D)] for model in (source, clone)]
    assert len(norms[0]) == len(norms[1]) == 16
    for a, b in zip(*norms, strict=True):
        assert_close_torch(b.running_mean, a.running_mean)
        assert_close_torch(b.running_var, a.running_var)


@pytest.mark.parametrize("cls", [
    BasicResBlock,
    BottleneckResBlock,
    pytest.param(PreActResBlock),
    pytest.param(ResNeXtBlock),
    pytest.param(SEResBlock),
    WideResBlock,
])
def test_flag_without_autocast(lunar, cls):
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    block = cls(**BLOCKS[cls], activation="tanh")
    _check(block, (2, 8, 3, 4), activate=torch.tanh)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("cls", BLOCKS)
@pytest.mark.parametrize("mixed", [False, True])
def test_gpu(ops_backend, cls, mixed, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.set_dtype("float32")
    backend.set_mixed_precision(mixed)
    block = cls(**BLOCKS[cls], activation="tanh")
    block.eval()
    _check(block, (2, 8, 3, 4), training=False, activate=torch.tanh, mixed=mixed)


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("cls", [
    BasicResBlock,
    pytest.param(BottleneckResBlock),
    PreActResBlock,
    ResNeXtBlock,
    SEResBlock,
    WideResBlock,
])
def test_gpu_projection(ops_backend, cls):
    backend.set_dtype("float32")
    block = cls(**BLOCKS[cls], strides=2, norm_layer=None)
    _check(block, (2, 4, 5, 6), 2, norm=None)


@pytest.mark.slow
def test_overfit_batch(lunar):
    blocks = [BasicResBlock(4, activation="tanh") for _ in range(2)]
    x = Tensor(np.random.randn(2, 4, 3, 3))
    target = Tensor(np.random.uniform(-0.5, 0.5, x.shape))
    for step in range(151):
        for block in blocks:
            block.zero_grad()
        loss = ((blocks[1](blocks[0](x)) - target) ** 2).mean()
        if step == 0:
            initial = loss.data.item()
        loss.backward()
        for block in blocks:
            for p in block.parameters():
                p.data[...] -= 0.2 * p.grad
    assert loss.data.item() < 0.05 * initial


@pytest.mark.parametrize("cls", BLOCKS)
@pytest.mark.parametrize("norm", [BatchNorm2D, None])
def test_conv_bias(lunar, cls, norm):
    block = cls(**BLOCKS[cls], norm_layer=norm, strides=2)
    block(_input(2, 4, 3, 3))
    convs = [m for m in block.modules() if isinstance(m, Conv2D)]
    assert len(convs) == (4 if cls in (BottleneckResBlock, ResNeXtBlock) else 3)
    for conv in convs:
        assert (conv.b is None) == (norm is not None)


@pytest.mark.parametrize("cls", BLOCKS)
def test_disabled_shortcut(lunar, cls):
    block = cls(**BLOCKS[cls], strides=2)
    block.use_shortcut = False
    block(_input(2, 4, 5, 6)).sum().backward()
    assert block.shortcut is None
    assert all(p.grad is not None for p in block.parameters())


@pytest.mark.parametrize("cls", [PreActResBlock, WideResBlock])
def test_shared_preactivation(lunar, cls):
    calls = []

    def activate(x):
        calls.append(x.shape)
        return tanh(x)

    block = cls(**BLOCKS[cls], strides=2, activation=activate)
    block(_input(2, 4, 5, 6))
    assert calls == [(2, 4, 5, 6), (2, 8, 3, 3)]


@pytest.mark.parametrize("cls,key", [
    *((cls, key) for cls in BLOCKS for key in ("filters", "strides")),
    (BottleneckResBlock, "expansion"),
    (WideResBlock, "widen_factor"),
    (ResNeXtBlock, "bottleneck_ratio"),
    (ResNeXtBlock, "groups"),
    (SEResBlock, "reduction"),
])
@pytest.mark.parametrize("value", [0, -1, 2.0, True, "2"])
def test_positive_integer(lunar, cls, key, value):
    with pytest.raises(ValueError, match=key):
        cls(**{**BLOCKS[cls], key: value})


@pytest.mark.parametrize("cls,kwargs,key", [
    (SEResBlock, dict(filters=8), "reduction"),
    (ResNeXtBlock, dict(filters=10, groups=2, bottleneck_ratio=2), "groups"),
    (ResNeXtBlock, dict(filters=2, groups=1, bottleneck_ratio=4), "bottleneck_ratio"),
])
def test_invalid_width(lunar, cls, kwargs, key):
    with pytest.raises(ValueError, match=key):
        cls(**kwargs)


@pytest.mark.parametrize("filters,width", [(64, 32), (256, 128)])
def test_resnext_defaults(lunar, filters, width):
    block = ResNeXtBlock(filters)
    assert block(_input(2, 64, 3, 3)).shape == (2, filters, 3, 3)
    assert block.conv2.W.shape == (32, width // 32, width // 32, 3, 3)


def _block_count(block, channels):
    with backend.no_grad():
        block.eval()
        block(_input(1, channels, 2, 2))
    return block.count_parameters()


# Each normalized output channel contributes a scale and a shift.
def _basic_count(c, out, *, preact=False):
    weights = 9 * (c * out + out * out)
    norms = 2 * ((c if preact else out) + out)
    projection = c * out + (0 if preact else 2 * out) if c != out else 0
    return weights + norms + projection


def _bottleneck_count(c, width, out, groups=1):
    weights = c * width + 9 * width * width // groups + width * out
    norms = 2 * (2 * width + out)
    projection = c * out + 2 * out if c != out else 0
    return weights + norms + projection


@pytest.mark.parametrize("cls,kwargs,c,formula,total", [
    (BasicResBlock, dict(filters=64), 64, _basic_count(64, 64), 73_984),
    (BasicResBlock, dict(filters=128, strides=2), 64, _basic_count(64, 128), 230_144),
    (BottleneckResBlock, dict(filters=64), 64, _bottleneck_count(64, 64, 256), 75_008),
    (BottleneckResBlock, dict(filters=64), 256, _bottleneck_count(256, 64, 256), 70_400),
    (BottleneckResBlock, dict(filters=512, strides=2), 1024,
     _bottleneck_count(1024, 512, 2048), 6_039_552),
    (ResNeXtBlock, dict(filters=256), 64, _bottleneck_count(64, 128, 256, 32), 63_488),
    (PreActResBlock, dict(filters=128, strides=2), 64, _basic_count(64, 128, preact=True), 229_760),
    (WideResBlock, dict(filters=16, widen_factor=10), 16, _basic_count(16, 160, preact=True), 256_352),
    (SEResBlock, dict(filters=64), 64, _basic_count(64, 64) + (64 + 1) * 4 + (4 + 1) * 64, 74_564),
])
def test_block_count(lunar, cls, kwargs, c, formula, total):
    assert formula == total
    assert _block_count(cls(**kwargs), c) == formula


@pytest.mark.parametrize("cls,depths,expansion,total", [
    (BasicResBlock, (2, 2, 2, 2), 1, 11_689_512),
    (BottleneckResBlock, (3, 4, 6, 3), 4, 25_557_032),
])
def test_resnet_count(lunar, cls, depths, expansion, total):
    count = 7 * 7 * 3 * 64 + 2 * 64
    channels = 64
    for stage, depth in enumerate(depths):
        filters = 64 * 2**stage
        for index in range(depth):
            stride = 2 if stage and index == 0 else 1
            count += _block_count(cls(filters, strides=stride), channels)
            channels = filters * expansion
    assert count + (channels + 1) * 1000 == total


@pytest.fixture(autouse=True)
def _known_resblock_failures(request):
    # K-486 masks the stride change (K-489) and some pre-activation cases.
    name = request.node.originalname
    args = request.node.callspec.params if hasattr(request.node, "callspec") else {}
    cls = args.get("cls")
    reason = None
    if name in ("test_no_norm", "test_gpu_projection"):
        reason = {PreActResBlock: "K-484", WideResBlock: "K-485", BottleneckResBlock: "K-489"}.get(cls)
    elif name in ("test_residual", "test_group_projection") and cls in (PreActResBlock, WideResBlock) and (
        name == "test_group_projection" or args["channels"] != 8 or args["stride"] != 1
    ):
        reason = "K-484" if cls is PreActResBlock else "K-485"
    elif name in ("test_residual", "test_group_norm", "test_group_projection", "test_gpu",
                  "test_flag_without_autocast", "test_resnet_count"):
        reason = "K-486"
    elif name == "test_conv_bias" and args["norm"] is not None:
        reason = "K-486"
    elif name == "test_restore_sequential" or (name == "test_shared_preactivation" and cls is WideResBlock):
        reason = "K-485"
    elif name == "test_block_count":
        reason = {PreActResBlock: "K-484", WideResBlock: "K-485", ResNeXtBlock: "K-487"}.get(cls, "K-486")
    elif name == "test_resnext_defaults":
        reason = "K-487"
    elif name in ("test_disabled_shortcut", "test_invalid_width"):
        reason = "K-488"
    elif name == "test_positive_integer":
        if args["key"] in ("expansion", "widen_factor", "bottleneck_ratio", "reduction") or (
            args["key"] == "filters" and (
                (cls is WideResBlock and args["value"] is True)
                or (cls is ResNeXtBlock and args["value"] == "2")
            )
        ):
            reason = "K-488"
    if reason:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))
