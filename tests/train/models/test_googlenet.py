"""GoogLeNet against the torchvision layout without auxiliary heads, written here in plain torch."""

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, Dropout
from lunarlearn.train.models.vision import GoogLeNet
from tests.core.ops_checks import ops_backend as ops_backend
from tests.train.models.zoo_checks import (
    TorchTwin, check_devices, check_restore, check_training, image, layers_of, predict,
)

# Input channels, then 1x1, 3x3 reduction, 3x3, "5x5" reduction, "5x5" and pool projection
# (Szegedy et al., 2015, Table 1).
BLOCKS = {
    "3a": (192, 64, 96, 128, 16, 32, 32),
    "3b": (256, 128, 128, 192, 32, 96, 64),
    "4a": (480, 192, 96, 208, 16, 48, 64),
    "4b": (512, 160, 112, 224, 24, 64, 64),
    "4c": (512, 128, 128, 256, 24, 64, 64),
    "4d": (512, 112, 144, 288, 32, 64, 64),
    "4e": (528, 256, 160, 320, 32, 128, 128),
    "5a": (832, 256, 160, 320, 32, 128, 128),
    "5b": (832, 384, 192, 384, 48, 128, 128),
}
POOLS = ("pool1", "pool2", "pool3", "pool4")
# The maps have 24, 12, 6 and 3 cells before the pools, so rounding down would change every one.
SIZE = 48


def _build():
    return GoogLeNet(num_classes=5)


# ------------------------------------------------------------------
# Shared checks
# ------------------------------------------------------------------

def test_training(lunar):
    check_training(_build, (2, 3, SIZE, SIZE), 5)


def test_restore(lunar):
    # The comparison is bitwise in any dtype, and float32 halves the time.
    backend.set_dtype("float32")
    check_restore(_build, (2, 3, 32, 32))


@pytest.mark.gpu
def test_cpu_and_gpu(lunar, gpu):
    check_devices(_build, (2, 3, SIZE, SIZE))


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_gpu_training(ops_backend):
    ops_backend.set_dtype("float32")
    check_training(_build, (2, 3, SIZE, SIZE), 5)
    check_restore(_build, (2, 3, 32, 32))


@pytest.mark.parametrize("kwargs,match", [
    (dict(num_classes=0), "nodes"),
    (dict(keep_prob=0), "keep_prob"),
])
def test_invalid_arguments(lunar, kwargs, match):
    with pytest.raises(ValueError, match=match):
        GoogLeNet(**kwargs)


# ------------------------------------------------------------------
# Architecture
# ------------------------------------------------------------------

def _count(classes, norm=True):
    """Count weights of the layout above. A convolution has a bias only without normalization."""
    kernels = 3 * 64 * 49 + 64 * 64 + 64 * 192 * 9
    channels = 64 + 64 + 192
    for c, a, b_in, b, d_in, d, p in BLOCKS.values():
        kernels += c * (a + b_in + d_in + p) + 9 * b_in * b + 9 * d_in * d
        channels += a + b_in + b + d_in + d + p
    return kernels + (2 if norm else 1) * channels + (1024 + 1) * classes


# The total is published by torchvision for 1000 classes without auxiliary heads.
def test_count_formula():
    assert _count(1000) == 6_624_904


def _pool_shapes(model, x):
    """Return (C, H, W) after each pool during a forward pass of the whole model."""
    shapes = []
    for name in POOLS:
        pool = getattr(model, name)
        def forward(z, inner=pool.forward):
            out = inner(z)
            shapes.append(out.shape[1:])
            return out
        pool.forward = forward
    out = predict(model, x)
    return shapes, out


@pytest.mark.xfail(strict=True, reason="K-502, K-503")
def test_default_arguments(lunar):
    backend.set_dtype("float32")
    model = GoogLeNet()
    shapes, out = _pool_shapes(model, image(1, 3, SIZE, SIZE))
    assert shapes == [(64, 12, 12), (192, 6, 6), (480, 3, 3), (832, 2, 2)]
    assert out.shape == (1, 1000)
    assert model.count_parameters() == 6_624_904
    layers = layers_of(model)
    assert all(layer.b is None for layer in layers if isinstance(layer, Conv2D))
    norms = [layer for layer in layers if isinstance(layer, BatchNorm2D)]
    assert len(norms) == 3 + 6 * 9
    # nn.BatchNorm2d keeps 1 - 0.1 of the previous statistics.
    assert {(norm.epsilon, norm.momentum) for norm in norms} == {(1e-3, 0.9)}
    dropouts = [m for m in model.modules() if isinstance(m, Dropout)]
    assert [m.keep_prob for m in dropouts] == [0.8]


@pytest.mark.xfail(strict=True, reason="K-503")
def test_smallest_image(lunar):
    # 15 -> 8 -> 4 -> 2 -> 1 -> 1. With 14 the third pool gets 1 cell, and ceil((1 - 3) / 2) + 1 = 0.
    backend.set_dtype("float32")
    shapes, _ = _pool_shapes(_build(), image(1, 3, 15, 15))
    assert shapes == [(64, 4, 4), (192, 2, 2), (480, 1, 1), (832, 1, 1)]
    with pytest.raises(ValueError):
        predict(_build(), image(1, 3, 14, 14))


@pytest.mark.slow
def test_shapes_imagenet(lunar):
    backend.set_dtype("float32")
    shapes, out = _pool_shapes(GoogLeNet(), image(1, 3, 224, 224))
    assert shapes == [(64, 56, 56), (192, 28, 28), (480, 14, 14), (832, 7, 7)]
    assert out.shape == (1, 1000)


@pytest.mark.xfail(strict=True, reason="K-503")
def test_without_normalization(lunar):
    backend.set_dtype("float32")
    model = GoogLeNet(num_classes=5, norm_layer=None)
    predict(model, image(1, 3, 32, 32))
    assert all(layer.b is not None for layer in layers_of(model))
    assert model.count_parameters() == _count(5, norm=False)


# ------------------------------------------------------------------
# The same weights in torch
# ------------------------------------------------------------------

def _conv(c, n, k, stride=1):
    """BasicConv2d of torchvision."""
    return nn.Sequential(
        nn.Conv2d(c, n, k, stride, k // 2, bias=False), nn.BatchNorm2d(n, eps=0.001), nn.ReLU())


class _TorchInception(nn.Module):
    def __init__(self, c, a, b_in, b, d_in, d, p):
        super().__init__()
        self.paths = nn.ModuleList([
            _conv(c, a, 1),
            nn.Sequential(_conv(c, b_in, 1), _conv(b_in, b, 3)),
            nn.Sequential(_conv(c, d_in, 1), _conv(d_in, d, 3)),
            nn.Sequential(nn.MaxPool2d(3, 1, 1, ceil_mode=True), _conv(c, p, 1)),
        ])

    def forward(self, x):
        return torch.cat([path(x) for path in self.paths], 1)


def _torch_stem():
    return [
        _conv(3, 64, 7, 2), nn.MaxPool2d(3, 2, ceil_mode=True),
        _conv(64, 64, 1), _conv(64, 192, 3), nn.MaxPool2d(3, 2, ceil_mode=True),
    ]


def _torch_blocks(*names):
    return [_TorchInception(*BLOCKS[name]) for name in names]


def _twin(model, ref):
    ours = layers_of(model)
    theirs = [m for m in ref.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
    return TorchTwin(model, ref, list(zip(ours, theirs, strict=True)))


class _Beginning(Module):
    """The stem and stage 3 of a GoogLeNet."""

    def __init__(self):
        super().__init__()
        model = _build()
        self.conv1, self.pool1 = model.conv1, model.pool1
        self.conv2a, self.conv2b, self.pool2 = model.conv2a, model.conv2b, model.pool2
        self.inception3a, self.inception3b, self.pool3 = model.inception3a, model.inception3b, model.pool3

    def forward(self, x):
        for layer in (self.conv1, self.pool1, self.conv2a, self.conv2b, self.pool2,
                      self.inception3a, self.inception3b, self.pool3):
            x = layer(x)
        return x


@pytest.mark.xfail(strict=True, reason="K-502")
def test_beginning_three_sgd_steps(lunar):
    model, x = _Beginning(), image(3, 3, 16, 16)
    predict(model, x)
    ref = nn.Sequential(*_torch_stem(), *_torch_blocks("3a", "3b"), nn.MaxPool2d(3, 2, ceil_mode=True))
    _twin(model, ref).check_steps(x)


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-502")
def test_three_sgd_steps(lunar):
    # Dropout masks differ between the libraries, so every activation is kept here.
    model, x = GoogLeNet(num_classes=5, keep_prob=1.0), image(3, 3, SIZE, SIZE)
    predict(model, x)
    ref = nn.Sequential(
        *_torch_stem(),
        *_torch_blocks("3a", "3b"), nn.MaxPool2d(3, 2, ceil_mode=True),
        *_torch_blocks("4a", "4b", "4c", "4d", "4e"), nn.MaxPool2d(2, 2, ceil_mode=True),
        *_torch_blocks("5a", "5b"), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1024, 5),
    )
    _twin(model, ref).check_steps(x)


@pytest.mark.xfail(strict=True, reason="K-503")
def test_blocks_follow_the_layout(lunar):
    # Covers stages 4 and 5 without the slow test: widths and kernels in declaration order.
    model = _build()
    for name, (_, a, b_in, b, d_in, d, p) in BLOCKS.items():
        convs = [m for m in getattr(model, f"inception{name}").modules() if isinstance(m, Conv2D)]
        assert [(m.filters, np.ravel(m.kernel_size)[0]) for m in convs] == [
            (a, 1), (b_in, 1), (b, 3), (d_in, 1), (d, 3), (p, 1)], name
