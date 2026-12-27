"""RegNetY against the torchvision layout, written here in plain torch."""

import numpy as np
import pytest
from torch import nn

from lunarlearn.core.backend import backend
from lunarlearn.train.models import vision
from tests.core.ops_checks import ops_backend as ops_backend
from tests.train.models.zoo_checks import (
    TorchTwin, check_devices, check_restore, check_training, image, predict,
)

# Stage 1 repeats a block, so one gate and shortcut see equal input and output widths.
DEPTHS, WIDTHS, GROUP_WIDTH = (1, 2, 1), (8, 24, 40), 8


def _small(**kwargs):
    config = dict(depths=DEPTHS, widths=WIDTHS, group_width=GROUP_WIDTH, n_classes=5)
    return vision.RegNet(**{**config, **kwargs})


# ------------------------------------------------------------------
# Shared checks
# ------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="K-907")
def test_training(lunar):
    check_training(_small, (3, 3, 32, 32), 5)


# Then K-304.
@pytest.mark.xfail(strict=True, reason="K-907")
def test_restore(lunar):
    # The gates and projections do not exist when the state is loaded (K-304).
    check_restore(_small, (3, 3, 32, 32))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.xfail(strict=True, reason="K-907")
def test_new_layers_follow_the_mode(lunar, training):
    model = _small()
    if training:
        model.train()
    else:
        model.eval()
    with backend.no_grad():
        model(image(2, 3, 32, 32))
    assert all(m.training == training for m in model.modules())


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-907")
def test_cpu_and_gpu(lunar, gpu):
    check_devices(_small, (3, 3, 32, 32))


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.xfail(strict=True, reason="K-907")
def test_gpu_training(ops_backend):
    ops_backend.set_dtype("float32")
    check_training(_small, (3, 3, 32, 32), 5)
    check_restore(_small, (3, 3, 32, 32))


@pytest.mark.parametrize("kwargs,match", [
    (dict(depths=(1, 1)), "equal lengths"),
    (dict(depths=(1, 0, 1)), "depths"),
    (dict(depths=(1, True, 1)), "depths"),
    (dict(depths=3), "depths"),
    (dict(widths=(8, 24, 40.0)), "widths"),
    (dict(depths=(), widths=()), "depths"),
    (dict(group_width=0), "group_width"),
    (dict(group_width=16), "group_width must divide"),
    (dict(n_classes=0), "nodes"),
])
@pytest.mark.xfail(strict=True, reason="K-907")
def test_invalid_arguments(lunar, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _small(**kwargs)


# ------------------------------------------------------------------
# Architecture
# ------------------------------------------------------------------

def _count(depths, widths, group_width, classes):
    """Count weights from the publication's description of the Y block."""
    total, c = 3 * 32 * 9 + 2 * 32, 32
    for depth, w in zip(depths, widths, strict=True):
        for i in range(depth):
            hidden = round(c / 4)
            total += c * w + 9 * w * group_width + w * w + 3 * 2 * w  # 1x1, 3x3 in groups, 1x1, norms
            total += (w + 1) * hidden + (hidden + 1) * w              # gate
            total += c * w + 2 * w if i == 0 else 0                   # stride 2 needs a projection
            c = w
    return total + (c + 1) * classes


# The total is published by torchvision for regnet_y_16gf with 1000 classes.
def test_count_formula():
    assert _count((2, 4, 11, 1), (224, 448, 1232, 3024), 112, 1000) == 83_590_140


@pytest.mark.xfail(strict=True, reason="K-907")
def test_small_count(lunar):
    model = _small()
    predict(model, image(1, 3, 16, 16))
    assert model.count_parameters() == _count(DEPTHS, WIDTHS, GROUP_WIDTH, 5)


@pytest.mark.xfail(strict=True, reason="K-907")
def test_default_arguments(lunar):
    model = vision.RegNetY16GF()
    assert [len(stage) for stage in model.trunk] == [2, 4, 11, 1]
    assert model.stem[0].filters == 32 and model.head[-1].nodes == 1000
    for stage, width in zip(model.trunk, (224, 448, 1232, 3024), strict=True):
        for i, block in enumerate(stage):
            assert [block.conv1.filters, block.conv2.filters, block.conv3.filters] == [width] * 3
            assert block.conv2.groups == width // 112
            assert block.conv2.strides == ((2, 2) if i == 0 else (1, 1))


# int(round(0.25 * C)) in torchvision, which has no maps with fewer than 32 channels.
@pytest.mark.parametrize("channels,hidden", [(32, 8), (14, 4), (10, 2), (1, 1)])
@pytest.mark.xfail(strict=True, reason="K-907")
def test_gate_width(lunar, channels, hidden):
    block = vision.regnet.RegNetBlock(8, group_width=4)
    assert block(image(2, channels, 4, 4)).shape == (2, 8, 4, 4)
    assert block.se.fc1.nodes == hidden


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-907")
def test_regnety_16gf(lunar):
    backend.set_dtype("float32")
    model = vision.RegNetY16GF()
    x = image(1, 3, 64, 64)
    model.eval()
    with backend.no_grad():
        out, shapes = model.stem(x), []
        for stage in model.trunk:
            out = stage(out)
            shapes.append(out.shape[1:])
        out = model.head(out)
    assert shapes == [(224, 16, 16), (448, 8, 8), (1232, 4, 4), (3024, 2, 2)]
    np.testing.assert_array_equal(predict(model, x).data, out.data)
    assert model.count_parameters() == 83_590_140


# ------------------------------------------------------------------
# A whole small model in torch
# ------------------------------------------------------------------

class _TorchBlock(nn.Module):
    """ResBottleneckBlock of torchvision with bottleneck_multiplier=1 and se_ratio=0.25."""

    def __init__(self, c, w, stride):
        super().__init__()
        self.proj = None
        if c != w or stride != 1:
            self.proj = nn.Sequential(nn.Conv2d(c, w, 1, stride, bias=False), nn.BatchNorm2d(w))
        self.a = nn.Sequential(nn.Conv2d(c, w, 1, bias=False), nn.BatchNorm2d(w))
        self.b = nn.Sequential(
            nn.Conv2d(w, w, 3, stride, 1, groups=w // GROUP_WIDTH, bias=False), nn.BatchNorm2d(w))
        hidden = round(0.25 * c)
        self.fc1, self.fc2 = nn.Conv2d(w, hidden, 1), nn.Conv2d(hidden, w, 1)
        self.c = nn.Sequential(nn.Conv2d(w, w, 1, bias=False), nn.BatchNorm2d(w))

    def forward(self, x):
        z = self.b(self.a(x).relu()).relu()
        gate = self.fc2(self.fc1(z.mean((2, 3), keepdim=True)).relu()).sigmoid()
        z = self.c(z * gate)
        return (z + (x if self.proj is None else self.proj(x))).relu()


class _TorchRegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.blocks, c = nn.Sequential(), 32
        for depth, w in zip(DEPTHS, WIDTHS, strict=True):
            for i in range(depth):
                self.blocks.append(_TorchBlock(c, w, 1 if i else 2))
                c = w
        self.fc = nn.Linear(c, 5)

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean((2, 3)))


@pytest.mark.xfail(strict=True, reason="K-907")
def test_three_sgd_steps(lunar):
    model, x = _small(), image(3, 3, 32, 32)
    predict(model, x)
    ref = _TorchRegNet()
    pairs = [(model.stem[0], ref.stem[0]), (model.stem[1], ref.stem[1]), (model.head[-1], ref.fc)]
    blocks = [block for stage in model.trunk for block in stage]
    for block, other in zip(blocks, ref.blocks, strict=True):
        pairs += [
            (block.conv1, other.a[0]), (block.norm1, other.a[1]),
            (block.conv2, other.b[0]), (block.norm2, other.b[1]),
            (block.se.fc1, other.fc1), (block.se.fc2, other.fc2),
            (block.conv3, other.c[0]), (block.norm3, other.c[1]),
        ]
        if other.proj is not None:
            pairs += zip(block.shortcut._layers, other.proj, strict=True)
    TorchTwin(model, ref, pairs).check_steps(x)
