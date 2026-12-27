"""ResNet and ResNeXt against the torchvision layout, written here in plain torch."""

import numpy as np
import pytest
from torch import nn

from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import BatchNorm2D, Conv2D
from lunarlearn.nn.resblocks import BasicResBlock, BottleneckResBlock, PreActResBlock, ResNeXtBlock, WideResBlock
from lunarlearn.train.models.vision import ResNet, ResNet18, ResNet34, ResNet50, ResNeXt50
from tests.core.ops_checks import ops_backend as ops_backend
from tests.train.models.zoo_checks import (
    TorchTwin, assert_same_state, check_devices, check_restore, check_training, image, predict,
)

SMALL = {
    "basic": dict(block=BasicResBlock, stem=True),
    "bottleneck": dict(block=BottleneckResBlock, stem=True),
    "resnext": dict(block=ResNeXtBlock, stem=True, groups=2),
    "basic-no-stem": dict(block=BasicResBlock, stem=False),
}
# Smallest inputs that leave the last stage a 2x2 map.
SIZES = {"basic": 64, "bottleneck": 64, "resnext": 64, "basic-no-stem": 16}
# K-490 stops every model with a stem, K-233 the others. K-492 and K-493 follow.
KINDS = [
    pytest.param("basic", marks=pytest.mark.xfail(strict=True, reason="K-490")),
    pytest.param("bottleneck", marks=pytest.mark.xfail(strict=True, reason="K-490")),
    pytest.param("resnext", marks=pytest.mark.xfail(strict=True, reason="K-490")),
    pytest.param("basic-no-stem", marks=pytest.mark.xfail(strict=True, reason="K-233")),
]
STAGES = ("layer1", "layer2", "layer3", "layer4")


def _small(kind, **kwargs):
    return ResNet(layers=[1, 1, 1, 1], num_classes=5, width=8, **{**SMALL[kind], **kwargs})


def _blocks(model):
    return [block for name in STAGES for block in getattr(model, name)]


def _last_norm(block):
    return block.norm2 if isinstance(block, BasicResBlock) else block.norm3


# ------------------------------------------------------------------
# Shared checks
# ------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_training(lunar, kind):
    check_training(lambda: _small(kind), (3, 3, SIZES[kind], SIZES[kind]), 5)


@pytest.mark.parametrize("kind", KINDS)
def test_restore(lunar, kind):
    check_restore(lambda: _small(kind), (3, 3, SIZES[kind], SIZES[kind]))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", KINDS)
def test_cpu_and_gpu(lunar, gpu, kind):
    check_devices(lambda: _small(kind), (3, 3, SIZES[kind], SIZES[kind]))


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
@pytest.mark.parametrize("kind", ["basic", "resnext"])
@pytest.mark.xfail(strict=True, reason="K-490")
def test_gpu_training(ops_backend, kind):
    ops_backend.set_dtype("float32")
    check_training(lambda: _small(kind), (3, 3, 64, 64), 5)
    check_restore(lambda: _small(kind), (3, 3, 64, 64))


@pytest.mark.parametrize("cls,depths", [
    (ResNet18, (2, 2, 2, 2)), (ResNet34, (3, 4, 6, 3)), (ResNet50, (3, 4, 6, 3)), (ResNeXt50, (3, 4, 6, 3)),
])
@pytest.mark.xfail(strict=True, reason="K-490")
def test_default_arguments(lunar, cls, depths):
    model = cls()
    assert tuple(len(getattr(model, name)) for name in STAGES) == depths
    assert model.stem is not None and model.head[-1].nodes == 1000


@pytest.mark.parametrize("kwargs,match", [
    (dict(block="basic"), "block"),
    (dict(block=Conv2D), "block"),
    (dict(layers=[1, 1, 1]), "layers"),
    (dict(layers=[1, 1, 0, 1]), "layers"),
    (dict(layers=[1, 1, 1, True]), "layers"),
    (dict(layers=2), "layers"),
    (dict(num_classes=0), "nodes"),
    (dict(width=0), "width"),
    (dict(width=8.0), "width"),
    (dict(groups=2), "groups requires ResNeXtBlock"),
    (dict(block=ResNeXtBlock, groups=3), "groups must divide"),
    (dict(block=PreActResBlock, zero_init_residual=True), "post-activation"),
    (dict(block=WideResBlock, zero_init_residual=True), "post-activation"),
])
@pytest.mark.xfail(strict=True, reason="K-490")
def test_invalid_arguments(lunar, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ResNet(**{**dict(block=BasicResBlock, layers=[1, 1, 1, 1], num_classes=5, stem=True), **kwargs})


# ------------------------------------------------------------------
# Architecture
# ------------------------------------------------------------------

def _stage_outputs(model, x):
    """Return the output shape of the stem and each stage, checked against the whole model."""
    model.eval()
    with backend.no_grad():
        out = model.stem(x)
        shapes = [out.shape[1:]]
        for name in STAGES:
            out = getattr(model, name)(out)
            shapes.append(out.shape[1:])
        out = model.head(out)
    np.testing.assert_array_equal(predict(model, x).data, out.data)
    return shapes


def _expected_shapes(size, expansion):
    # The stem halves the size twice and keeps 64 channels.
    return [(64, size // 4, size // 4)] + [
        (64 * 2**i * expansion, size // 2 ** (i + 2), size // 2 ** (i + 2)) for i in range(4)
    ]


# Parameter counts published by torchvision for 1000 classes.
@pytest.mark.parametrize("cls,expansion,total", [
    (ResNet18, 1, 11_689_512),
    pytest.param(ResNet34, 1, 21_797_672, marks=pytest.mark.slow),
    pytest.param(ResNet50, 4, 25_557_032, marks=pytest.mark.slow),
    pytest.param(ResNeXt50, 4, 25_028_904, marks=pytest.mark.slow),
])
# Then K-492 (64 stem biases) and K-493 (ResNeXt widths).
@pytest.mark.xfail(strict=True, reason="K-490")
def test_counts_and_shapes(lunar, cls, expansion, total):
    backend.set_dtype("float32")
    model = cls()
    assert _stage_outputs(model, image(1, 3, 64, 64)) == _expected_shapes(64, expansion)
    assert model.count_parameters() == total
    if cls is ResNeXt50:
        for i, name in enumerate(STAGES):
            for block in getattr(model, name):
                # 128, 256, 512 and 1024 channels in 32 groups.
                assert block.conv2.W.shape == (32, 4 * 2**i, 4 * 2**i, 3, 3)


@pytest.mark.slow
@pytest.mark.parametrize("cls,expansion", [(ResNet18, 1), (ResNet34, 1), (ResNet50, 4), (ResNeXt50, 4)])
@pytest.mark.xfail(strict=True, reason="K-490")
def test_shapes_imagenet(lunar, cls, expansion):
    backend.set_dtype("float32")
    assert _stage_outputs(cls(), image(1, 3, 224, 224)) == _expected_shapes(224, expansion)


@pytest.mark.xfail(strict=True, reason="K-233")
def test_without_stem(lunar):
    model = ResNet18(num_classes=5, stem=False)
    assert model.stem is None
    # The first stage keeps the full resolution of small images.
    seen = []
    first = model.layer1.forward
    model.layer1.forward = lambda x: seen.append(x.shape) or first(x)
    backend.set_dtype("float32")
    assert predict(model, image(1, 3, 8, 8)).shape == (1, 5)
    assert seen == [(1, 3, 8, 8)]
    assert model.layer1[0].conv1.W.shape == (1, 64, 3, 3, 3)


# ------------------------------------------------------------------
# Zero scale of the last normalization
# ------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["basic", "bottleneck", "resnext"])
@pytest.mark.parametrize("zero", [False, True])
# Then K-491.
@pytest.mark.xfail(strict=True, reason="K-490")
def test_zero_init_residual(lunar, kind, zero):
    kwargs = dict(zero_init_residual=True) if zero else {}  # Off by default, as in torchvision.
    model = _small(kind, **kwargs)
    predict(model, image(1, 3, 32, 32))
    last = {id(_last_norm(block)) for block in _blocks(model)}
    assert len(last) == 4
    norms = [m for m in model.modules() if isinstance(m, BatchNorm2D)]
    for norm in norms:
        np.testing.assert_array_equal(norm.W.data, 0.0 if zero and id(norm) in last else 1.0)
        np.testing.assert_array_equal(norm.b.data, 0.0)


@pytest.mark.parametrize("cls,kind", [
    (ResNet18, "norm2"), (ResNet34, "norm2"), (ResNet50, "norm3"), (ResNeXt50, "norm3"),
])
# Then K-491.
@pytest.mark.xfail(strict=True, reason="K-490")
def test_variants_pass_zero_init(lunar, cls, kind):
    # Blocks of real models are large, so run one of the first stage only.
    block = cls(zero_init_residual=True).layer1[0]
    predict(block, image(1, 64, 4, 4))
    assert not getattr(block, kind).W.data.any()
    assert block.norm1.W.data.all()


# Then K-491.
@pytest.mark.xfail(strict=True, reason="K-490")
def test_zero_init_learns_and_restores(lunar):
    model = _small("bottleneck", zero_init_residual=True)
    x = image(3, 3, 64, 64)
    y = model(x)
    y.backward(np.random.randn(*y.shape))
    # Only the scale opens the branch: its convolutions get no gradient at first.
    for block in _blocks(model):
        assert block.norm3.W.grad.any()
        assert not block.conv2.W.grad.any()

    source = _small("bottleneck")
    expected = predict(source, x)
    clone = _small("bottleneck", zero_init_residual=True)
    clone.load_state_dict(source.state_dict())
    np.testing.assert_array_equal(predict(clone, x).data, expected.data)
    assert_same_state(clone.state_dict(), source.state_dict())


# ------------------------------------------------------------------
# Whole small models in torch
# ------------------------------------------------------------------

class _TorchBlock(nn.Module):
    """BasicBlock and Bottleneck of torchvision, with an explicit width of the 3x3."""

    def __init__(self, kind, c, width, out, stride, groups=1):
        super().__init__()
        self.kind = kind
        self.bn1, self.bn2 = nn.BatchNorm2d(width), nn.BatchNorm2d(width)
        if kind == "basic":
            self.conv1 = nn.Conv2d(c, out, 3, stride, 1, bias=False)
            self.conv2 = nn.Conv2d(out, out, 3, 1, 1, bias=False)
        else:
            self.conv1 = nn.Conv2d(c, width, 1, bias=False)
            self.conv2 = nn.Conv2d(width, width, 3, stride, 1, groups=groups, bias=False)
            self.conv3 = nn.Conv2d(width, out, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(out)
        self.downsample = nn.Sequential()
        if stride != 1 or c != out:
            self.downsample = nn.Sequential(nn.Conv2d(c, out, 1, stride, bias=False), nn.BatchNorm2d(out))

    def forward(self, x):
        z = self.bn1(self.conv1(x)).relu()
        z = self.bn2(self.conv2(z))
        if self.kind != "basic":
            z = self.bn3(self.conv3(z.relu()))
        return (z + self.downsample(x)).relu()


class _TorchResNet(nn.Module):
    def __init__(self, kind, stem):
        super().__init__()
        c = 8 if stem else 3
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 7, 2, 3, bias=False), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(3, 2, 1)
        ) if stem else nn.Sequential()
        self.blocks = nn.Sequential()
        for i in range(4):
            planes = 8 * 2**i
            width = 2 * planes if kind == "resnext" else planes
            out = planes if kind == "basic" else 4 * planes
            self.blocks.append(_TorchBlock(kind, c, width, out, 2 if i else 1, 2 if kind == "resnext" else 1))
            c = out
        self.fc = nn.Linear(c, 5)

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean((2, 3)))


@pytest.mark.parametrize("name", KINDS)
def test_three_sgd_steps(lunar, name):
    model = _small(name)
    x = image(3, 3, SIZES[name], SIZES[name])
    predict(model, x)
    ref = _TorchResNet(name.removesuffix("-no-stem"), stem=model.stem is not None)
    pairs = [(model.head[-1], ref.fc)]
    if model.stem is not None:
        pairs += [(model.stem[0], ref.stem[0]), (model.stem[1], ref.stem[1])]
    for block, other in zip(_blocks(model), ref.blocks, strict=True):
        for i in (1, 2, 3):
            if hasattr(other, f"conv{i}"):
                pairs.append((getattr(block, f"conv{i}"), getattr(other, f"conv{i}")))
                pairs.append((getattr(block, f"norm{i}"), getattr(other, f"bn{i}")))
        if len(other.downsample):
            pairs += zip(block.shortcut._layers, other.downsample, strict=True)
    TorchTwin(model, ref, pairs).check_steps(x)
