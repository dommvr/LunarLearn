"""Image classifiers from AlexNet to ConvNeXt. Counts are for 1000 classes."""

from functools import partial

import numpy as np
import pytest

from lunarlearn.nn.layers import BatchNorm2D, Conv2D
from lunarlearn.train.models import vision
from lunarlearn.train.models.vision.efficientnet import MBConv
from lunarlearn.train.models.vision.mobilenet import InvertedResidual
from tests.train.models.zoo_checks import check_devices, check_restore, check_training, image, predict


# Two images can leave the final BN with just two values per channel.
# Use a larger batch for the mobile models, which also use ReLU6 or Swish.
_SMALL = [
    pytest.param(partial(vision.EfficientNet, 5, width_mult=0.125, depth_mult=0.25),
                 (5, 3, 16, 16), id="efficientnet"),
    pytest.param(partial(vision.MobileNetV2, 5, width_mult=0.125), (6, 3, 32, 32), id="mobilenet"),
    pytest.param(partial(vision.ConvNeXt, num_classes=5, depths=(1, 1, 1, 1), dims=(4, 8, 12, 16)),
                 (3, 3, 32, 32), id="convnext"),
    pytest.param(partial(vision.VGG11, 5, fc_hidden=32), (3, 3, 32, 32), id="vgg"),
    pytest.param(partial(vision.AlexNet, 5), (3, 3, 63, 63), id="alexnet"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build,shape", _SMALL)
def test_training_and_restore(lunar, build, shape):
    check_training(build, shape, 5)
    check_restore(build, shape)


@pytest.mark.gpu
@pytest.mark.parametrize("build,shape", _SMALL)
def test_cpu_and_gpu(lunar, gpu, build, shape):
    check_devices(build, shape)


@pytest.mark.parametrize("build,kwargs", [
    (vision.VGG, dict(arch="VGG12")),
    (vision.VGG, dict(fc_hidden=0)),
    (vision.AlexNet, dict(keep_prob=0)),
    (vision.MobileNetV2, dict(dropout_keep=1.1)),
    (vision.EfficientNet, dict(num_classes=0)),
    (vision.ConvNeXt, dict(num_classes=-1)),
])
def test_invalid_arguments(lunar, build, kwargs):
    with pytest.raises(ValueError):
        build(**kwargs)


@pytest.mark.parametrize("build,kwargs", [
    (vision.EfficientNet, dict(width_mult=-1)),
    (vision.EfficientNet, dict(depth_mult=0)),
    (vision.EfficientNet, dict(keep_prob_dp=1.1)),
    (vision.MobileNetV2, dict(width_mult=0)),
    (vision.ConvNeXt, dict(depths=(1, 2))),
    (vision.ConvNeXt, dict(dims=(8, 16, 32))),
    (vision.ConvNeXt, dict(depths=(1, 0, 1, 1))),
    (vision.ConvNeXt, dict(keep_prob_dp=1.1)),
    (partial(InvertedResidual, 4, 4), dict(strides=3)),
    (partial(MBConv, 4, 4), dict(strides=3)),
])
@pytest.mark.xfail(strict=True, reason="K-910")
def test_invalid_architecture(lunar, build, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        build(**kwargs)


# ------------------------------------------------------------------
# Count from the actual layer configuration before allocating weights.
# Verify each formula against a real forward on a small image.
# ------------------------------------------------------------------

def _conv(layer, channels):
    area = np.prod(layer.kernel_size)
    return layer.filters * (area * (channels // layer.groups) + layer.bias)


def _mobile_count(model):
    c = model.stem_conv.filters
    total = _conv(model.stem_conv, 3) + 2 * c
    for block in model.blocks:
        if isinstance(block, MBConv):
            expand, project = block.expand_conv, block.project_conv
            hidden, mid = block.se.fc1.nodes, block.se.fc2.nodes
            total += (mid + 1) * hidden + (hidden + 1) * mid
        else:
            expand, project = block.pw_conv1, block.pw_conv2
        if expand is not None:
            total += _conv(expand, c) + 2 * expand.filters
            c = expand.filters
        total += _conv(block.dw_conv, c) + 2 * c
        total += _conv(project, c) + 2 * project.filters
        c = project.filters
    head = model.head_conv.filters
    return total + _conv(model.head_conv, c) + 2 * head + (head + 1) * model.fc.nodes


@pytest.mark.xfail(strict=True, reason="K-906")
def test_efficientnet_counts(lunar):
    counts = [_mobile_count(getattr(vision, f"EfficientNetB{i}")()) for i in range(8)]
    assert counts == [5_288_548, 7_794_184, 9_109_994, 12_233_232,
                      19_341_616, 30_389_784, 43_040_704, 66_347_960]
    assert _mobile_count(vision.EfficientNet()) == 5_288_548


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-906")
def test_efficientnet_small_variants(lunar):
    for build, expected in [(vision.EfficientNetB0, 5_288_548), (vision.EfficientNetB1, 7_794_184)]:
        model = build()
        predict(model, image(1, 3, 16, 16))
        assert model.count_parameters() == _mobile_count(model) == expected


@pytest.mark.parametrize("build,count", [
    (vision.MobileNetV2_1_0, 3_504_872), (vision.MobileNetV2_0_5, 1_968_680),
])
def test_mobilenet_counts(lunar, build, count):
    assert _mobile_count(build()) == count


@pytest.mark.xfail(strict=True, reason="K-906")
def test_mobilenet_dropout(lunar):
    assert vision.MobileNetV2().dropout.keep_prob == 0.8
    assert vision.MobileNetV2_0_5(dropout_keep=0.65).dropout.keep_prob == 0.65


def _convnext_count(model):
    c = model.stem[0].filters
    total = _conv(model.stem[0], 3) + 2 * c
    for i, stage in enumerate(model.stages):
        if i % 2:
            total += 2 * c + _conv(stage.conv, c)
            c = stage.conv.filters
        else:
            for block in stage:
                total += _conv(block.dw_conv, c) + 2 * c
                total += _conv(block.pw_conv1, c) + _conv(block.pw_conv2, 4 * c)
                if block.gamma is not None:
                    total += c
    return total + 2 * c + (c + 1) * model.fc.nodes


@pytest.mark.parametrize("build,count", [
    (vision.ConvNeXtTiny, 28_589_128), (vision.ConvNeXtSmall, 50_223_688),
    (vision.ConvNeXtBase, 88_591_464), (vision.ConvNeXtLarge, 197_767_336),
])
@pytest.mark.xfail(strict=True, reason="K-908")
def test_convnext_counts(lunar, build, count):
    assert _convnext_count(build()) == count


def test_convnext_stages(lunar):
    for model in (vision.ConvNeXt(), vision.ConvNeXtTiny()):
        assert [len(stage) for stage in model.stages[::2]] == [3, 3, 9, 3]
        assert [stage[0].dw_conv.filters for stage in model.stages[::2]] == [96, 192, 384, 768]


def _classic_count(model, side):
    # Five 2x2 pools give 7x7 for VGG. AlexNet has a strided stem and
    # three unpadded 3x3 pools giving 55 -> 27 -> 13 -> 6 at 224.
    if isinstance(model, vision.AlexNet):
        side = (side + 4 - 11) // 4 + 1
        for _ in range(3):
            side = (side - 3) // 2 + 1
    else:
        side //= 32
    total, c = 0, 3
    for layer in model.modules():
        if isinstance(layer, Conv2D):
            total += _conv(layer, c)
            c = layer.filters
        elif isinstance(layer, BatchNorm2D):
            total += 2 * c
    n = c * side**2
    for fc in (model.fc1, model.fc2, model.fc3):
        total += (n + 1) * fc.nodes
        n = fc.nodes
    return total


@pytest.mark.parametrize("build,count", [
    (vision.VGG11, 132_863_336), (vision.VGG13, 133_047_848),
    (vision.VGG16, 138_357_544), (vision.VGG19, 143_667_240),
    (vision.VGG, 138_357_544), (vision.AlexNet, 60_965_224),
])
def test_classic_counts(lunar, build, count):
    assert _classic_count(build(), 224) == count


@pytest.mark.parametrize("build", [
    vision.VGG11,
    pytest.param(vision.AlexNet, marks=pytest.mark.xfail(strict=True, reason="K-930")),
])
def test_optional_batch_norm(lunar, build):
    model = build(use_norm=True)
    convs = [layer for layer in model.modules() if isinstance(layer, Conv2D)]
    assert convs and all(not conv.bias for conv in convs)
    assert sum(isinstance(m, BatchNorm2D) for m in model.modules()) == len(convs)


@pytest.mark.slow
@pytest.mark.parametrize("build,side,count", [
    (vision.MobileNetV2_0_5, 16, _mobile_count),
    (partial(vision.ConvNeXt, depths=(1, 1, 2, 1), dims=(4, 8, 16, 32)), 32, _convnext_count),
    (partial(vision.VGG11, fc_hidden=32), 32, _classic_count),
    (vision.AlexNet, 63, _classic_count),
])
def test_count_formula(lunar, build, side, count):
    model = build()
    expected = count(model, side) if count is _classic_count else count(model)
    assert predict(model, image(1, 3, side, side)).shape == (1, 1000)
    assert model.count_parameters() == expected
