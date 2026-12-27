"""YOLOv3 architecture, training and checkpoint checks."""
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic.make_shapes_detection import make_shapes_detection
from lunarlearn.nn import ModuleList
from lunarlearn.nn.layers import Conv2D
from lunarlearn.nn.loss import YOLOLoss
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.models.detection import yolo
from lunarlearn.train.models.detection.utils import box_iou_xyxy, build_targets_per_scale, nms_xyxy, yolo_decode
from tests.helpers import assert_close_torch, to_torch
from tests.train.models import zoo_checks as zoo


class FlatDetector(yolo.YOLOv3):
    """Expose all three scales as one output for the shared zoo checks."""

    def forward(self, x):
        return ops.concatenate([p.reshape(x.shape[0], -1) for p in super().forward(x)], axis=1)


def tiny(cls=FlatDetector, small_first=True):
    # Keep every residual block and route, reducing only hidden channel counts.
    block = yolo.ConvBNAct

    def narrow(filters, **kwargs):
        return block(filters // 16, **kwargs)

    with patch.object(yolo, "ConvBNAct", narrow):
        return cls(2, num_anchors_per_scale=1, small_first=small_first)


def test_training(lunar):
    zoo.check_training(tiny, (4, 3, 32, 32), 7 * (16 + 4 + 1))


def test_restore(lunar):
    zoo.check_restore(tiny, (4, 3, 32, 32))


@pytest.mark.gpu
def test_devices(lunar, gpu):
    zoo.check_devices(tiny, (4, 3, 32, 32))


@pytest.mark.parametrize("classes,anchors", [(0, 3), (True, 1)])
def test_invalid_counts(lunar, classes, anchors):
    with pytest.raises(ValueError):
        yolo.YOLOv3(classes, anchors)


@pytest.mark.parametrize("anchors", [0, 1.5])
def test_invalid_anchors(lunar, anchors):
    with pytest.raises(ValueError):
        yolo.YOLOv3(2, anchors)


@pytest.mark.parametrize("small_first", [True, False])
def test_scales(lunar, small_first):
    model = tiny(yolo.YOLOv3, small_first)
    outputs = zoo.predict(model, zoo.image(1, 3, 32, 64))
    strides = [8, 16, 32] if small_first else [32, 16, 8]
    assert [p.shape for p in outputs] == [(1, 7, 32//s, 64//s) for s in strides]
    assert [416 * p.shape[2] // 32 for p in outputs] == ([52, 26, 13] if small_first else [13, 26, 52])


def torch_yolo(model, x):
    """Darknet-53 with three heads, written from Table 1 and Section 2.3 of the YOLOv3 report."""
    def block(layer, x, stride=1):
        w = to_torch(layer.conv.W).flatten(0, 1)  # (groups, filters, C, K, K) -> (filters, C, K, K)
        x = F.conv2d(x, w, stride=stride, padding=w.shape[2] // 2)
        x = F.batch_norm(x, None, None, to_torch(layer.norm.W).ravel(), to_torch(layer.norm.b).ravel(),
                         training=True, eps=layer.norm.epsilon)
        return F.leaky_relu(x, 0.1)

    def head(layer, x):
        for conv in layer.yolo_conv.layers:
            x = block(conv, x)
        wide = block(layer.features, x)
        pred = F.conv2d(wide, to_torch(layer.pred_conv.W).flatten(0, 1), to_torch(layer.pred_conv.b).ravel())
        return pred, x

    def upsample(x):
        return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    net = model.backbone
    x, maps = block(net.stem, x), []
    for i, repeats in enumerate((1, 2, 8, 8, 4), 1):
        x = block(getattr(net, f"down{i}"), x, stride=2)
        stage = list(getattr(net, f"stage{i}"))
        assert len(stage) == repeats
        for residual in stage:
            x = x + block(residual.conv2, block(residual.conv1, x))
        maps.append(x)
    large, route = head(model.head_large, maps[4])
    medium, route = head(model.head_medium, torch.cat([upsample(block(model.conv_upsample1, route)), maps[3]], 1))
    small, _ = head(model.head_small, torch.cat([upsample(block(model.conv_upsample2, route)), maps[2]], 1))
    return small, medium, large


def test_forward_against_torch(lunar):
    model = tiny(yolo.YOLOv3)
    x = zoo.image(2, 3, 64, 96)
    zoo.predict(model, x)  # Create the lazy weights without touching the running statistics.
    model.train()
    for actual, expected in zip(model(x), torch_yolo(model, to_torch(x)), strict=True):
        assert_close_torch(actual, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.slow
def test_coco(lunar):
    backend.set_dtype("float32")
    model = yolo.YOLOv3(80)
    outputs = zoo.predict(model, zoo.image(1, 3, 32, 32))
    assert [p.shape for p in outputs] == [(1, 255, s, s) for s in (4, 2, 1)]
    assert model.count_parameters() == 61_949_149


@pytest.mark.slow
def test_overfit_shapes(lunar):
    # Mean IoU including misses for data seeds 17, 18, 19 was .935, .854, .759.
    samples = make_shapes_detection(16, 16, max_objects=1, shape_scale=(.3, .45),
                                    background="none", random_state=17)
    x = Tensor(np.stack([s["image"] for s in samples]))
    truth = np.stack([s["boxes"][0] for s in samples])
    centers = (truth[:, :2] + truth[:, 2:]) / 2
    sizes = truth[:, 2:] - truth[:, :2]
    gt = np.column_stack(([s["labels"][0] for s in samples], centers, sizes))
    anchors = np.array([[6., 6.]])
    settings = ([anchors], [4], 3, (16, 16))
    targets = build_targets_per_scale(list(gt[:, None]), *settings)
    loss = YOLOLoss(*settings, lambda_obj=5)
    net = ModuleList([yolo.ConvBNAct(8, strides=2), yolo.ConvBNAct(16, strides=2),
                      yolo.DarknetResidualBlock(16), Conv2D(8, kernel_size=1, bias=True)])
    optimizer = Adam(learning_rate=.01)
    for _ in range(150):
        net.zero_grad()
        total, *_ = loss([net(x)], targets)
        total.backward()
        optimizer.step(net.parameters(with_layer=True))

    boxes, obj, cls = yolo_decode(zoo.predict(net, x), anchors, 3, 4, (16, 16))
    hits = []
    for i, sample in enumerate(samples):
        scores = obj.data[i] * cls.data[i].max(axis=1)
        best = nms_xyxy(boxes.data[i], scores, .5)[0]
        # One object per image. A wrong top class counts as zero, never drop misses.
        correct = cls.data[i, best].argmax() == sample["labels"][0]
        hits.append(box_iou_xyxy(boxes.data[i, [best]], sample["boxes"])[0, 0] if correct else 0.)
    assert np.mean(hits) >= .7, hits
