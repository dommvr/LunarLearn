"""Faster R-CNN inference, box geometry and differentiable RoI sampling."""
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.train.models.detection import FastRCNNHead, FasterRCNN, RegionProposalNetwork, RoIAlign, RPNHead
from lunarlearn.train.models.detection import utils
from tests.helpers import check_grad
from tests.train.models import zoo_checks as zoo


def test_anchor_grid(lunar):
    boxes = utils._generate_anchors((2, 4), (1, 4), 8, 2, 3)
    assert boxes.shape == (2 * 3 * 4, 4)
    first = np.array([[3, 3, 5, 5], [3.5, 2, 4.5, 6], [2, 2, 6, 6], [3, 0, 5, 8]])
    for cell, group in enumerate(boxes.reshape(6, 4, 4)):
        h, w = divmod(cell, 3)
        np.testing.assert_array_equal(group, first + [8*w, 8*h, 8*w, 8*h])
        width, height = (group[:, 2:] - group[:, :2]).T
        np.testing.assert_array_equal(width * height, [4, 4, 16, 16])
        np.testing.assert_array_equal(height / width, [1, 4, 1, 4])


# Ren et al. (2015), Eq. 2. Center offsets are fractions of the original sides.
ANCHORS = np.array([[0., 2, 4, 10], [1, 1, 9, 5]])
TARGETS = np.array([[0., 2, 8, 6], [1, 0, 5, 8]])
DELTAS = np.array([[.5, -.25, np.log(2), -np.log(2)], [-.25, .25, -np.log(2), np.log(2)]])


@pytest.mark.xfail(strict=True, reason="K-892")
def test_encode_and_roundtrip(lunar):
    encoded = utils._encode_boxes(ANCHORS, TARGETS)
    np.testing.assert_allclose(encoded, DELTAS)
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, encoded), TARGETS)


def test_decode(lunar):
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, DELTAS), TARGETS)


@pytest.mark.xfail(strict=True, reason="K-966")
def test_decode_tensor(lunar):
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, Tensor(DELTAS)), TARGETS)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.xfail(strict=True, reason="K-967")
def test_extreme_sizes(lunar, dtype):
    with np.errstate(over="ignore"):
        boxes = utils._decode_boxes(ANCHORS.astype(dtype), np.array([[0, 0, 1000, -1000],
                                                                    [0, 0, -1000, 1000]], dtype=dtype))
    assert np.isfinite(boxes).all()
    assert boxes[0, 2] - boxes[0, 0] > 4 and boxes[1, 3] - boxes[1, 1] > 4


@pytest.mark.xfail(strict=True, reason="K-892")
def test_clip(lunar):
    boxes = np.array([[-2., 1, 11, 9], [3, -1, 6, 3], [12, 7, 14, 8], [-4, -2, -1, -1]])
    np.testing.assert_array_equal(utils._clip_boxes_to_image(boxes, 6, 10),
                                  [[0, 1, 9, 5], [3, 0, 6, 3], [9, 5, 9, 5], [0, 0, 0, 0]])


@pytest.mark.xfail(strict=True, reason="K-892")
def test_min_size(lunar):
    boxes = np.array([[1., 1, 3, 3], [0, 0, 1.99, 5], [0, 0, 6, 1], [1, 2, 5, 8]])
    np.testing.assert_array_equal(utils._filter_small_boxes(boxes, 2), [0, 3])


# The RPN's differentiable outputs stop at its head, before proposal selection.
class HeadOutputs(Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        head = self.layer.head if isinstance(self.layer, RegionProposalNetwork) else self.layer
        return ops.concatenate([y.reshape(x.shape[0], -1) for y in head(x)], axis=1)


HEADS = [
    pytest.param(lambda: HeadOutputs(RPNHead(4, 2)), 2 * 3 * 2 * 5, id="rpn-head"),
    pytest.param(lambda: HeadOutputs(RegionProposalNetwork(4, (2,), (1, 2))), 2 * 3 * 2 * 5, id="rpn"),
    pytest.param(lambda: HeadOutputs(FastRCNNHead(4, 3, 2, 3, 12)), 3 * 5, id="fast-head"),
]
SHAPE = (4, 4, 2, 3)


@pytest.mark.parametrize("build,width", HEADS)
def test_head_steps(lunar, build, width):
    zoo.check_training(build, SHAPE, width)
    zoo.check_restore(build, SHAPE)


@pytest.mark.gpu
@pytest.mark.parametrize("build,width", HEADS)
def test_head_devices(lunar, gpu, build, width):
    zoo.check_devices(build, SHAPE)


def test_defaults(lunar):
    assert RegionProposalNetwork(4).num_anchors == 15
    assert FastRCNNHead(4, 3).pool_h == 7
    assert RoIAlign().out_w == 7
    assert FasterRCNN(Backbone(), 1, 3).rpn.feat_stride == 16


@pytest.mark.parametrize("build", [lambda: RPNHead(2, 0), lambda: FastRCNNHead(2, 0),
                                   lambda: RegionProposalNetwork(2, anchor_sizes=())])
def test_invalid_counts(lunar, build):
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("build", [lambda: RegionProposalNetwork(2, aspect_ratios=(-1,)),
                                   lambda: RegionProposalNetwork(2, pre_nms_topk=-1),
                                   lambda: FastRCNNHead(2, 3, pool_h=0),
                                   lambda: RoIAlign((0, 2)),
                                   lambda: FasterRCNN(Backbone(), 1, 3, feat_stride=0)])
@pytest.mark.xfail(strict=True, reason="K-968")
def test_invalid_geometry(lunar, build):
    with pytest.raises(ValueError):
        build()


def proposals(rpn, scores, deltas):
    n, _, h, w = scores.shape
    rpn.eval()
    with patch.object(rpn.head, "forward", return_value=(Tensor(scores), Tensor(deltas))):
        return rpn(zoo.image(n, 1, h, w), (16*h, 16*w))


# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_rpn_alignment(lunar):
    # One image per (row, column, anchor). Distinct deltas also check all four channels.
    rpn = RegionProposalNetwork(1, (4,), (1, 4), pre_nms_topk=1)
    scores = np.zeros((12, 2, 2, 3))
    deltas = np.zeros((12, 8, 2, 3))
    expected = []
    for i, (h, w, a) in enumerate(np.ndindex(2, 3, 2)):
        scores[i, a, h, w] = 9
        cx, cy = 8 + 16*w, 8 + 16*h
        dx, dy = [(2, 2), (1, 4)][a]
        expected.append([[cx-dx, cy-dy, cx+dx, cy+dy]])
        deltas[i, 4*a:4*a+4, h, w] = [.25, -.25, np.log(2), -np.log(2)]
    for actual, box in zip(proposals(rpn, scores, np.zeros_like(deltas)), expected, strict=True):
        np.testing.assert_array_equal(actual, box)
    shifted = proposals(rpn, scores, deltas)
    assert len(shifted) == 12
    for i, actual in enumerate(shifted):
        x, y, u, v = expected[i][0]
        np.testing.assert_allclose(actual, [[x-(u-x)/4, y, u+3*(u-x)/4, (y+v)/2]])


@pytest.mark.parametrize("pre,post,indices", [(2, 8, [2]), (8, 2, [2, 0]), (8, 8, [2, 0, 3])])
# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_rpn_limits(lunar, pre, post, indices):
    rpn = RegionProposalNetwork(1, (4,), (1,), pre_nms_topk=pre, post_nms_topk=post, nms_thresh=.5)
    scores = np.array([[[[2., 3., 4., 1.]]]])
    deltas = np.zeros((1, 4, 1, 4))
    deltas[0, 0, 0, 1] = 4.25  # move second box 17 pixels, IoU = 3/5 with the winner
    boxes, = proposals(rpn, scores, deltas)
    np.testing.assert_array_equal(boxes, [[6+16*i, 6, 10+16*i, 10] for i in indices])


# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_rpn_empty(lunar):
    rpn = RegionProposalNetwork(1, (4,), (1,), min_box_size=5)
    boxes, = proposals(rpn, np.ones((1, 1, 1, 1)), np.zeros((1, 4, 1, 1)))
    assert boxes.shape == (0, 4)


# Pixel centers have integer coordinates. Extend the border for samples outside.
def roi_reference(feature, boxes, size, scale, samples):
    channels, height, width = feature.shape
    rows, cols = size
    out = np.zeros((len(boxes), channels, rows, cols))
    for n, (left, top, right, bottom) in enumerate(boxes * scale):
        for i, j in np.ndindex(rows*samples, cols*samples):
            y = top + (bottom-top)*(i+.5)/(rows*samples)
            x = left + (right-left)*(j+.5)/(cols*samples)
            for dy, dx in np.ndindex(2, 2):
                v, u = int(np.floor(y))+dy, int(np.floor(x))+dx
                weight = (1-abs(y-v)) * (1-abs(x-u))
                pixel = feature[:, np.clip(v, 0, height-1), np.clip(u, 0, width-1)]
                out[n, :, i//samples, j//samples] += pixel * weight / samples**2
    return out


ROIS = [np.array([[.5, .25, 6.5, 5.], [-2., -1, 4, 4], [4, 2, 9, 8]]),
        np.empty((0, 4)), np.array([[0., 0, 8, 6]])]


@pytest.mark.xfail(strict=True, reason="K-893")
def test_roi_linear(lunar):
    y, x = np.indices((4, 5))
    feature = Tensor((3*x + 5*y + 2.)[None, None])
    pooled, = RoIAlign((2, 2))(feature, [np.array([[.25, .5, 3.25, 2.5]])])
    np.testing.assert_allclose(pooled.data, [[[[10, 14.5], [15, 19.5]]]])


@pytest.mark.xfail(strict=True, reason="K-893")
def test_roi_grid_sample(lunar):
    feature = zoo.image(1, 2, 4, 5)
    grid = torch.tensor([[[[-1., -1.], [-.5, -1.], [0., -1.]],
                          [[-1., 0.], [-.5, 0.], [0., 0.]]]], dtype=torch.double)
    # Pixel centers (0, 1, 2) x (0, 1.5) on a 5 by 4 map.
    expected = F.grid_sample(torch.from_numpy(feature.data), grid, align_corners=True, padding_mode="border")
    pooled, = RoIAlign((2, 3))(feature, [np.array([[-.5, -.75, 2.5, 2.25]])])
    np.testing.assert_allclose(pooled.data, expected.numpy())


@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.xfail(strict=True, reason="K-893")
def test_roi_bins(lunar, samples):
    feature = zoo.image(3, 2, 4, 5)
    kwargs = {} if samples == 1 else {"sampling_ratio": samples}
    outputs = RoIAlign((2, 3), .5, **kwargs)(feature, ROIS)
    for actual, image, boxes in zip(outputs, feature.data, ROIS, strict=True):
        np.testing.assert_allclose(actual.data, roi_reference(image, boxes, (2, 3), .5, samples))


@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.xfail(strict=True, reason="K-893")
def test_roi_gradient(lunar, samples):
    kwargs = {} if samples == 1 else {"sampling_ratio": samples}
    layer = RoIAlign((2, 3), .5, **kwargs)
    check_grad(lambda x: ops.concatenate(layer(x, ROIS), axis=0), [np.random.randn(3, 1, 4, 5)])


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-893")
def test_roi_gpu(lunar, gpu):
    data = np.random.randn(3, 2, 4, 5).astype(np.float32)
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    feature = Tensor(gpu.asarray(data), requires_grad=True)
    outputs = RoIAlign((2, 3), .5)(feature, [gpu.asarray(b, dtype=gpu.float32) for b in ROIS])
    for actual, image, boxes in zip(outputs, data, ROIS, strict=True):
        assert actual.device == "gpu"
        np.testing.assert_allclose(actual.data.get(), roi_reference(image, boxes, (2, 3), .5, 1),
                                   rtol=1e-5, atol=1e-6)
    ops.concatenate(outputs, axis=0).sum().backward()
    # Bilinear weights sum to one per output, including at the boundary.
    np.testing.assert_allclose(feature.grad.sum(axis=(1, 2, 3)).get(), [36, 0, 12], rtol=1e-5)


# K-966 follows the stale self argument.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_nan_proposal(lunar):
    with pytest.raises(ValueError, match="NaN"):
        utils._rcnn_inference(Tensor(np.zeros((1, 3))), Tensor(np.zeros((1, 12))),
                              [np.array([[0., 0, np.nan, 4]])], [(8, 8)])


def assert_detections(result, boxes, labels, scores):
    assert set(result) == {"boxes", "labels", "scores"}
    for value in result.values():
        assert backend.device_of(value) == backend.get_device()
    assert result["labels"].dtype == np.int64
    order = np.argsort(backend.to_device(result["scores"], "cpu"))[::-1]
    for key, expected in [("labels", labels), ("scores", scores), ("boxes", np.array(boxes).reshape(-1, 4))]:
        actual = backend.to_device(result[key], "cpu")
        assert actual.shape == np.shape(expected)
        np.testing.assert_allclose(actual[order], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("threshold,nms,limit,keep", [
    (.15, .5, 10, [0, 1, 3]), (.15, .95, 10, [0, 1, 2, 3]),
    (.15, .5, 2, [0, 1]), (.55, .5, 10, [0]),
])
# K-966 follows the stale self argument.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_class_selection(lunar, threshold, nms, limit, keep):
    # The first two proposals overlap (IoU 9/11). The first survives for both classes.
    boxes = np.array([[0., 0, 10, 10], [1, 0, 11, 10], [12, 4, 20, 12]])
    probs = [[.1, .52, .38], [.45, .46, .09], [.1, .1, .8], [.98, .01, .01]]
    deltas = np.zeros((4, 12))
    deltas[2, 8] = .25  # move only the class-2 box two pixels to the right
    results = utils._rcnn_inference(Tensor(np.log(probs) + 1000), Tensor(deltas),
                                    [boxes, boxes[:0], boxes[:1]], [(12, 22), (8, 8), (10, 10)],
                                    score_thresh=threshold, nms_thresh=nms, max_detections=limit)
    assert isinstance(results, list) and len(results) == 3
    expected = np.array([[14, 4, 21, 11], boxes[0], boxes[1], boxes[0]])
    assert_detections(results[0], expected[keep], np.array([2, 1, 1, 2])[keep], np.array([.8, .52, .46, .38])[keep])
    for result in results[1:]:
        assert_detections(result, [], [], [])


class Backbone(Module):
    def forward(self, images):
        return images[:, :1, ::8, ::8]


def detector():
    model = FasterRCNN(Backbone(), 1, 3, (4,), (1,), 8, (1, 1))
    model.rpn.post_nms_topk = 1
    return model


def known_detector():
    model = detector()
    model.eval()
    model.rpn.head(zoo.image(2, 1, 1, 1))
    model.head(zoo.image(2, 1, 1, 1))
    for p in model.parameters():
        p.data.fill(0)
    model.rpn.head.conv.W.data[..., 1, 1] = 1
    model.rpn.head.objectness.W.data.fill(1)
    # Pass one positive feature through both ReLUs. Logits are [0, 6, 5] or [0, -6, -7].
    model.head.fc1.W.data[0, 0] = model.head.fc2.W.data[0, 0] = 1
    model.head.cls_score.W.data[1:, 0] = 12
    model.head.cls_score.b.data[0, 1:] = backend.xp.array([-6, -7])
    return model


def detect(model):
    images = backend.xp.zeros((2, 3, 8, 16), dtype=backend.DTYPE)
    # Only the right cell activates. Select it with the real 3x3 and 1x1 convolutions.
    images[0, :, :, 8:] = 1
    model.eval()
    with backend.no_grad():
        results = model(Tensor(images), [(8, 16)] * 2)
    assert isinstance(results, list) and len(results) == 2
    weights = np.exp([0, 6, 5])
    assert_detections(results[0], [[10, 2, 14, 6]] * 2, [1, 2], weights[1:] / weights.sum())
    assert_detections(results[1], [], [], [])


# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_eval(lunar):
    detect(known_detector())


@pytest.mark.gpu
# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_eval_gpu(lunar, gpu):
    model = known_detector()
    detect(model)
    state = model.state_dict()
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    clone = detector()
    assert clone.load_state_dict(state) == ([], [])
    detect(clone)


# K-893 and K-966 follow the missing anchor arguments.
@pytest.mark.xfail(strict=True, reason="K-892")
def test_no_proposals(lunar):
    model = detector()
    model.rpn.min_box_size = 100
    model.eval()
    results = model(zoo.image(2, 3, 8, 8), [(8, 8)] * 2)
    assert len(results) == 2
    for result in results:
        assert_detections(result, [], [], [])


# The RPN runs before the missing F8 guard (K-969).
@pytest.mark.xfail(strict=True, reason="K-892")
def test_training_deferred(lunar):
    model = detector()
    targets = [{"boxes": ANCHORS, "labels": np.array([1, 2])}]
    with pytest.raises(NotImplementedError, match="F8"):
        model(zoo.image(1, 3, 8, 8), [(8, 8)], targets=targets)


@pytest.mark.xfail(strict=True, reason="K-969")
def test_training_without_proposals(lunar):
    # Isolate the current empty-proposal shortcut from K-892.
    model = detector()
    targets = [{"boxes": ANCHORS, "labels": np.array([1, 2])}]
    with patch.object(model.rpn, "forward", return_value=([np.empty((0, 4))], None)):
        with pytest.raises(NotImplementedError, match="F8"):
            model(zoo.image(1, 3, 8, 8), [(8, 8)], targets=targets)
