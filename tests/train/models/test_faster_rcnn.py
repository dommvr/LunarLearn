"""Faster R-CNN training, inference, box geometry and differentiable RoI sampling."""
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic.make_shapes_detection import make_shapes_detection
from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import Conv2D
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.metrics import MeanAveragePrecision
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


def test_encode_and_roundtrip(lunar):
    encoded = utils._encode_boxes(ANCHORS, TARGETS)
    np.testing.assert_allclose(encoded, DELTAS)
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, encoded), TARGETS)


def test_decode(lunar):
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, DELTAS), TARGETS)


def test_decode_tensor(lunar):
    np.testing.assert_allclose(utils._decode_boxes(ANCHORS, Tensor(DELTAS)), TARGETS)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_sizes(lunar, dtype):
    with np.errstate(over="ignore"):
        boxes = utils._decode_boxes(ANCHORS.astype(dtype), np.array([[0, 0, 1000, -1000],
                                                                    [0, 0, -1000, 1000]], dtype=dtype))
    assert np.isfinite(boxes).all()
    assert boxes[0, 2] - boxes[0, 0] > 4 and boxes[1, 3] - boxes[1, 1] > 4


def test_clip(lunar):
    boxes = np.array([[-2., 1, 11, 9], [3, -1, 6, 3], [12, 7, 14, 8], [-4, -2, -1, -1]])
    np.testing.assert_array_equal(utils._clip_boxes_to_image(boxes, 6, 10),
                                  [[0, 1, 10, 6], [3, 0, 6, 3], [10, 6, 10, 6], [0, 0, 0, 0]])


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
def test_invalid_geometry(lunar, build):
    with pytest.raises(ValueError):
        build()


def proposals(rpn, scores, deltas):
    n, _, h, w = scores.shape
    rpn.eval()
    with patch.object(rpn.head, "forward", return_value=(Tensor(scores), Tensor(deltas))):
        return rpn(zoo.image(n, 1, h, w), (16*h, 16*w))


# K-893 and K-966 follow the missing anchor arguments.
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
def test_rpn_limits(lunar, pre, post, indices):
    rpn = RegionProposalNetwork(1, (4,), (1,), pre_nms_topk=pre, post_nms_topk=post, nms_thresh=.5)
    scores = np.array([[[[2., 3., 4., 1.]]]])
    deltas = np.zeros((1, 4, 1, 4))
    deltas[0, 0, 0, 1] = 4.25  # move second box 17 pixels, IoU = 3/5 with the winner
    boxes, = proposals(rpn, scores, deltas)
    np.testing.assert_array_equal(boxes, [[6+16*i, 6, 10+16*i, 10] for i in indices])


# K-893 and K-966 follow the missing anchor arguments.
def test_rpn_empty(lunar):
    rpn = RegionProposalNetwork(1, (4,), (1,), min_box_size=5)
    boxes, = proposals(rpn, np.ones((1, 1, 1, 1)), np.zeros((1, 4, 1, 1)))
    assert boxes.shape == (0, 4)


# Cell i is centered at i + 0.5 in feature units. Extend the border for samples outside.
def roi_reference(feature, boxes, size, scale, samples):
    channels, height, width = feature.shape
    rows, cols = size
    out = np.zeros((len(boxes), channels, rows, cols))
    for n, (left, top, right, bottom) in enumerate(boxes * scale - .5):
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


def test_roi_linear(lunar):
    y, x = np.indices((4, 5))
    feature = Tensor((3*x + 5*y + 2.)[None, None])
    pooled, = RoIAlign((2, 2))(feature, [np.array([[.25, .5, 3.25, 2.5]])])
    np.testing.assert_allclose(pooled.data, [[[[6, 10.5], [11, 15.5]]]])


def test_roi_grid_sample(lunar):
    feature = zoo.image(1, 2, 4, 5)
    # Bin centers (0, 1, 2) x (0, 1.5) in pixel units. With align_corners=False
    # a pixel coordinate p maps to 2*p/length - 1, including half-pixel borders.
    grid = torch.tensor([[[[-1., -1.], [-.6, -1.], [-.2, -1.]],
                          [[-1., -.25], [-.6, -.25], [-.2, -.25]]]], dtype=torch.double)
    expected = F.grid_sample(torch.from_numpy(feature.data), grid, align_corners=False, padding_mode="border")
    pooled, = RoIAlign((2, 3))(feature, [np.array([[-.5, -.75, 2.5, 2.25]])])
    np.testing.assert_allclose(pooled.data, expected.numpy())


@pytest.mark.parametrize("samples", [1, 2])
def test_roi_bins(lunar, samples):
    feature = zoo.image(3, 2, 4, 5)
    kwargs = {} if samples == 1 else {"sampling_ratio": samples}
    outputs = RoIAlign((2, 3), .5, **kwargs)(feature, ROIS)
    for actual, image, boxes in zip(outputs, feature.data, ROIS, strict=True):
        np.testing.assert_allclose(actual.data, roi_reference(image, boxes, (2, 3), .5, samples))


@pytest.mark.parametrize("samples", [1, 2])
def test_roi_gradient(lunar, samples):
    kwargs = {} if samples == 1 else {"sampling_ratio": samples}
    layer = RoIAlign((2, 3), .5, **kwargs)
    check_grad(lambda x: ops.concatenate(layer(x, ROIS), axis=0), [np.random.randn(3, 1, 4, 5)])


@pytest.mark.gpu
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
    expected = np.array([[14, 4, 22, 12], boxes[0], boxes[1], boxes[0]])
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
def test_eval(lunar):
    detect(known_detector())


@pytest.mark.gpu
# K-893 and K-966 follow the missing anchor arguments.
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
def test_no_proposals(lunar):
    model = detector()
    model.rpn.min_box_size = 100
    model.eval()
    results = model(zoo.image(2, 3, 8, 8), [(8, 8)] * 2)
    assert len(results) == 2
    for result in results:
        assert_detections(result, [], [], [])


def test_training_requires_targets(lunar):
    images = zoo.image(1, 3, 8, 8)
    with pytest.raises(ValueError, match="targets"):
        detector()(images)
    model = known_detector()
    with backend.no_grad():
        expected, = model(images, [(8, 8)])
        actual, = model(images, targets=[dict(boxes=ANCHORS[:0], labels=np.empty(0, int))])
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.xfail(strict=True, reason="K-1007")
def test_training_requires_rpn_train_mode(lunar, batch):
    model = known_detector()
    model.train()
    model.rpn.eval()
    targets = [dict(boxes=TARGETS[:1], labels=np.array([2])) for _ in range(batch)]
    with patch.object(model.backbone, "forward", wraps=model.backbone.forward) as features:
        with pytest.raises(ValueError, match=r"rpn.*train\(\).*frozen"):
            model(zoo.image(batch, 3, 8, 8), targets=targets)
        features.assert_not_called()
    detect(model)


def test_training_without_proposals(lunar):
    model = detector()
    model.rpn.min_box_size = 100
    for count in (1, 0):
        target = dict(boxes=TARGETS[:count], labels=np.array([2])[:count])
        losses = model(zoo.image(1, 3, 8, 8), targets=[target])
        assert set(losses) == LOSS_KEYS
        assert (losses["loss_classifier"].data > 0) == bool(count)
        if not count:
            assert losses["loss_objectness"].data > 0
            for key in LOSS_KEYS - {"loss_objectness"}:
                assert losses[key].data == 0 and losses[key].requires_grad
        sum(losses.values()).backward()


# F7.15N-C: cases that the tests above did not separate.
class CellMeans(Module):
    """Average each 8x8 block, so a feature cell covers exactly its own pixels."""
    def forward(self, images):
        n, _, h, w = images.shape
        return images[:, :1].reshape(n, 1, h // 8, 8, w // 8, 8).mean(axis=(3, 5))


def rectangle_detector():
    """Detect a bright 24x24 square: the RPN fires on its middle cell, both stages move the box."""
    model = FasterRCNN(CellMeans(), 1, 3, (16,), (1,), 8, (3, 3))
    model.eval()
    model.rpn.post_nms_topk = 1
    model.rpn.head(zoo.image(1, 1, 3, 3))
    model.head(zoo.image(1, 1, 3, 3))
    for p in model.parameters():
        p.data.fill(0)

    def fill(array, values):
        array[...] = backend.xp.asarray(values, dtype=array.dtype).reshape(array.shape)

    rpn, head = model.rpn.head, model.head
    # The 3x3 sum is 9 only over the middle cell. The bias leaves one positive logit.
    rpn.conv.W.data.fill(1)
    rpn.objectness.W.data.fill(1)
    fill(rpn.objectness.b.data, [-7.5])
    # The 16 pixel anchor becomes a 20 pixel proposal, moved right by 2 and up by 2.
    fill(rpn.bbox_deltas.b.data, [2/16, -2/16, np.log(20/16), np.log(20/16)])
    # The head moves it back and grows it to 24 pixels, for class 2 only.
    fill(head.bbox_pred.b.data, [0]*8 + [-2/20, 2/20, np.log(24/20), np.log(24/20)])
    # Logit 2 is the pooled value of the middle bin, well inside the square, times 6.
    head.fc1.W.data[0, 4] = head.fc2.W.data[0, 0] = 1
    head.cls_score.W.data[2, 0] = 6
    fill(head.cls_score.b.data, [0, -9, 0])
    return model


def detect_rectangles():
    # The second image is padded: only its top left 40x56 pixels are valid.
    corners, shapes = [(40, 16), (24, 8)], [(64, 96), (40, 56)]
    images = np.zeros((2, 3, 64, 96), dtype=np.dtype(backend.DTYPE))
    for image, (x, y) in zip(images, corners, strict=True):
        image[:, y:y+24, x:x+24] = 1
    with backend.no_grad():
        results = rectangle_detector()(Tensor(backend.xp.asarray(images)), shapes)
    weights = np.exp([0, -9, 6])
    for result, (x, y) in zip(results, corners, strict=True):
        assert_detections(result, [[x, y, x+24, y+24]], [2], weights[2:] / weights.sum())


def test_known_rectangle(lunar):
    detect_rectangles()


@pytest.mark.gpu
def test_known_rectangle_gpu(lunar, gpu):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    detect_rectangles()


def test_rpn_clips_to_each_image(lunar):
    rpn = RegionProposalNetwork(1, (40,), (1,), nms_thresh=1)
    rpn.eval()
    with patch.object(rpn.head, "forward", return_value=(Tensor(np.zeros((2, 1, 1, 1))),
                                                         Tensor(np.zeros((2, 4, 1, 1))))):
        first, second = rpn(zoo.image(2, 1, 1, 1), [(20, 26), (11, 15)])
    # A 40 pixel anchor around (8, 8) spans -12..28.
    np.testing.assert_array_equal(first, [[0, 0, 26, 20]])
    np.testing.assert_array_equal(second, [[0, 0, 15, 11]])


def test_final_boxes_clip_to_each_image(lunar):
    boxes = np.array([[-5., -5, 50, 50]])
    results = utils._rcnn_inference(Tensor(np.array([[0., 5], [0, 5]])), Tensor(np.zeros((2, 8))),
                                    [boxes, boxes], [(20, 26), (11, 15)])
    np.testing.assert_array_equal(results[0]["boxes"], [[0, 0, 26, 20]])
    np.testing.assert_array_equal(results[1]["boxes"], [[0, 0, 15, 11]])


def test_rpn_ties_before_nms(lunar):
    # Equal scores: the limit keeps larger indices, the order that nms_xyxy documents.
    rpn = RegionProposalNetwork(1, (4,), (1,), pre_nms_topk=2)
    boxes, = proposals(rpn, np.zeros((1, 1, 1, 4)), np.zeros((1, 4, 1, 4)))
    np.testing.assert_array_equal(boxes[:, 0], [54, 38])


def test_small_boxes_do_not_use_up_the_limit(lunar):
    # The best cell gives a box below the minimum size, so the second one takes the only slot.
    rpn = RegionProposalNetwork(1, (4,), (1,), pre_nms_topk=1, min_box_size=3)
    deltas = np.zeros((1, 4, 1, 2))
    deltas[0, 2:, 0, 0] = -2
    boxes, = proposals(rpn, np.array([[[[5., 1.]]]]), deltas)
    np.testing.assert_array_equal(boxes, [[22, 6, 26, 10]])


def test_rpn_nms_threshold(lunar):
    # The second box moves 15 pixels onto the first: IoU 3/5.
    deltas = np.zeros((1, 4, 1, 2))
    deltas[0, 0, 0, 1] = -15 / 4
    for threshold, count in [(.5, 1), (.65, 2)]:
        rpn = RegionProposalNetwork(1, (4,), (1,), nms_thresh=threshold)
        boxes, = proposals(rpn, np.array([[[[2., 1.]]]]), deltas)
        assert len(boxes) == count


def test_roi_blocks(lunar):
    # 2048 channels and 7x7 bins take 784 KiB per region in float64, so 13 regions need two blocks.
    boxes = np.random.uniform(0, 6, (13, 2, 2))
    boxes.sort(axis=1)
    boxes = boxes.reshape(-1, 4)
    row = np.random.randn(2, 1, 3, 4)
    feature = Tensor(np.repeat(row, 2048, axis=1), requires_grad=True)
    # The first block ends inside the second image.
    split = [boxes[:7], boxes[7:]]
    outputs = RoIAlign((7, 7), .5)(feature, split)
    for actual, image, group in zip(outputs, row, split, strict=True):
        expected = roi_reference(image, group, (7, 7), .5, 1)
        for channel in (0, 2047):
            np.testing.assert_allclose(actual.data[:, channel], expected[:, 0])
    ops.concatenate(outputs, axis=0).sum().backward()
    np.testing.assert_allclose(feature.grad.sum(axis=(1, 2, 3)), [7*49*2048, 6*49*2048])


def test_nan_rpn_scores(lunar):
    # The size filter drops every box, so NMS never sees the scores.
    rpn = RegionProposalNetwork(1, (4,), (1,), min_box_size=5)
    with pytest.raises(ValueError, match="NaN"):
        proposals(rpn, np.array([[[[1., np.nan, 2.]]]]), np.zeros((1, 4, 1, 3)))


def test_nan_rpn_deltas(lunar):
    rpn = RegionProposalNetwork(1, (4,), (1,))
    with pytest.raises(ValueError, match="NaN"):
        proposals(rpn, np.zeros((1, 1, 1, 1)), np.full((1, 4, 1, 1), np.nan))


def test_nan_and_length_of_rois(lunar):
    layer = RoIAlign((1, 1))
    with pytest.raises(ValueError, match="NaN"):
        layer(zoo.image(1, 1, 3, 3), [np.array([[0, 0, np.nan, 2]])])
    with pytest.raises(ValueError, match="2 arrays"):
        layer(zoo.image(2, 1, 3, 3), [np.array([[0., 0, 1, 2]])])


@pytest.mark.parametrize("bad", ["logits", "deltas"])
def test_nan_head_outputs(lunar, bad):
    # Class 2 stays below the score threshold, so only an explicit check sees its offsets.
    values = {"logits": np.array([[0., 9, -9]]), "deltas": np.zeros((1, 12))}
    values[bad][0, -1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        utils._rcnn_inference(Tensor(values["logits"]), Tensor(values["deltas"]),
                              [np.array([[0., 0, 4, 4]])], [(8, 8)])


@pytest.mark.parametrize("build", [
    lambda: RegionProposalNetwork(2, nms_thresh=1.5), lambda: RegionProposalNetwork(2, nms_thresh=np.nan),
    lambda: RegionProposalNetwork(2, min_box_size=-1), lambda: RegionProposalNetwork(2, post_nms_topk=0),
    lambda: RoIAlign(spatial_scale=0), lambda: RoIAlign(spatial_scale=np.inf),
    lambda: RoIAlign(sampling_ratio=0), lambda: FastRCNNHead(2, 3, hidden_dim=0),
])
def test_invalid_limits(lunar, build):
    with pytest.raises(ValueError):
        build()


def test_rpn_invalid_batch(lunar):
    with pytest.raises(ValueError, match="targets"):
        RegionProposalNetwork(1)(zoo.image(1, 1, 1, 1), (16, 16), targets=[])


def test_published_defaults(lunar):
    # Ren et al. (2015): 6000 and 1000 proposals, IoU 0.7. Detectron: score 0.05, IoU 0.5, 100 boxes.
    rpn = RegionProposalNetwork(1)
    assert (rpn.pre_nms_topk, rpn.post_nms_topk, rpn.nms_thresh) == (6000, 1000, .7)
    # 120 separate boxes of class 1, then pairs around both thresholds.
    grid = np.array([[20.*(i % 12), 20.*(i // 12), 20.*(i % 12) + 10, 20.*(i // 12) + 10] for i in range(120)])

    def count(boxes, probability):
        logits = np.tile(np.log([1 - probability, probability]), (len(boxes), 1))
        result, = utils._rcnn_inference(Tensor(logits), Tensor(np.zeros((len(boxes), 8))), [boxes], [(300, 300)])
        return len(result["scores"])

    assert count(grid, .9) == 100
    assert (count(grid[:1], .06), count(grid[:1], .04)) == (1, 0)
    # Shifts of 3 and 4 pixels in 10 give IoU 7/13 and 6/14.
    assert (count(grid[:1] + [[0, 0, 0, 0], [3, 0, 3, 0]], .9), count(grid[:1] + [[0, 0, 0, 0], [4, 0, 4, 0]], .9)) == (1, 2)


@pytest.mark.gpu
def test_input_device_over_backend(lunar, gpu):
    """Arrays stay on the device of the input after the backend switches."""
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    feature = zoo.image(1, 1, 2, 3)
    scores, deltas = Tensor(gpu.zeros((1, 1, 2, 3), "f4")), Tensor(gpu.zeros((1, 4, 2, 3), "f4"))
    logits, offsets = Tensor(gpu.asarray([[0, 5]], "f4")), Tensor(gpu.zeros((1, 8), "f4"))
    box = gpu.asarray([[0, 0, 4, 4]], "f4")
    rpn = RegionProposalNetwork(1, (4,), (1,))
    layer = RoIAlign((2, 2))
    backend.use_cpu()
    with patch.object(rpn.head, "forward", return_value=(scores, deltas)):
        boxes, = rpn(feature, (32, 48))
    assert backend.device_of(boxes) == "gpu" and len(boxes) == 6
    assert layer(feature, [box])[0].device == "gpu"
    result, = utils._rcnn_inference(logits, offsets, [box], [(8, 8)])
    assert {backend.device_of(value) for value in result.values()} == {"gpu"}

    on_host = zoo.image(1, 1, 2, 3)
    backend.use_gpu(warmup=False)
    assert layer(on_host, [np.array([[0, 0, 4, 4]], dtype="f4")])[0].device == "cpu"


def test_growth_limit(lunar):
    # Sides grow at most by 1000/16, as in torchvision's BoxCoder. Shrinking is not limited.
    boxes = utils._decode_boxes(np.array([[0., 0, 2, 4]] * 2), np.array([[0, 0, 9, 9], [0, 0, -9, -9.]]))
    np.testing.assert_allclose(boxes[:, 2:] - boxes[:, :2], [[125, 250], [2*np.exp(-9), 4*np.exp(-9)]], rtol=1e-9)


def test_heads_against_torch(lunar):
    def weights(layer):
        # Convolution kernels carry a leading group axis: (1, out, in, h, w).
        W = layer.W.data
        return [torch.from_numpy(W[0] if W.ndim == 5 else W), torch.from_numpy(layer.b.data.reshape(-1))]

    x = zoo.image(4, 4, 2, 3)
    source = torch.from_numpy(x.data)
    head = RPNHead(5, 2)
    outputs = head(x)
    hidden = F.relu(F.conv2d(source, *weights(head.conv), padding=1))
    for actual, layer in zip(outputs, [head.objectness, head.bbox_deltas], strict=True):
        np.testing.assert_allclose(actual.data, F.conv2d(hidden, *weights(layer)).numpy(), atol=1e-12)

    head = FastRCNNHead(4, 3, 2, 3, 6)
    outputs = head(x)
    hidden = source.flatten(1)
    for layer in (head.fc1, head.fc2):
        hidden = F.relu(F.linear(hidden, *weights(layer)))
    for actual, layer in zip(outputs, [head.cls_score, head.bbox_pred], strict=True):
        np.testing.assert_allclose(actual.data, F.linear(hidden, *weights(layer)).numpy(), atol=1e-12)


@pytest.mark.parametrize("stride", [1, 8, 16])
def test_roi_anchor_centers(lunar, stride):
    anchors = utils._generate_anchors((stride,), (1,), stride, 5, 7)
    centers = (anchors[:, :2] + anchors[:, 2:]) / 2
    feature = Tensor(centers.T.reshape(1, 2, 5, 7))
    box = np.array([[1., 1., 5.5, 4.]]) * stride
    pooled, = RoIAlign((2, 3), 1 / stride)(feature, [box])
    # Each bin spans 1.5 cells. Bilinear interpolation reproduces x and y exactly.
    x, y = np.meshgrid([1.75, 3.25, 4.75], [1.75, 3.25])
    np.testing.assert_array_equal(pooled.data[0], np.stack([x, y]) * stride)


def test_roi_square(lunar):
    data = np.zeros((1, 1, 5, 5))
    data[:, :, 1:4, 1:4] = 1
    pooled, = RoIAlign((3, 3), 1/8)(Tensor(data), [np.array([[8., 8, 32, 32]])])
    np.testing.assert_array_equal(pooled.data, np.ones((1, 1, 3, 3)))


def test_roi_border(lunar):
    # Samples at 0.25 and 1.75 lie beyond the two centers at 0.5 and 1.5.
    data = np.arange(4.).reshape(1, 1, 2, 2)
    pooled, = RoIAlign((2, 2))(Tensor(data), [np.array([[-.5, -.5, 2.5, 2.5]])])
    np.testing.assert_array_equal(pooled.data, data)


@pytest.mark.gpu
def test_roi_autocast(lunar, gpu, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    data = gpu.asarray(np.random.uniform(-1, 1, (1, 4, 64, 64)), dtype=gpu.float16)
    boxes = gpu.asarray([[5.3, 11.7, 1024, 1019.6], [801.4, 763.8, 999.1, 1024]], dtype=gpu.float32)
    layer = RoIAlign((7, 7), 1/16)
    reference, = layer(Tensor(data.astype(gpu.float32)), [boxes])
    feature = Tensor(data, dtype=gpu.float16, requires_grad=True)
    lunar.set_mixed_precision(True)
    with amp.autocast():
        pooled, = layer(feature, [boxes])
    assert pooled.dtype == gpu.float16
    pooled.sum().backward()
    assert feature.grad.dtype == gpu.float16
    # For |features| <= 1 allow four half-precision epsilons for rounding
    # weights, products and sums in two successive linear interpolations.
    np.testing.assert_allclose(pooled.data.get(), reference.data.get(), rtol=0, atol=4*np.finfo(np.float16).eps)


DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pre,post", [(1, 4), (4, 1), (4, 4)])
def test_rpn_empty_sides(lunar, request, device, pre, post):
    if device == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    rpn = RegionProposalNetwork(1, (12,), (1,), pre_nms_topk=pre, post_nms_topk=post)
    rpn.eval()
    # The first anchor spans [2,14] on both axes. The other three start at
    # 18 on x, y or both and outrank it, even in the padded images.
    scores = Tensor(np.tile([[1., 4.], [3., 2.]], (3, 1, 1, 1)))
    deltas = Tensor(np.zeros((3, 4, 2, 2)))
    with patch.object(rpn.head, "forward", return_value=(scores, deltas)):
        full, partial, empty = rpn(zoo.image(3, 1, 2, 2), [(32, 32), (12, 12), (1, 1)])
    for boxes in (full, partial, empty):
        assert backend.device_of(boxes) == device
        assert (boxes[:, 2:] > boxes[:, :2]).all()
    assert full.shape == (min(pre, post), 4)
    np.testing.assert_array_equal(backend.to_device(partial, "cpu"), [[2, 2, 12, 12]])
    assert empty.shape == (0, 4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1])
def test_head_empty_sides(lunar, request, device, axis):
    if device == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    boxes = backend.xp.asarray([[1, 1, 5, 5], [6, 6, 10, 10]], dtype=backend.DTYPE)
    logits = Tensor(np.log([[.1, .9], [.2, .8], [.1, .9]]))
    deltas = np.zeros((3, 8))
    # Shift the highest scoring foreground box in each image by 4 * 4 pixels.
    deltas[[0, 2], 4 + axis] = 4
    first, empty = utils._rcnn_inference(logits, Tensor(deltas), [boxes, boxes[:1]],
                                         [(16, 16), (12, 12)], max_detections=1)
    assert_detections(first, [[6, 6, 10, 10]], [1], [.8])
    assert_detections(empty, [], [], [])


def test_rectangle_at_corner(lunar):
    images = np.zeros((1, 3, 64, 96))
    images[:, :, 40:, 72:] = 1
    with backend.no_grad():
        result, = rectangle_detector()(Tensor(images), [(64, 96)])
    np.testing.assert_allclose(result["boxes"], [[72, 40, 96, 64]], rtol=0, atol=1e-12)


def test_clip_matches_yolo(lunar):
    # Zero offsets place a 112x112 anchor at (48,48) for stride 96.
    boxes, _, _ = utils.yolo_decode(Tensor(np.zeros((1, 6, 1, 1))), [(112, 112)], 1, 96, (64, 96))
    clipped = utils._clip_boxes_to_image(np.array([[-8., -8, 104, 104]]), 64, 96)
    np.testing.assert_array_equal(clipped, [[0, 0, 96, 64]])
    np.testing.assert_array_equal(clipped, boxes.data[0])


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["numpy", "cupy", "tensor"])
@pytest.mark.parametrize("detector_path", [False, True])
def test_proposal_device(lunar, gpu, monkeypatch, kind, detector_path):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    box = np.array([[10, 2, 14, 6]], dtype=np.float32)
    proposals = {"numpy": box, "cupy": gpu.asarray(box), "tensor": Tensor(box)}[kind]
    if detector_path:
        model = known_detector()
        monkeypatch.setattr(model.rpn, "forward", lambda features, shapes: [proposals] * 2)
        pool = model.roi_align.forward

        def check_device(features, boxes):
            # The detector uses the same proposals for pooling and decoding.
            assert all(backend.device_of(b) == features.device for b in boxes)
            return pool(features, boxes)

        monkeypatch.setattr(model.roi_align, "forward", check_device)
        detect(model)
    else:
        features = Tensor(gpu.asarray([[[[0., 1.]]]]), requires_grad=True)
        out, = RoIAlign((1, 1), 1 / 8)(features, [proposals])
        assert out.device == "gpu"
        # (12, 4) is exactly the center of the second feature cell.
        np.testing.assert_array_equal(out.data.get(), [[[[1.]]]])
        out.sum().backward()
        np.testing.assert_array_equal(features.grad.get(), [[[[0., 1.]]]])


LOSS_KEYS = {"loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"}


@pytest.mark.parametrize("boxes,labels", [
    ([[1, 1, 8, 8]], [0]), ([[1, 1, 8, 8]], [3]), ([[1, 1, 8, 8]], [1.5]),
    ([[1, 1, 8, 8]], [[1]]), ([[1, 1, 8, 8]], []), ([[1, 1, 8]], [1]),
    ([[1, 1, 9, 8]], [1]), ([[1, 1, 1, 8]], [1]), ([[1, 4, 3, 2]], [1]),
    ([[-1, 0, 4, 4]], [1]), ([[1, 1, np.inf, 8]], [1]), ([[1, np.nan, 4, 8]], [1]),
])
def test_bad_training_target(lunar, boxes, labels):
    with pytest.raises(ValueError):
        detector()(zoo.image(1, 3, 8, 8), targets=[dict(boxes=np.array(boxes), labels=np.array(labels))])


@pytest.mark.parametrize("shape,total,positive", [((32, 32), 256, 128), (None, 128, 32)])
def test_sampling_limits(lunar, shape, total, positive):
    target = dict(boxes=np.array([[0., 0, 10, 10]]), labels=np.array([2]))
    candidates = np.repeat([[0., 0, 9, 10], [12, 12, 14, 14]], 300, axis=0)

    def draw(seed):
        backend.set_seed(seed)
        idx, labels, _ = utils._match_proposals_targets(candidates, target, shape)
        assert len(idx) == len(np.unique(idx)) == total
        assert (idx < 300).sum() == positive
        np.testing.assert_array_equal(labels, (idx < 300) * (1 if shape else 2))
        return np.sort(idx)

    np.testing.assert_array_equal(draw(7), draw(7))
    assert not np.array_equal(draw(7), draw(8))


def test_training_iou_and_offsets(lunar):
    target = dict(boxes=np.array([[0., 0, 10, 10]]), labels=np.array([2]))
    boxes = np.array([[0., 0, w, 10] for w in [10, 7, 5, 3, 2]])
    idx, labels, _ = utils._match_proposals_targets(boxes, target, (10, 10))
    assert dict(zip(idx, labels, strict=True)) == {0: 1, 1: 1, 4: 0}
    idx, labels, _ = utils._match_proposals_targets(boxes, target)
    np.testing.assert_array_equal(labels, np.array([2, 2, 2, 0, 0])[idx])
    # Both best anchors overlap weakly. Outside anchors cannot win, even at higher IoU.
    candidates = np.array([[0., 2, 4, 10], [0, 2, 4, 10], [-1, 2, 8, 6], [9, 0, 10, 1]])
    target["boxes"] = TARGETS[:1]
    idx, labels, offsets = utils._match_proposals_targets(candidates, target, (10, 10))
    assert dict(zip(idx, labels, strict=True)) == {0: 1, 1: 1, 3: 0}
    np.testing.assert_allclose(offsets[labels > 0], np.tile(DELTAS[0], (2, 1)))
    idx, labels, offsets = utils._match_proposals_targets(candidates[[3]], target, (10, 10))
    np.testing.assert_array_equal(labels, [0])


@pytest.mark.parametrize("rpn", [True, False])
def test_sampled_losses_vs_torch(lunar, rpn):
    # Independent loop over exactly the sampled rows. Mixed branches of Smooth L1.
    target = dict(boxes=np.array([[0., 0, 10, 10], [10, 1, 18, 5]]), labels=np.array([2, 1]))
    boxes = np.repeat([[0., 0, 8, 10], [10, 1, 18, 6], [1, 12, 5, 14]], 180, axis=0)
    idx, labels, offsets = utils._match_proposals_targets(boxes, target, (20, 20) if rpn else None)
    expected = [[1/8, 0, np.log(10/8), 0], [0, -.1, 0, np.log(4/5)], [0]*4]
    np.testing.assert_allclose(offsets, np.array(expected)[idx // 180])
    n = len(idx)
    scores = Tensor(np.random.randn(n) if rpn else np.random.randn(n, 3), requires_grad=True)
    deltas = Tensor(np.random.randn(n, 4 if rpn else 12)*.2, requires_grad=True)
    cls, reg = utils._rcnn_loss(scores, deltas, labels, offsets)
    s = torch.tensor(scores.data, requires_grad=True)
    d = torch.tensor(deltas.data, requires_grad=True)
    ce = box = 0.
    for i, label in enumerate(labels):
        if rpn:
            ce = ce + F.binary_cross_entropy_with_logits(s[i], s.new_tensor(label))
        else:
            ce = ce + F.cross_entropy(s[i], torch.tensor(label))
        if label:
            pred = d[i] if rpn else d[i].view(3, 4)[label]
            box = box + F.smooth_l1_loss(pred, d.new_tensor(offsets[i]), beta=1/9, reduction="sum")
    np.testing.assert_allclose(cls.data, ce.item()/n, rtol=1e-10)
    np.testing.assert_allclose(reg.data, box.item()/n, rtol=1e-10)
    ((ce + box)/n).backward()
    (cls + reg).backward()
    for value, reference in [(scores, s), (deltas, d)]:
        np.testing.assert_allclose(value.grad, reference.grad.numpy(), atol=1e-12)


def test_rpn_training_layout(lunar):
    rpn = RegionProposalNetwork(1, (4, 8), (1,), feat_stride=8)
    scores = Tensor(np.array([[[[1., 2]], [[3., 4]]]]), requires_grad=True)
    deltas = Tensor(np.arange(16.).reshape(1, 8, 1, 2)/32, requires_grad=True)
    target = dict(boxes=np.array([[8., 0, 16, 8]]), labels=np.array([2]))
    with patch.object(rpn.head, "forward", return_value=(scores, deltas)):
        (props,), losses = rpn(zoo.image(1, 1, 1, 2), (8, 16), targets=[target])
    assert len(props) and (props <= [16, 8, 16, 8]).all()
    ref = F.binary_cross_entropy_with_logits(torch.tensor([1., 2., 3., 4.]), torch.tensor([0., 0., 0., 1.]))
    np.testing.assert_allclose(losses["loss_objectness"].data, ref.item(), rtol=1e-6)
    d = torch.tensor([9., 11., 13., 15.])/32
    reg = F.smooth_l1_loss(d, torch.zeros_like(d), beta=1/9, reduction="sum")/4
    np.testing.assert_allclose(losses["loss_rpn_box_reg"].data, reg.item(), rtol=1e-6)


def small_detector():
    backbone = ModuleList([Conv2D(8, kernel_size=3, strides=2, padding=1, activation="relu"),
                           Conv2D(12, kernel_size=3, strides=2, padding=1, activation="relu")])
    model = FasterRCNN(backbone, 12, 4, (4, 8), (1,), 4, (3, 3))
    model.head = FastRCNNHead(12, 4, 3, 3, hidden_dim=48)
    return model


@pytest.mark.parametrize("mode", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu),
                                  pytest.param("amp", marks=pytest.mark.gpu)])
def test_detector_gradients(lunar, request, monkeypatch, mode):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    if mode != "cpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    model = small_detector()
    images = zoo.image(2, 1, 16, 16)
    targets = [dict(boxes=Tensor(TARGETS), labels=Tensor([1, 2], dtype="int64")),
               dict(boxes=ANCHORS[:0], labels=np.empty(0, int))]
    lunar.set_mixed_precision(mode == "amp")
    with amp.autocast(enabled=mode == "amp"):
        losses = model(images, [(16, 16), (12, 14)], targets)
    assert set(losses) == LOSS_KEYS
    for value in losses.values():
        assert value.device == images.device and value.dtype == backend.DTYPE
        assert value.shape == () and np.isfinite(value.item())
    sum(losses.values()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and backend.xp.isfinite(p.grad).all(), name
        assert backend.xp.any(p.grad != 0), name


def test_head_gradient_stops_at_selection(lunar):
    model = small_detector()
    targets = [dict(boxes=TARGETS, labels=np.array([1, 2]))]
    losses = model(zoo.image(1, 1, 16, 16), targets=targets)
    (losses["loss_classifier"] + losses["loss_box_reg"]).backward()
    assert any(p.grad is not None and np.any(p.grad) for p in model.backbone.parameters())
    assert all(p.grad is None for p in model.rpn.parameters())


def test_sample_before_pooling(lunar):
    model = small_detector()
    targets = [dict(boxes=np.array([[0., 0, 8, 8]]), labels=np.array([3]))]
    props = np.repeat([[0., 0, 8, 8], [9, 9, 12, 12]], 150, axis=0)
    with patch.object(model.rpn, "forward", return_value=([props], {})), \
            patch.object(model.roi_align, "forward", wraps=model.roi_align.forward) as pool:
        model(zoo.image(1, 1, 16, 16), targets=targets)
    selected, = pool.call_args.args[1]
    assert selected.shape == (128, 4)
    assert (selected[:, 0] == 0).sum() == 32


def test_no_valid_anchors(lunar):
    rpn = RegionProposalNetwork(1, (32,), (1,))
    targets = [dict(boxes=TARGETS, labels=np.array([1, 2]))]
    _, losses = rpn(zoo.image(1, 1, 1, 1), (8, 8), targets=targets)
    assert all(loss.item() == 0 for loss in losses.values())
    sum(losses.values()).backward()
    for p in rpn.parameters():
        np.testing.assert_array_equal(p.grad, np.zeros_like(p.data))


def overfit_shapes(seed):
    samples = make_shapes_detection(9, 16, max_objects=1, shape_scale=(.32, .45),
                                    background="none", random_state=seed)
    x = Tensor(np.stack([s["image"] for s in samples]))
    targets = [dict(boxes=s["boxes"], labels=s["labels"] + 1) for s in samples]
    model = small_detector()
    model.rpn.post_nms_topk = 12
    optimizer = Adam(learning_rate=.003)
    for _ in range(160):
        model.zero_grad()
        losses = model(x, targets=targets)
        sum(losses.values()).backward()
        optimizer.step(model.parameters(with_layer=True))

    detections = zoo.predict(model, x)
    score, _ = MeanAveragePrecision(4).compute(
        [p["boxes"] for p in detections], [p["scores"] for p in detections],
        [p["labels"] for p in detections], [t["boxes"] for t in targets], [t["labels"] for t in targets])
    return score


@pytest.mark.slow
def test_detector_overfit_shapes(lunar):
    # Training mAP@0.5 rounded to 1.000 on data seeds 17, 18 and 19.
    assert overfit_shapes(17) >= .9


# F8.8-C: several images, crowded scenes and wrong sizes, which the tests above did not separate.
def test_rpn_losses_over_images(lunar):
    # Too few anchors to sample, so a batch loss is the mean over the rows of both images.
    rpn = RegionProposalNetwork(1, (4,), (1,), feat_stride=8)
    scores = np.random.randn(2, 1, 2, 3)
    deltas = np.random.randn(2, 4, 2, 3)
    shapes = [(16, 24), (16, 16)]
    targets = [dict(boxes=np.array([[2., 2, 6, 7]]), labels=np.array([1])),
               dict(boxes=np.array([[1., 9, 6, 14]]), labels=np.array([2]))]

    def losses(images):
        outputs = Tensor(scores[images]), Tensor(deltas[images])
        with patch.object(rpn.head, "forward", return_value=outputs):
            return rpn(zoo.image(len(images), 1, 2, 3), [shapes[i] for i in images],
                       targets=[targets[i] for i in images])[1]

    first, second, both = losses([0]), losses([1]), losses([0, 1])
    # All six anchors fit in the first image. The last column starts at x = 18, outside the second.
    # In each image one anchor is the best and the others do not touch the object.
    for key, value in both.items():
        np.testing.assert_allclose(value.data, (6*first[key].data + 4*second[key].data) / 10)
    # The second object belongs to row 1, column 0.
    logits = torch.from_numpy(scores[1, 0, :, :2].reshape(-1))
    expected = F.binary_cross_entropy_with_logits(logits, torch.tensor([0., 0, 1, 0], dtype=torch.double))
    np.testing.assert_allclose(second["loss_objectness"].data, expected.item())


def test_head_losses_over_images(lunar):
    model = small_detector()
    images = zoo.image(2, 1, 16, 16)
    props = [np.array([[1., 1, 8, 8], [10, 10, 15, 15]]), np.array([[0., 8, 6, 16], [8, 0, 14, 5], [9, 1, 13, 4]])]
    targets = [dict(boxes=np.array([[0., 0, 8, 8]]), labels=np.array([1])),
               dict(boxes=np.array([[0., 8, 7, 15]]), labels=np.array([3]))]

    def losses(rows):
        with patch.object(model.rpn, "forward", return_value=([props[i] for i in rows], {})):
            return model(Tensor(images.data[rows]), targets=[targets[i] for i in rows])

    # Ground truth joins the proposals: three regions in the first image, four in the second.
    first, second, both = losses([0]), losses([1]), losses([0, 1])
    assert set(both) == {"loss_classifier", "loss_box_reg"}
    for key, value in both.items():
        np.testing.assert_allclose(value.data, (3*first[key].data + 4*second[key].data) / 7)
    # Without objects every region is background, so only the classifier has a loss.
    targets[0] = dict(boxes=np.empty((0, 4)), labels=np.empty(0, int))
    empty = losses([0])
    assert empty["loss_classifier"].data > 0 and empty["loss_box_reg"].data == 0


@pytest.mark.parametrize("shape,total", [((32, 32), 256), (None, 128)])
def test_background_fills_the_sample(lunar, shape, total):
    target = dict(boxes=np.array([[0., 0, 10, 10]]), labels=np.array([2]))
    boxes = np.concatenate([np.repeat([[0., 0, 9, 10]], 3, axis=0), np.repeat([[12., 12, 14, 14]], 300, axis=0)])
    idx, labels, _ = utils._match_proposals_targets(boxes, target, shape)
    assert len(idx) == len(np.unique(idx)) == total
    np.testing.assert_array_equal(np.sort(idx[labels > 0]), [0, 1, 2])


def test_overlapping_objects(lunar):
    # IoU with the objects: (1, .36), (.36, 1), (.64, .5625), (.16, .444) and (.2, .125).
    target = dict(boxes=np.array([[0., 0, 10, 10], [0, 0, 6, 6]]), labels=np.array([1, 2]))
    boxes = np.array([[0., 0, 10, 10], [0, 0, 6, 6], [0, 0, 8, 8], [0, 0, 4, 4], [5, 0, 10, 4]])
    idx, labels, offsets = utils._match_proposals_targets(boxes, target)
    assert dict(zip(idx, labels, strict=True)) == {0: 1, 1: 2, 2: 1, 3: 0, 4: 0}
    np.testing.assert_allclose(offsets[idx == 1], np.zeros((1, 4)))
    np.testing.assert_allclose(offsets[idx == 2], [[1/8, 1/8, np.log(10/8), np.log(10/8)]])
    # Between the RPN thresholds only the best anchor of an object is positive, for every object.
    target["boxes"] = np.array([[0., 0, 10, 10], [10, 10, 20, 20]])
    boxes = np.array([[0., 0, 6, 10], [0, 0, 5, 10], [10, 10, 16, 20], [10, 10, 15, 20], [0, 12, 4, 16]])
    idx, labels, _ = utils._match_proposals_targets(boxes, target, (20, 20))
    assert dict(zip(idx, labels, strict=True)) == {0: 1, 2: 1, 4: 0}


def test_training_image_sizes(lunar):
    model = detector()
    targets = [dict(boxes=np.array([[1., 1, 6, 6]]), labels=np.array([1]))]
    # The object fits in the batch but not in the unpadded image.
    with pytest.raises(ValueError, match="inside"):
        model(zoo.image(1, 3, 8, 8), [(8, 5)], targets)
    for shapes in ([(9, 8)], [(8, 0)], [(8, 8)] * 2):
        with pytest.raises(ValueError, match="image sizes"):
            model(zoo.image(1, 3, 8, 8), shapes, targets)
    # Three classes with background: 3 is the first invalid label.
    targets[0]["labels"] = np.array([3])
    with pytest.raises(ValueError, match="foreground labels"):
        model(zoo.image(1, 3, 8, 8), targets=targets)
