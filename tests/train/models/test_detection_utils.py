"""Geometry and assignment oracles for the detector."""
from fractions import Fraction

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader import DataLoader
from lunarlearn.train.models.detection.utils import (
    box_iou_xyxy, build_targets_per_scale, nms_xyxy, wh_iou, yolo_decode,
)


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def xp(lunar, request):
    if request.param == "gpu":
        backend.use_gpu(warmup=False)
    return backend.xp


def host(x):
    assert isinstance(x, backend.xp.ndarray)
    return backend.to_device(x, "cpu")


def test_fractional_iou(xp):
    a = xp.array([[0, 0, 4, 4], [1, 1, 1, 2]])
    b = xp.array([[2, 1, 6, 5], [1, 1, 3, 3], [4, 0, 6, 2], [6, 1, 7, 2], [1, 1, 1, 2]])
    expected = [float(Fraction(6, 26)), float(Fraction(4, 16)), 0, 0, 0]
    np.testing.assert_allclose(host(box_iou_xyxy(a, b)), [expected, [0] * 5])
    assert box_iou_xyxy(a[:0], b).shape == (0, 5)
    anchors = xp.array([[2, 6], [2, 2], [0, 3]])
    np.testing.assert_allclose(host(wh_iou(xp.array([4, 4]), anchors)), [8/20, 4/16, 0])
    np.testing.assert_array_equal(host(wh_iou(xp.array([0, 3]), anchors)), [0]*3)


@pytest.mark.parametrize("operation", ["box", "wh", "nms", "targets"])
def test_nan(xp, operation):
    bad = xp.array([[0, 0, np.nan, 2]])
    with pytest.raises(ValueError):
        if operation == "box":
            box_iou_xyxy(xp.ones((1, 4)), bad)
        elif operation == "wh":
            wh_iou(bad[0, 2:], xp.ones((1, 2)))
        elif operation == "nms":
            nms_xyxy(bad, xp.ones(1), 0.5)
        else:
            build_targets_per_scale([xp.array([[0, 2, 2, np.nan, 3]])], [xp.ones((1, 2))], [4], 1, (8, 8))


def reference_nms(boxes, scores, threshold):
    def overlap(a, b):
        dx, dy = [max(0, min(a[k+2], b[k+2]) - max(a[k], b[k])) for k in (0, 1)]
        union = sum((x[2]-x[0]) * (x[3]-x[1]) for x in (a, b)) - dx*dy
        return dx*dy / (union + 1e-7)

    keep = []
    for i in sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True):
        if all(overlap(boxes[i], boxes[j]) <= threshold for j in keep):
            keep.append(i)
    return keep


def test_nms_order_and_threshold(xp):
    boxes = xp.array([[0., 0, 4, 4], [0, 0, 2, 4], [0, 0, 4, 4]])
    scores = xp.ones(3)
    for n, expected in enumerate([[], [0], [1, 0], [2, 1]]):
        result = host(nms_xyxy(boxes[:n], scores[:n], 8 / (16 + 1e-7)))
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, expected)


def test_random_nms(xp):
    rng = np.random.default_rng(42)
    for _ in range(200):
        n = rng.integers(3, 23)
        boxes = rng.integers(0, 10, (n, 4)).astype(float)
        boxes[:, 2:] += boxes[:, :2] + 1
        scores = rng.integers(0, 4, n).astype(float)
        threshold = rng.uniform(.1, .7)
        expected = reference_nms(boxes.tolist(), scores.tolist(), threshold)
        np.testing.assert_array_equal(host(nms_xyxy(xp.asarray(boxes), xp.asarray(scores), threshold)), expected)


def test_targets_and_decode(xp):
    anchors = [xp.array([[2, 2], [4, 2]]), xp.array([[8, 6]])]
    gt = xp.array([[1, 6, 3, 4, 2], [0, 8, 4, 8, 6], [1, 0, 0, 2, 2],
                   [0, 16, 0, 2, 2], [0, 1, 1, 0, 1]])
    fine, coarse = build_targets_per_scale([gt, xp.empty((0, 5)), None], anchors, [4, 8], 2, (8, 16))
    expected = np.zeros((3, 2, 2, 4, 7))
    expected[0, 1, 0, 1] = [1, 4, 2, 8, 4, 0, 1]
    expected[0, 0, 0, 0] = [1, 0, 0, 1, 1, 0, 1]
    np.testing.assert_array_equal(host(fine.data), expected)
    large = np.zeros((3, 1, 1, 2, 7))
    large[0, 0, 0, 1] = [1, 4, 1, 12, 7, 1, 0]
    np.testing.assert_array_equal(host(coarse.data), large)

    raw = xp.zeros((1, 14, 2, 4))
    raw[0, 7:, 0, 1] = xp.log(xp.array([1., 3, 1, 1, 3, 1/3, 1]))
    raw[0, 2:4, 1, 3] = xp.log(xp.array([4., 3]))
    boxes, obj, cls = yolo_decode(Tensor(raw), anchors[0], 2, 4, (8, 16))
    np.testing.assert_allclose(host(boxes.data)[0, 9], expected[0, 1, 0, 1, 1:5])
    np.testing.assert_allclose(host(boxes.data)[0, 7], [10, 3, 16, 8])
    np.testing.assert_allclose(host(obj.data)[0, 9], .75)
    np.testing.assert_allclose(host(cls.data)[0, 9], [.25, .5])


def test_last_box_replaces_class(xp):
    gt = xp.array([[1, 1, 1, 2, 2], [0, 2, 2, 2, 2]])
    target, = build_targets_per_scale([gt], [xp.array([[2, 2]])], [4], 2, (4, 4))
    np.testing.assert_array_equal(host(target.data).ravel(), [1, 1, 1, 3, 3, 1, 0])


@pytest.mark.parametrize("operation", ["first boxes", "size anchors", "target anchors"])
def test_nan_in_other_argument(xp, operation):
    bad = xp.array([[0, 0, np.nan, 2]])
    with pytest.raises(ValueError, match="NaN"):
        if operation == "first boxes":
            box_iou_xyxy(bad, xp.ones((1, 4)))
        elif operation == "size anchors":
            wh_iou(xp.ones(2), bad[:, 2:])
        else:
            build_targets_per_scale([xp.array([[0, 2, 2, 3, 3]])], [bad[:, 2:]], [4], 1, (8, 8))


@pytest.mark.parametrize("row", [
    [0, 9, 1, 2, 2], [0, 1, 9, 2, 2],    # The 10x10 image leaves a strip outside the 2x2 grid.
    [0, -1, 1, 2, 2], [0, 1, -1, 2, 2],  # int(-1 / 4) is 0, so truncation alone would accept these.
    [0, 1, 1, 2, 0], [0, 1, 1, 2, -1],
])
def test_ignored_boxes(xp, row):
    target, = build_targets_per_scale([xp.array([row])], [xp.array([[2, 2]])], [4], 2, (10, 10))
    assert target.shape == (1, 1, 2, 2, 7)
    assert not host(target.data).any()


@pytest.mark.parametrize("label", [-1, 2])
def test_unknown_class_keeps_the_box(xp, label):
    target, = build_targets_per_scale([xp.array([[label, 2, 2, 2, 2]])], [xp.array([[2, 2]])], [4], 2, (4, 4))
    np.testing.assert_array_equal(host(target.data).ravel(), [1, 1, 1, 3, 3, 0, 0])


def test_first_anchor_wins_equal_iou(xp):
    # Both anchors have IoU 2/4 with the 2x2 box. Equal unions keep the tie exact despite eps.
    anchors = [xp.array([[1, 2]]), xp.array([[2, 1]])]
    fine, coarse = build_targets_per_scale([xp.array([[0, 2, 2, 2, 2]])], anchors, [4, 8], 1, (8, 8))
    assert host(fine.data)[..., 0].sum() == 1
    assert not host(coarse.data).any()


def test_corners_in_double_precision(xp):
    gt = xp.array([[0, 2.1, 1.7, 1.3, .9]], dtype="float32")
    target, = build_targets_per_scale([gt], [xp.array([[2, 2]])], [4], 1, (4, 4))
    _, cx, cy, w, h = host(gt)[0].tolist()
    np.testing.assert_array_equal(host(target.data).ravel()[1:5], [cx - w/2, cy - h/2, cx + w/2, cy + h/2])


def test_decoded_box_is_clipped_to_image(xp):
    # A 40x40 box around (6, 2) reaches past every edge of the 4x8 image.
    raw = np.zeros((1, 6, 1, 2))
    raw[0, 2:4] = np.log(20)
    boxes, _, _ = yolo_decode(Tensor(raw), [(2, 2)], 1, 4, (4, 8))
    np.testing.assert_array_equal(host(boxes.data)[0], [[0, 0, 8, 4]] * 2)


@pytest.mark.gpu
def test_input_device_wins_over_backend(lunar, gpu):
    backend.use_gpu(warmup=False)
    xp = backend.xp
    boxes, anchors = xp.array([[0., 0, 2, 2]]), [xp.array([[2., 2]])]
    gt, raw = xp.array([[0., 2, 2, 2, 2]]), Tensor(np.zeros((1, 6, 1, 1)))
    backend.use_cpu()
    assert isinstance(nms_xyxy(boxes, xp.ones(1), .5), xp.ndarray)
    assert build_targets_per_scale([gt], anchors, [4], 1, (4, 4))[0].device == "gpu"
    assert yolo_decode(raw, [(2, 2)], 1, 4, (4, 4))[0].device == "gpu"


@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.xfail(strict=True, reason="K-963")
def test_loader_targets(xp, equal):
    boxes = xp.array([[0., 2, 2, 2, 2], [1, 6, 6, 4, 4]])
    rows = [boxes[:1], boxes[1:]] if equal else [boxes[:1], boxes[:0], boxes]
    dataset = [(np.zeros((1, 8, 8)), host(row)) for row in rows]
    _, batch = next(iter(DataLoader(dataset, batch_size=len(rows), shuffle=False)))
    if equal:
        assert isinstance(batch, Tensor) and batch.shape == (2, 1, 5)
    else:
        assert isinstance(batch, list) and all(isinstance(row, Tensor) for row in batch)
    settings = [xp.array([[2, 2]]), xp.array([[4, 4]])], [4, 8], 2, (8, 8)
    expected = build_targets_per_scale(rows, *settings)
    for result, ref in zip(build_targets_per_scale(batch, *settings), expected, strict=True):
        np.testing.assert_array_equal(host(result.data), host(ref.data))


@pytest.mark.xfail(strict=True, reason="K-965")
def test_nan_scores(xp):
    boxes = xp.array([[0., 0, 4, 4], [0, 0, 4, 4], [5, 5, 6, 6]])
    with pytest.raises(ValueError, match="NaN"):
        nms_xyxy(boxes, xp.array([.9, np.nan, .8]), .5)


def test_infinite_scores(xp):
    boxes = xp.array([[0., 0, 4, 4], [0, 0, 4, 4], [5, 5, 6, 6]])
    np.testing.assert_array_equal(host(nms_xyxy(boxes, xp.array([.9, np.inf, -np.inf]), .5)), [1, 2])


@pytest.mark.xfail(strict=True, reason="K-962")
def test_decode_size_limit(xp):
    raw = xp.zeros((1, 6, 1, 1))
    raw[:, 2:4] = xp.log(xp.array([60., 70.])).reshape(1, 2, 1, 1)
    boxes, *_ = yolo_decode(Tensor(raw), [(2, 2)], 1, 128, (128, 128))
    np.testing.assert_allclose(host(boxes.data)[0, 0], [4, 1.5, 124, 126.5])
