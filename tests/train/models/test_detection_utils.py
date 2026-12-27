"""Geometry and assignment oracles for the detector."""
from fractions import Fraction

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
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
@pytest.mark.xfail(strict=True, reason="K-956")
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


def test_random_nms(xp, request):
    if xp is np:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason="K-957"))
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


@pytest.mark.xfail(strict=True, reason="K-958")
def test_last_box_replaces_class(xp):
    gt = xp.array([[1, 1, 1, 2, 2], [0, 2, 2, 2, 2]])
    target, = build_targets_per_scale([gt], [xp.array([[2, 2]])], [4], 2, (4, 4))
    np.testing.assert_array_equal(host(target.data).ravel(), [1, 1, 1, 3, 3, 1, 0])
