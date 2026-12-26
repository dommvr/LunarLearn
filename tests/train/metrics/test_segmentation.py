"""Mask scores against sklearn and hand-computed detection examples."""

import numpy as np
import pytest
from sklearn import metrics as sk


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(lunar, request):
    from lunarlearn.core.backend import backend

    if request.param == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    return backend


@pytest.mark.parametrize("name,score", [("IoU", sk.jaccard_score), ("DiceCoefficient", sk.f1_score)])
@pytest.mark.parametrize("case", [
    "logits", pytest.param("absent"),
    "multilabel", "binary", "empty",
])
def test_masks(lunar, device, name, score, case):
    from lunarlearn.train import metrics

    pred = np.array([[[0, 1, 2], [1, 1, 0]], [[0, 2, 1], [1, 0, 0]]])
    target = np.array([[[0, 0, 2], [1, 2, 0]], [[1, 2, 2], [1, 0, 0]]])
    if case in ("logits", "absent"):
        width = 3 if case == "logits" else 4
        scores = np.eye(width)[pred].transpose(0, 3, 1, 2)
        y, p = target.ravel(), pred.ravel()
        labels = np.arange(width)
    elif case == "multilabel":
        pred = np.stack([pred == 0, pred != 1], axis=1)
        target = np.stack([target == 0, target != 1], axis=1)
        scores = np.where(pred, 0.9, 0.6)
        y, p = (a.transpose(0, 2, 3, 1).reshape(-1, 2) for a in (target, pred))
        labels = None
    else:
        pred, target = pred == 1, target == 1
        if case == "empty":
            pred.fill(False)
            target.fill(False)
        scores = np.where(pred, 0.9, 0.6)
        y, p = target.ravel(), pred.ravel()
        labels = [1]

    metric = getattr(metrics, name)(threshold=0.7, eps=1e-14)
    result = metric(lunar.Tensor(scores), lunar.Tensor(target, dtype=int))
    expected = [score(y, p, labels=labels, average=a, zero_division=0)
                for a in ("micro", "macro", "weighted", None)]
    np.testing.assert_allclose(result[:3], expected[:3], atol=1e-12)
    np.testing.assert_allclose(device.to_device(result[3], "cpu"), expected[3], atol=1e-12)


@pytest.mark.parametrize("name", ["IoU", "DiceCoefficient"])
@pytest.mark.xfail(strict=True, reason="K-916")
def test_pixel_rows(name):
    from lunarlearn.train import metrics

    # The last column still counts towards macro even when class 3 is absent.
    rows = np.eye(4)[[0, 2, 1, 0, 1, 2]]
    labels = np.array([0, 1, 1, 0, 0, 2])
    flat = getattr(metrics, name)()
    maps = getattr(metrics, name)()
    flat.update(rows, labels)
    maps.update(rows.T.reshape(1, 4, 2, 3), labels.reshape(1, 2, 3))
    for actual, expected in zip(flat.value(), maps.value(), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", ["IoU", "DiceCoefficient"])
def test_pixel_row_length(name):
    from lunarlearn.train import metrics

    with pytest.raises(ValueError):
        getattr(metrics, name)().update(np.eye(3), np.array([0]))


@pytest.mark.parametrize("name", ["IoU", "DiceCoefficient"])
def test_mask_arrays(device, name):
    # K-622 also hides the CuPy result vector on GPU (K-623).
    from lunarlearn.train import metrics

    masks = device.xp.asarray([[[1, 0], [1, 0]]], dtype=int)
    result = getattr(metrics, name)()(masks, masks)
    np.testing.assert_allclose(result[:3], [1, 1, 1])
    assert isinstance(result[3], np.ndarray)
    np.testing.assert_allclose(result[3], [1])


@pytest.mark.parametrize("empty", [False, True])
def test_box_iou(lunar, device, empty):
    from lunarlearn.train.metrics import BoxIoU

    a = np.array([[0, 0, 2, 2], [3, 3, 5, 5]])
    b = [[1, 1, 3, 3], [0, 0, 2, 2], [3, 3, 4, 5]]
    if empty:
        a = a[:0]
    # One square unit in a union of seven, identical, disjoint and nested boxes.
    expected = np.array([[1 / 7, 1, 0], [0, 0, 0.5]])[:len(a)]
    result = BoxIoU(eps=1e-14)(lunar.Tensor(a), lunar.Tensor(b))
    np.testing.assert_allclose(device.to_device(result, "cpu"), expected, rtol=1e-6)


@pytest.mark.parametrize("threshold,ap", [(0.5, 2 / 3), (0.75, 1 / 4)])
@pytest.mark.parametrize("stream", [False, True])
def test_map(lunar, threshold, ap, stream):
    from lunarlearn.train.metrics import MeanAveragePrecision

    box = [0, 0, 5, 4]
    miss = [6, 6, 9, 9]
    partial = [0, 0, 3, 4]  # IoU = 0.6
    inputs = (
        [lunar.Tensor([box, miss, box]), lunar.Tensor([partial])],
        [lunar.Tensor([0.8, 0.9, 0.6]), lunar.Tensor([0.7])],
        [lunar.Tensor([0, 0, 0], dtype=int), lunar.Tensor([0], dtype=int)],
        [lunar.Tensor([box, miss]), lunar.Tensor([box])],
        [lunar.Tensor([0, 1], dtype=int), lunar.Tensor([0], dtype=int)],
    )
    # Ranked FP, TP, TP, duplicate FP. The envelope raises 1/2 to 2/3.
    # At .75 only rank two hits, covering half the recall at precision 1/2.
    # Class 1 has no predictions and class 2 has no GT (excluded).
    metric = MeanAveragePrecision(3, iou_threshold=threshold, eps=1e-12)
    if stream:
        for i in range(2):
            metric.update(*(items[i:i + 1] for items in inputs))
            if i == 0:
                assert metric.value()[0] == pytest.approx(0.25)
        result = metric.value()
        metric.reset()
        assert metric.value()[0] == 0
    else:
        result = metric(*inputs)
        assert metric.value()[0] == 0
    assert result[0] == pytest.approx(ap / 2)
    np.testing.assert_allclose(result[1], [ap, 0, 0])


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["IoU", "DiceCoefficient"])
def test_mask_vector_on_cpu(lunar, gpu, name):
    from lunarlearn.core.backend import backend
    from lunarlearn.train import metrics

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    mask = lunar.Tensor([[[1, 0]]])
    assert isinstance(getattr(metrics, name)()(mask, mask)[3], np.ndarray)


@pytest.mark.parametrize("name,score", [("IoU", sk.jaccard_score), ("DiceCoefficient", sk.f1_score)])
def test_mask_batches(lunar, name, score):
    from lunarlearn.train import metrics

    pred = np.array([[[1, 0, 0]], [[0, 0, 0]]])
    target = np.array([[[1, 0, 0]], [[1, 1, 1]]])
    metric = getattr(metrics, name)()
    for i in range(2):
        metric.update(lunar.Tensor(pred[i:i + 1]), lunar.Tensor(target[i:i + 1]))
    expected = score(target.ravel(), pred.ravel())
    np.testing.assert_allclose(metric.value()[:3], [expected] * 3)
    np.testing.assert_allclose(metric.value()[3], [expected])


def test_box_arrays(device):
    from lunarlearn.train.metrics import BoxIoU

    boxes = device.xp.asarray([[0, 0, 2, 2]], dtype=device.DTYPE)
    result = BoxIoU()(boxes, boxes)
    np.testing.assert_allclose(device.to_device(result, "cpu"), [[1]])


# Review F4.6N-C: the docstring thresholds float targets at 0.5, not at the prediction threshold.
@pytest.mark.parametrize("name,score", [("IoU", sk.jaccard_score), ("DiceCoefficient", sk.f1_score)])
@pytest.mark.parametrize("multilabel", [False, True])
def test_soft_mask_targets(lunar, device, name, score, multilabel):
    from lunarlearn.train import metrics

    rng = np.random.default_rng(3)
    shape = (3, 2, 4, 5) if multilabel else (3, 4, 5)
    pred = rng.choice([0.2, 0.6, 0.8], shape)
    target = rng.choice([0.3, 0.6, 0.9], shape)
    result = getattr(metrics, name)(threshold=0.7)(lunar.Tensor(pred), lunar.Tensor(target))
    if multilabel:
        y, p = ((a.transpose(0, 2, 3, 1).reshape(-1, 2)) for a in (target > 0.5, pred > 0.7))
        labels = None
    else:
        y, p = (target > 0.5).ravel(), (pred > 0.7).ravel()
        labels = [1]
    expected = [score(y, p, labels=labels, average=a, zero_division=0)
                for a in ("micro", "macro", "weighted", None)]
    np.testing.assert_allclose(result[:3], expected[:3], atol=1e-12)
    np.testing.assert_allclose(result[3], expected[3], atol=1e-12)


def _detection_inputs(lunar, device, images, kind="tensor"):
    inputs = []
    for field, values in enumerate(zip(*images, strict=True)):
        boxes = field in (0, 3)
        dtype = int if field in (2, 4) else device.DTYPE
        batch = []
        for value in values:
            array = device.xp.asarray(value, dtype=dtype)
            if boxes:
                array = array.reshape(-1, 4)
            if kind == "tensor" or (kind == "boxes" and not boxes):
                array = lunar.Tensor(array, dtype=dtype)
            batch.append(array)
        inputs.append(batch)
    return inputs


# On GPU, K-625 also hides K-626 for array inputs.
@pytest.mark.parametrize("device,kind", [
    pytest.param("cpu", "boxes"),
    pytest.param("cpu", "arrays"),
    pytest.param("cpu", "tensor"),
    pytest.param("gpu", "boxes", marks=[pytest.mark.gpu]),
    pytest.param("gpu", "arrays", marks=[pytest.mark.gpu]),
    pytest.param("gpu", "tensor", marks=[pytest.mark.gpu]),
], indirect=["device"])
@pytest.mark.parametrize("stream", [False, True])
def test_map_inputs(lunar, device, kind, stream):
    from lunarlearn.train.metrics import MeanAveragePrecision

    box, miss = [0, 0, 5, 4], [6, 6, 9, 9]
    images = [
        ([box, miss, box], [0.8, 0.9, 0.6], [0, 0, 0], [box, miss], [0, 1]),
        ([], [], [], [], []),
        ([[0, 0, 3, 4]], [0.7], [0], [box], [0]),
    ]
    inputs = _detection_inputs(lunar, device, images, kind)
    for threshold, ap in [(0.5, 2 / 3), (0.75, 1 / 4)]:
        metric = MeanAveragePrecision(3, threshold)
        if stream:
            for image in zip(*inputs, strict=True):
                metric.update(*([item] for item in image))
            score, vector = metric.value()
        else:
            score, vector = metric.compute(*inputs)
        assert score == pytest.approx(ap / 2)
        assert isinstance(vector, np.ndarray)
        np.testing.assert_allclose(vector, [ap, 0, 0])


@pytest.mark.gpu
def test_map_numpy_with_active_gpu(lunar, gpu):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import MeanAveragePrecision

    backend.use_gpu(warmup=False)
    metric = MeanAveragePrecision(1)
    box = np.array([[0, 0, 4, 4]], dtype=np.float32)
    label = np.array([0])
    inputs = ([box], [np.ones(1, dtype=np.float32)], [label], [box], [label])
    result = metric.compute(*inputs)
    metric.update(*inputs)
    for score, vector in (result, metric.value()):
        assert score == pytest.approx(1.0)
        assert isinstance(vector, np.ndarray)
        np.testing.assert_allclose(vector, [1.0])


@pytest.mark.gpu
def test_map_uses_input_device(lunar, gpu):
    from lunarlearn.train.metrics import MeanAveragePrecision

    # K-625 also hides K-626 when the result reaches NumPy.
    # Keep the active backend on CPU while evaluating CuPy data.
    box = gpu.asarray([[0, 0, 4, 4]], dtype=gpu.float32)
    label = gpu.asarray([0])
    score, vector = MeanAveragePrecision(1).compute(
        [box], [gpu.ones(1, dtype=gpu.float32)], [label], [box], [label]
    )
    assert score == pytest.approx(1)
    np.testing.assert_allclose(vector, [1])


@pytest.mark.parametrize("state", ["initial", "compute", "updated", "reset"])
@pytest.mark.parametrize("device", [
    pytest.param("cpu"),
    pytest.param("gpu", marks=[pytest.mark.gpu]),
], indirect=True)
def test_map_vector_on_cpu(lunar, device, state):
    from lunarlearn.train.metrics import MeanAveragePrecision

    metric = MeanAveragePrecision(2)
    box = [0, 0, 4, 4]
    inputs = _detection_inputs(lunar, device, [([box], [1], [0], [box], [0])])
    if state == "compute":
        _, vector = metric.compute(*inputs)
    else:
        if state != "initial":
            metric.update(*inputs)
        if state == "reset":
            metric.reset()
        _, vector = metric.value()
    assert isinstance(vector, np.ndarray)
    np.testing.assert_allclose(vector, [int(state in ("compute", "updated")), 0])


def test_box_iou_exact(lunar, device):
    from lunarlearn.train.metrics import BoxIoU

    pred = lunar.Tensor([[0, 0, 2, 4], [0, 0, 0, 0]])
    gt = lunar.Tensor([[0, 0, 4, 4], [0, 0, 0, 0]])
    with np.errstate(divide="raise", invalid="raise"):
        result = BoxIoU(eps=0.1)(pred, gt)
    np.testing.assert_allclose(device.to_device(result, "cpu"), [[0.5, 0], [0, 0]], atol=1e-15, rtol=0)


@pytest.mark.parametrize("device", [
    pytest.param("cpu"),
    pytest.param("gpu", marks=[pytest.mark.gpu]),
], indirect=True)
def test_map_inclusive_threshold(lunar, device):
    from lunarlearn.train.metrics import MeanAveragePrecision

    image = ([[0, 0, 2, 4]], [1], [0], [[0, 0, 4, 4]], [0])
    score, _ = MeanAveragePrecision(1, 0.5).compute(*_detection_inputs(lunar, device, [image]))
    assert score == pytest.approx(1)


def test_map_voc_duplicate(lunar, device):
    from lunarlearn.train.metrics import MeanAveragePrecision

    left, right = [0, 0, 10, 4], [2, 0, 12, 4]
    # The second prediction has IoU 9/11 with both boxes. VOC keeps the
    # first (already claimed) match, so recall stays at 1/2.
    image = ([left, [1, 0, 11, 4]], [1, 0.8], [0, 0], [left, right], [0, 0])
    score, _ = MeanAveragePrecision(1).compute(*_detection_inputs(lunar, device, [image]))
    assert score == pytest.approx(0.5)


def _voc_reference(images, classes, threshold):
    # For integer coordinates, sets of unit cells give exact areas.
    def cells(box):
        x1, y1, x2, y2 = box
        return {(x, y) for x in range(x1, x2) for y in range(y1, y2)}

    ap = np.zeros(classes)
    present = 0
    for cls in range(classes):
        truth, ranked = {}, []
        for i, (boxes, scores, labels, gt, targets) in enumerate(images):
            for j, (box, label) in enumerate(zip(gt, targets, strict=True)):
                if label == cls:
                    truth[i, j] = cells(box)
            for box, score, label in zip(boxes, scores, labels, strict=True):
                if label == cls:
                    ranked.append((score, i, cells(box)))
        if not truth:
            continue
        present += 1
        used, precisions = set(), []
        for rank, (_, i, pred) in enumerate(sorted(ranked, key=lambda p: -p[0]), 1):
            overlaps = {key: len(pred & gt) / len(pred | gt)
                        for key, gt in truth.items() if key[0] == i}
            if overlaps:
                best = max(overlaps, key=overlaps.get)
                if overlaps[best] >= threshold and best not in used:
                    used.add(best)
                    precisions.append(len(used) / rank)
        # Each TP adds 1/G recall at the highest precision from this TP onward.
        ap[cls] = sum(max(precisions[k:]) for k in range(len(precisions))) / len(truth)
    return ap.sum() / present if present else 0.0, ap


@pytest.mark.parametrize("device", [
    pytest.param("cpu"),
    pytest.param("gpu", marks=[pytest.mark.gpu]),
], indirect=True)
def test_map_random_voc(lunar, device):
    from lunarlearn.train.metrics import MeanAveragePrecision

    rng = np.random.default_rng(625)

    def box():
        x, y = rng.integers(0, 4, 2)
        w, h = rng.integers(1, 6, 2)
        return [x, y, x + w, y + h]

    for case in range(60):
        classes = int(rng.integers(1, 4))
        threshold = (0.3, 0.5, 0.75)[case % 3]
        images = []
        for _ in range(rng.integers(1, 4)):
            gt = [box() for _ in range(rng.integers(1, 4))]
            targets = rng.integers(classes, size=len(gt))
            boxes = [box(), *gt]
            # Vary one edge to include partial matches and exact thresholds.
            boxes[1] = gt[0].copy()
            boxes[1][2] += rng.integers(0, 4)
            scores = rng.integers(1, 3, size=len(boxes))
            images.append((boxes, scores, [rng.integers(classes), *targets], gt, targets))
        expected, ap = _voc_reference(images, classes, threshold)
        metric = MeanAveragePrecision(classes, threshold)
        score, vector = metric.compute(*_detection_inputs(lunar, device, images))
        assert score == pytest.approx(expected), case
        np.testing.assert_allclose(device.to_device(vector, "cpu"), ap, rtol=1e-6)


@pytest.mark.parametrize("method", ["update", "value"])
def test_box_matrix_only(lunar, method):
    from lunarlearn.train.metrics import BoxIoU

    metric = BoxIoU()
    a = np.array([[0, 0, 1, 1]])
    b = np.array([[0, 0, 2, 2], [1, 1, 2, 2]])
    for score in (metric.compute, metric):
        np.testing.assert_array_equal(score(a, b), [[0.25, 0.]])
    with pytest.raises(TypeError, match="compute.*MeanAveragePrecision"):
        getattr(metric, method)(*((a, b) if method == "update" else ()))
