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
