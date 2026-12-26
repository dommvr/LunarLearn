"""ConfusionMatrix against sklearn.metrics.confusion_matrix: rows are true classes."""

import numpy as np
import pytest
from sklearn import metrics as sk

from tests.train.metrics.test_classification import BINARY, CASES, LABELS, MULTI, PROBS, SCORES, THRESHOLD, _decide

_SINGLE = [name for name in CASES if name != "multilabel"]
_NORMALIZE = [None, "true", "pred", "all"]


def _build(**kwargs):
    from lunarlearn.train.metrics import ConfusionMatrix

    return ConfusionMatrix(**kwargs)


def _check(actual, target, labels, n_classes, normalize=None):
    # sklearn warns and gives 0 for an empty row or column, or does so silently.
    expected = sk.confusion_matrix(target, labels, labels=np.arange(n_classes), normalize=normalize)
    assert type(actual) is np.ndarray
    assert actual.dtype == (np.int64 if normalize is None else np.float64)
    assert actual.shape == (n_classes, n_classes)
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("normalize", _NORMALIZE)
@pytest.mark.parametrize("case", _SINGLE)
def test_matches_sklearn(lunar, request, case, normalize, device):
    if device == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")
    pred, target = CASES[case]
    n_classes = 2 if case in ("binary", "column") else 4
    dtype = "float32" if device == "gpu" and pred.dtype.kind == "f" else pred.dtype
    inputs = lunar.Tensor(pred, dtype=dtype), lunar.Tensor(target, dtype=target.dtype)
    metric = _build(normalize=normalize, threshold=THRESHOLD)
    for actual in (metric.compute(*inputs), metric(*inputs), metric.update(*inputs), metric.value()):
        _check(actual, target, _decide(pred, target), n_classes, normalize)
    np.testing.assert_array_equal(inputs[1].numpy(), target)


@pytest.mark.parametrize("dtype", ["uint8", "int8", "int32", "float64"])
def test_index_does_not_overflow_the_label_dtype(lunar, dtype):
    # The largest cell has the index 100 * 101 - 1, too large for 8 bits.
    target, labels = np.array([99, 99, 3]), np.array([99, 98, 100])
    matrix = _build()(labels.astype("uint8"), target.astype(dtype))
    _check(matrix, target, labels, 101)


def test_rows_are_true_classes(lunar):
    # One sample of class 0 was called 2, two of class 1 were called 0.
    np.testing.assert_array_equal(
        _build()(np.array([2, 0, 0]), np.array([0, 1, 1])), [[0, 0, 1], [2, 0, 0], [0, 0, 0]]
    )


@pytest.mark.parametrize("normalize", _NORMALIZE)
def test_batches_with_more_classes(lunar, normalize):
    rng = np.random.default_rng(0)
    parts = [(rng.integers(0, c, n), rng.integers(0, c, n)) for c, n in ((2, 9), (5, 40), (3, 7))]
    metric = _build(normalize=normalize)
    for pred, target in parts:
        metric.update(pred, target)
    pred, target = (np.concatenate(values) for values in zip(*parts, strict=True))
    _check(metric.value(), target, pred, 5, normalize)
    metric.reset()
    metric.update(*parts[0])
    _check(metric.value(), parts[0][1], parts[0][0], 2, normalize)


def test_batch_results_do_not_change_later(lunar):
    metric = _build(n_classes=3)
    first = metric.update(np.array([0, 1]), np.array([0, 1]))
    value = metric.value()
    first[...] = value[...] = -1  # the user may write to a result
    metric.update(np.array([2]), np.array([1]))
    np.testing.assert_array_equal(metric.value(), [[1, 0, 0], [0, 1, 1], [0, 0, 0]])


def test_n_classes_sets_the_shape(lunar):
    metric = _build(n_classes=6)
    np.testing.assert_array_equal(metric.value(), np.zeros((6, 6)))
    _check(metric(SCORES, LABELS), LABELS, SCORES.argmax(axis=1), 6)
    _check(metric(BINARY, MULTI[:, 0]), MULTI[:, 0], BINARY > 0.5, 6)
    assert _build().value().shape == (0, 0)


@pytest.mark.parametrize("pred,target", [([0, 3], [0, 1]), ([0, 1], [3, 1]), ([[0.0, 0, 0, 1]], [0])])
def test_label_outside_n_classes(lunar, pred, target):
    with pytest.raises(ValueError, match="3"):
        _build(n_classes=3)(np.array(pred), np.array(target))


@pytest.mark.parametrize("n_classes", [None, 3])
@pytest.mark.parametrize("pred,target", [([0, -1], [0, 1]), ([0, 1], [-1, 1])])
def test_negative_label(lunar, pred, target, n_classes):
    with pytest.raises(ValueError, match="-1"):
        _build(n_classes=n_classes)(np.array(pred), np.array(target))


def test_multilabel_is_rejected(lunar):
    with pytest.raises(ValueError, match="multilabel"):
        _build()(PROBS, MULTI)


@pytest.mark.parametrize("kwargs", [
    {"n_classes": 0}, {"n_classes": 2.5}, {"n_classes": True}, {"normalize": "rows"}, {"normalize": True},
])
def test_wrong_arguments(lunar, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _build(**kwargs)


@pytest.mark.parametrize("average", [None, "macro"])
def test_trainer_rejects_a_matrix(lunar, average):
    # Trainer logs one number per metric. The error comes before the first epoch and not after it.
    from lunarlearn.train.metrics import Metric

    with pytest.raises(ValueError, match="ConfusionMatrix.*number"):
        Metric(_build(), average=average)


def test_agrees_with_the_other_metrics(lunar):
    from lunarlearn.train import metrics

    matrix = _build()(SCORES, LABELS)
    np.testing.assert_array_equal(np.diag(matrix), metrics.true_positive(SCORES, LABELS)[1])
    np.testing.assert_array_equal(matrix.sum(axis=0) - np.diag(matrix), metrics.false_positive(SCORES, LABELS)[1])
    np.testing.assert_array_equal(matrix.sum(axis=1) - np.diag(matrix), metrics.false_negative(SCORES, LABELS)[1])
