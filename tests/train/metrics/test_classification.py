"""Classification metrics and counts against sklearn (D-125)."""

import warnings

import numpy as np
import pytest
from sklearn import metrics as sk
from sklearn.preprocessing import label_binarize

DECISIONS = ("Accuracy", "Precision", "Recall", "F1_score")
RANKING = ("Auroc", "Auprc")
AVERAGES = ("micro", "macro", "weighted", None)
THRESHOLD = 0.625
LABELS = np.array([0, 1, 0, 2, 1, 3, 0])
SCORES = np.array([
    [8., 2, 1, 3], [3, 5, 1, 2], [1, 3, 5, 8], [1, 6, 4, 2],
    [6, 1, 5, 2], [1, 4, 3, 7], [3, 7, 1, 5],
])
BINARY = np.array([0.9, THRESHOLD, 0.1, 0.6, 0.8, 0.4, 0.7])
MULTI = np.array([
    [1, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 0],
    [0, 1, 0], [1, 0, 1], [1, 0, 0],
])
PROBS = np.array([
    [0.91, 0.71, 0.31], [0.22, 0.82, 0.42], [THRESHOLD, 0.73, 0.13],
    [0.54, 0.34, 0.24], [0.65, 0.55, 0.15], [0.96, 0.16, 0.86], [0.47, 0.67, 0.27],
])
CASES = {
    "labels": (np.array([0, 1, 1, 2, 0, 2, 0]), LABELS),
    "scores": (SCORES, LABELS),
    "probabilities": (SCORES / SCORES.sum(axis=1, keepdims=True), LABELS),
    "binary": (BINARY, MULTI[:, 0]),
    "column": (BINARY[:, None], MULTI[:, 0]),
    "multilabel": (PROBS, MULTI),
}


def _decide(pred, target):
    if target.ndim == 2:
        return (pred > THRESHOLD).astype(int)
    if pred.ndim == 2 and pred.shape[1] > 1:
        return pred.argmax(axis=1)
    if pred.dtype.kind == "f":
        return (pred.ravel() > THRESHOLD).astype(int)
    return pred


def _reference(name, pred, target):
    if name in RANKING:
        score = sk.roc_auc_score if name == "Auroc" else sk.average_precision_score
        if pred.ndim == 1 or pred.shape[1] == 1:
            value = score(target, pred.ravel())
            return value, value, value, np.array([value])
        if target.ndim == 1:
            target = label_binarize(target, classes=np.arange(pred.shape[1]))
        return tuple(score(target, pred, average=a) for a in AVERAGES)

    labels = _decide(pred, target)
    if name == "Accuracy":
        if target.ndim == 1:
            micro = sk.accuracy_score(target, labels)
            per_class = sk.recall_score(target, labels, average=None, zero_division=0)
            return micro, sk.balanced_accuracy_score(target, labels), micro, per_class
        per_class = np.array([sk.accuracy_score(y, p) for y, p in zip(target.T, labels.T, strict=True)])
        micro = sk.accuracy_score(target.ravel(), labels.ravel())
        return micro, per_class.mean(), np.average(per_class, weights=target.sum(axis=0)), per_class

    score = {"Precision": sk.precision_score, "Recall": sk.recall_score, "F1_score": sk.f1_score}[name]
    return tuple(score(target, labels, average=a, zero_division=0) for a in AVERAGES)


def _metric(name):
    from lunarlearn.train import metrics

    cls = getattr(metrics, name)
    return cls(threshold=THRESHOLD) if name in DECISIONS else cls()


def _check(actual, expected):
    assert isinstance(actual, tuple) and len(actual) == 4
    assert all(type(x) in (float, int) for x in actual[:3])
    assert isinstance(actual[3], np.ndarray)
    assert actual[3].shape == expected[3].shape
    np.testing.assert_allclose(actual[3], expected[3], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(actual[:3], expected[:3], rtol=1e-6, atol=1e-10)


# K-584 also affects F1 after label conversion. K-612 and K-613 affect
# average precision after shape handling, including the first update.
@pytest.mark.parametrize("name,case", [
    *(pytest.param(name, "labels") for name in DECISIONS),
    *(pytest.param(name, case)
      for case in ("scores", "probabilities", "column") for name in DECISIONS + RANKING),
    # K-582 masks the missing threshold on flat binary scores (K-617).
    *(pytest.param(name, "binary") for name in DECISIONS),
    *(pytest.param(name, "binary") for name in RANKING),
    *((name, "multilabel") for name in ("Accuracy", "Precision", "Recall", "Auroc")),
    pytest.param("F1_score", "multilabel"),
    pytest.param("Auprc", "multilabel"),
])
def test_classification(lunar, name, case):
    pred, target = CASES[case]
    expected = _reference(name, pred, target)
    metric = _metric(name)
    inputs = lunar.Tensor(pred, dtype=pred.dtype), lunar.Tensor(target, dtype=target.dtype)
    _check(metric.compute(*inputs), expected)
    _check(metric(*inputs), expected)


@pytest.mark.parametrize("name", DECISIONS + RANKING)
def test_numpy(lunar, name):
    _check(_metric(name)(PROBS, MULTI), _reference(name, PROBS, MULTI))


@pytest.mark.parametrize("case", [
    pytest.param("labels"),
    pytest.param("binary"),
    *(pytest.param(case) for case in ("scores", "probabilities", "column")),
    "multilabel",
])
def test_counts(lunar, case):
    from lunarlearn.train import metrics

    pred, target = CASES[case]
    matrices = sk.multilabel_confusion_matrix(target, _decide(pred, target))
    helpers = (metrics.true_negative, metrics.false_positive, metrics.false_negative, metrics.true_positive)
    for helper, expected in zip(helpers, matrices.reshape(-1, 4).T, strict=True):
        total, counts = helper(lunar.Tensor(pred, dtype=pred.dtype), lunar.Tensor(target, dtype=target.dtype), THRESHOLD)
        assert type(total) is int and total == expected.sum()
        assert isinstance(counts, np.ndarray)
        np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("name", DECISIONS)
def test_missing_class(lunar, name):
    # The fourth score column has neither targets nor predictions.
    pred = SCORES.copy()
    pred[:, 3] = -1
    target = LABELS % 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _metric(name)(lunar.Tensor(pred), lunar.Tensor(target))
    assert result[3].shape == (4,)
    assert result[3][3] == 0.0


@pytest.mark.parametrize("name", [
    *(pytest.param(name) for name in DECISIONS + ("Auroc",)),
    pytest.param("Auprc"),  # Then K-581 and K-613.
])
def test_batches(lunar, name):
    metric = _metric(name)
    first = lunar.Tensor(PROBS[:2]), lunar.Tensor(MULTI[:2])
    last = lunar.Tensor(PROBS[2:]), lunar.Tensor(MULTI[2:])
    metric.update(*first)
    expected = _reference(name, PROBS[:2], MULTI[:2])
    metric.compute(*last)
    _check(metric.value(), expected)
    metric(*last)
    _check(metric.value(), expected)
    metric.update(*last)
    _check(metric.value(), _reference(name, PROBS, MULTI))
    metric.reset()
    metric.update(*last)
    _check(metric.value(), _reference(name, PROBS[2:], MULTI[2:]))


@pytest.mark.parametrize("name", DECISIONS)
# K-581 then fails to grow the per-class accumulator.
def test_new_class(lunar, name):
    pred, target = CASES["labels"]
    metric = _metric(name)
    metric.reset()
    for part in (slice(2), slice(2, None)):
        metric.update(lunar.Tensor(pred[part], dtype=int), lunar.Tensor(target[part], dtype=int))
    _check(metric.value(), _reference(name, pred, target))


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("kind", [
    pytest.param("numpy"), "tensor", pytest.param("batches"),
])
def test_top_k(lunar, k, kind):
    from lunarlearn.train.metrics import TopKAccuracy

    metric = TopKAccuracy(k=k)
    expected = sk.top_k_accuracy_score(LABELS, SCORES, k=k)
    if kind == "batches":
        metric.update(lunar.Tensor(SCORES[:2]), lunar.Tensor(LABELS[:2]))
        metric.compute(lunar.Tensor(SCORES[2:]), lunar.Tensor(LABELS[2:]))
        metric(lunar.Tensor(SCORES[2:]), lunar.Tensor(LABELS[2:]))
        assert metric.value() == sk.top_k_accuracy_score(LABELS[:2], SCORES[:2], k=k, labels=np.arange(4))
        metric.update(lunar.Tensor(SCORES[2:]), lunar.Tensor(LABELS[2:]))
        result = metric.value()
    elif kind == "tensor":
        result = metric(lunar.Tensor(SCORES), lunar.Tensor(LABELS))
    else:
        result = metric(SCORES, LABELS)
    assert type(result) in (int, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("name", ["Precision", "Recall", "F1_score"])
def test_zero_division(lunar, name):
    target = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _metric(name)(lunar.Tensor(target), lunar.Tensor(target))
    _check(actual, _reference(name, target, target))


def test_auroc_ties(lunar):
    from lunarlearn.train.metrics import _binary_auroc

    scores = np.full(4, 0.5)
    labels = np.array([0, 0, 1, 1])
    assert _binary_auroc(scores, labels) == pytest.approx(sk.roc_auc_score(labels, scores))


@pytest.mark.gpu
@pytest.mark.parametrize("name,kind", [
    *(pytest.param(name, "cupy") for name in DECISIONS + RANKING + ("TopKAccuracy",)),
    # Returning the class vector on CPU will also expose K-584 and K-613.
    *(pytest.param(name, "gpu") for name in DECISIONS + RANKING),
    ("TopKAccuracy", "gpu"),
    *((name, "cpu") for name in ("Accuracy", "Precision", "Recall")),
    pytest.param("F1_score", "cpu"),
    *(pytest.param(name, "cpu") for name in RANKING + ("TopKAccuracy",)),
])
def test_classification_device(lunar, gpu, name, kind):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import TopKAccuracy

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    convert = gpu.asarray if kind == "cupy" else lambda x: lunar.Tensor(x, device=kind)
    if name == "TopKAccuracy":
        result = TopKAccuracy(k=2)(convert(SCORES.astype("float32")), convert(LABELS))
        assert type(result) in (int, float)
        assert result == pytest.approx(sk.top_k_accuracy_score(LABELS, SCORES, k=2))
    else:
        pred = PROBS.astype("float32")
        _check(_metric(name)(convert(pred), convert(MULTI)), _reference(name, pred, MULTI))


def test_initial_reset(lunar):
    from lunarlearn.train.metrics import BaseMetric

    class Probe(BaseMetric):
        def reset(self):
            super().reset()
            self.ready = True

        def compute(self, preds, targets):
            return sk.accuracy_score(targets, preds)

    assert Probe().ready


@pytest.mark.gpu
def test_average_precision(lunar, gpu):
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import _binary_auprc

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    scores = np.array([0.9, 0.7, 0.5, 0.1], dtype="float32")
    labels = np.array([1, 0, 1, 0])
    actual = _binary_auprc(gpu.asarray(scores), gpu.asarray(labels))
    assert actual == pytest.approx(sk.average_precision_score(labels, scores))


@pytest.mark.parametrize("name", DECISIONS)
def test_highest_class_only_predicted(lunar, name):
    pred = np.array([0, 1, 2, 1, 3])
    target = np.array([0, 1, 1, 2, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _metric(name)(lunar.Tensor(pred, dtype=int), lunar.Tensor(target, dtype=int))
    if name == "Accuracy":
        per_class = sk.recall_score(target, pred, average=None, zero_division=0)
        np.testing.assert_array_equal(actual[3], per_class)
    else:
        _check(actual, _reference(name, pred, target))


# ---------------------------------------------------------------------------
# Review F4.5N-C (D-076)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", DECISIONS)
def test_absent_target_class(lunar, name):
    # Class 3 is predicted but never a target: balanced accuracy skips it,
    # the other averages keep it with zero support (D-125).
    pred = SCORES
    target = np.array([0, 1, 0, 2, 1, 2, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "Accuracy":
            labels = pred.argmax(axis=1)
            micro = sk.accuracy_score(target, labels)
            per_class = sk.recall_score(target, labels, labels=np.arange(4), average=None, zero_division=0)
            expected = micro, sk.balanced_accuracy_score(target, labels), micro, per_class
        else:
            score = {"Precision": sk.precision_score, "Recall": sk.recall_score, "F1_score": sk.f1_score}[name]
            expected = tuple(score(target, pred.argmax(axis=1), labels=np.arange(4), average=a, zero_division=0)
                             for a in AVERAGES)
    _check(_metric(name)(lunar.Tensor(pred), lunar.Tensor(target)), expected)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("kind", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_top_k_ties(lunar, request, k, kind):
    # sklearn breaks ties towards larger class indices, as the docstring says.
    from lunarlearn.train.metrics import TopKAccuracy

    scores = np.array([[1., 3, 3, 0], [2, 2, 1, 2], [5, 5, 5, 5], [0, 1, 1, 1], [4, 4, 0, 1]])
    labels = np.array([2, 0, 3, 2, 1])
    expected = sk.top_k_accuracy_score(labels, scores, k=k, labels=np.arange(4))
    if kind == "cupy":
        from lunarlearn.core.backend import backend

        cupy = request.getfixturevalue("gpu")
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
        scores, labels = cupy.asarray(scores.astype("float32")), cupy.asarray(labels)
    assert TopKAccuracy(k=k)(scores, labels) == pytest.approx(expected)


@pytest.mark.parametrize("name", RANKING)
def test_ranking_undefined_class(lunar, name):
    # Class 2 has no samples, so its area is undefined and scores 0.0 without
    # a warning (D-125). The other classes follow sklearn one-vs-rest.
    score = sk.roc_auc_score if name == "Auroc" else sk.average_precision_score
    pred = PROBS
    target = np.array([0, 1, 1, 0, 1, 0, 0])
    onehot = label_binarize(target, classes=np.arange(3))
    per_class = np.array([score(onehot[:, 0], pred[:, 0]), score(onehot[:, 1], pred[:, 1]), 0.0])
    support = onehot.sum(axis=0)
    expected = (score(onehot.ravel(), pred.ravel()), per_class.mean(),
                np.average(per_class, weights=support), per_class)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _metric(name)(lunar.Tensor(pred), lunar.Tensor(target, dtype=int))
    _check(actual, expected)


@pytest.mark.parametrize("name", RANKING)
def test_ranking_snapshot(lunar, name):
    # update must copy its inputs: a reused score buffer cannot change the state.
    buffer = PROBS.copy()
    metric = _metric(name)
    metric.update(buffer, MULTI)
    buffer[:] = 0.5
    _check(metric.value(), _reference(name, PROBS, MULTI))


@pytest.mark.gpu
@pytest.mark.parametrize("name", DECISIONS + RANKING + ("TopKAccuracy",))
def test_classification_state_on_cpu(lunar, gpu, name):
    # The running state keeps only CPU arrays and Python numbers, not tensors
    # or device memory (D-125).
    from lunarlearn.core import Tensor
    from lunarlearn.core.backend import backend
    from lunarlearn.train.metrics import TopKAccuracy

    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    metric = TopKAccuracy(k=2) if name == "TopKAccuracy" else _metric(name)
    pred, target = (SCORES, LABELS) if name == "TopKAccuracy" else (PROBS, MULTI)
    metric.update(Tensor(pred.astype("float32"), device="gpu"), Tensor(target, dtype=int, device="gpu"))

    def leaves(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from leaves(item)
        else:
            yield value

    for value in leaves(list(vars(metric).values())):
        assert not isinstance(value, (Tensor, gpu.ndarray)), type(value)


@pytest.mark.parametrize("name", DECISIONS + RANKING + ("TopKAccuracy",))
def test_update_result_and_empty_value(lunar, name):
    # D-125: value() is 0.0 before the first update and after reset, and
    # update returns the result of its own batch, not the running value.
    from lunarlearn.train.metrics import TopKAccuracy

    metric = TopKAccuracy(k=2) if name == "TopKAccuracy" else _metric(name)
    pred, target = (SCORES, LABELS) if name == "TopKAccuracy" else (PROBS, MULTI)
    assert metric.value() == 0.0
    metric.update(pred[:3], target[:3])
    batch = metric.update(pred[3:], target[3:])
    if name == "TopKAccuracy":
        assert batch == pytest.approx(sk.top_k_accuracy_score(LABELS[3:], SCORES[3:], k=2, labels=np.arange(4)))
    else:
        _check(batch, _reference(name, pred[3:], target[3:]))
    metric.reset()
    assert metric.value() == 0.0


@pytest.mark.parametrize("name", DECISIONS + RANKING)
@pytest.mark.parametrize("case", ["negative", "width", "above", "binary", "column", "implicit"])
def test_invalid_class(lunar, name, case):
    from lunarlearn.train import metrics

    if case == "implicit":
        pred = lunar.Tensor([0, 2, 1, 2])
        target = lunar.Tensor([0, 2, 2, 1])
    elif case in ("binary", "column"):
        pred = np.array([0.1, 0.9, 0.2])
        if case == "column":
            pred = pred[:, None]
        target = np.array([0, 1, 2])
    else:
        pred = np.eye(3)
        target = np.array([0, 1, {"negative": -1, "width": 3, "above": 5}[case]])
    with pytest.raises(ValueError, match="dtype=int"):
        getattr(metrics, name)()(pred, target)


@pytest.mark.parametrize("name", RANKING)
def test_nan_ranking(lunar, name):
    from lunarlearn.train import metrics

    pred = np.array([0.1, np.nan, 0.7])
    target = np.array([0, 1, 1])
    with pytest.raises(ValueError):
        _reference(name, pred, target)
    with pytest.raises(ValueError):
        getattr(metrics, name)()(pred, target)


@pytest.mark.parametrize("name", DECISIONS)
def test_explicit_integer_labels(lunar, name):
    pred = np.array([0, 2, 1, 2])
    target = np.array([0, 2, 2, 1])
    result = _metric(name)(lunar.Tensor(pred, dtype=int), lunar.Tensor(target, dtype=int))
    _check(result, _reference(name, pred, target))


@pytest.mark.parametrize("name", DECISIONS)
def test_negative_label_target(lunar, name):
    with pytest.raises(ValueError, match="dtype=int"):
        _metric(name)(np.array([0, 2, 1]), np.array([0, -1, 1]))


# Review F4.6N-C: D-125 rejects fractional labels and multilabel values other than 0/1.
@pytest.mark.parametrize("name", DECISIONS + RANKING)
@pytest.mark.parametrize("case", ["fraction", "multilabel"])
def test_invalid_target_values(lunar, name, case):
    from sklearn.utils.multiclass import type_of_target

    if case == "fraction":
        pred, target = np.eye(3), np.array([0, 1.5, 1])
    else:
        pred, target = PROBS, MULTI.copy()
        target[1, 1] = 2
    # sklearn does not accept these targets for classification either.
    assert type_of_target(target) in ("continuous", "multiclass-multioutput")
    with pytest.raises(ValueError):
        _metric(name)(pred, target)
