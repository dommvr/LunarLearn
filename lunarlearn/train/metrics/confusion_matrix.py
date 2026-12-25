import numpy as np

from lunarlearn.core.backend import backend
from lunarlearn.train.metrics.basemetric import _arrays, _BatchMetric
from lunarlearn.train.metrics.utils import _decide_labels


class ConfusionMatrix(_BatchMetric):
    """Counts of every pair (true class, predicted class).

    Entry (i, j) of the matrix M of shape (C, C) is the number of samples of
    class i that were predicted as class j, as in scikit-learn:

        M[i, j] = sum_n [target_n = i] [prediction_n = j].

    So the diagonal holds the correct predictions, row i shows what happened
    to the samples of class i, and column j what the predictions j really are.

    Pass Tensor or array labels (N,), scores (N, C) with labels (argmax), or
    binary scores (N,) or (N, 1), which use > threshold. Targets are labels
    (N,) or (N, 1). Use dtype=int for label tensors.

    compute returns the matrix of one batch, value the matrix of all batches
    since reset. Both are NumPy arrays. A later batch may have more classes.

    Args:
        n_classes (int or None): Number of classes C. Defaults to None, which
            takes the width of the scores, 2 for binary scores, or the
            largest label + 1.
        normalize (str or None): 'true' divides every row by its sum (the
            diagonal is then the recall), 'pred' every column (the diagonal is
            the precision) and 'all' the matrix by the number of samples. An
            empty row or column gives zeros. Defaults to None, plain counts.
        threshold (float): Threshold for binary scores. Defaults to 0.5.

    Returns:
        np.ndarray: Matrix (C, C) in int64, or in float64 with normalize.

    Raises:
        ValueError: If n_classes or normalize is wrong, if a label is
            negative, fractional or not below n_classes, or for multilabel
            targets (N, C). Metric and Trainer also raise it, because they
            log one number per metric.

    Example:
        >>> matrix = ConfusionMatrix()
        >>> matrix.update(np.array([2, 0, 0]), np.array([0, 1, 1]))
        array([[0, 0, 1],
               [2, 0, 0],
               [0, 0, 0]])
    """

    _is_loggable = False

    def __init__(self, n_classes: int | None = None, normalize: str | None = None, threshold: float = 0.5):
        if n_classes is not None and (
            isinstance(n_classes, bool) or not isinstance(n_classes, (int, np.integer)) or n_classes < 1
        ):
            raise ValueError(f"Expected n_classes to be a positive integer or None, got {n_classes!r}")
        if normalize not in (None, "true", "pred", "all"):
            raise ValueError(f"Expected normalize to be 'true', 'pred', 'all' or None, got {normalize!r}")
        super().__init__()
        self.n_classes = n_classes
        self.normalize = normalize
        self.threshold = threshold

    def _statistics(self, preds, targets, **kwargs):
        xp, preds, targets = _arrays(preds, targets)
        if targets.ndim == 2 and targets.shape[1] > 1:
            raise ValueError(
                f"ConfusionMatrix needs one label per sample, got multilabel targets of shape {targets.shape}. "
                "Use one matrix per column instead."
            )
        targets, labels, width = _decide_labels(xp, preds, targets, self.threshold)
        # Eight-bit labels would overflow in C * y.
        targets, labels = targets.astype(xp.int64), labels.astype(xp.int64)
        size = width if self.n_classes is None else int(self.n_classes)
        for name, values in (("targets", targets), ("predictions", labels)):
            if values.size:
                lowest, highest = xp.stack([values.min(), values.max()]).tolist()
                if lowest < 0 or highest >= size:
                    bad = lowest if lowest < 0 else highest
                    raise ValueError(f"Expected labels in {name} to be in [0, {size}), got {bad}")
        # The pair (i, j) is the number C * i + j, so one bincount counts all C^2 pairs.
        counts = xp.bincount(size * targets + labels, minlength=size**2).reshape(size, size)
        return (backend.to_device(counts, "cpu").astype(np.int64),)

    def _merge(self, state, batch):
        (matrix,), (extra,) = state, batch
        # A class absent from an earlier batch has only zeros in its row and column.
        size = max(len(matrix), len(extra))
        merged = np.zeros((size, size), dtype=np.int64)
        merged[: len(matrix), : len(matrix)] = matrix
        merged[: len(extra), : len(extra)] += extra
        return (merged,)

    def _result(self, matrix):
        if self.normalize is None:
            return matrix.copy()  # the user may write to it
        axis = {"true": 1, "pred": 0, "all": None}[self.normalize]
        total = np.broadcast_to(matrix.sum(axis=axis, keepdims=True), matrix.shape)
        return np.divide(matrix, total, out=np.zeros(matrix.shape), where=total != 0)

    def value(self):
        """Return the matrix since reset. Before the first update it holds only zeros."""
        if self._state is None:
            size = self.n_classes or 0
            return self._result(np.zeros((size, size), dtype=np.int64))
        return super().value()
