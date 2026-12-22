import numpy as np

from lunarlearn.train.metrics.utils import _DecisionMetric


class Accuracy(_DecisionMetric):
    """Accuracy (class recall for single labels, element accuracy for multilabel).

    Pass Tensor or array labels (N,), scores (N, C) with labels (argmax),
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores use > threshold (float, default 0.5).
    Returns pooled micro, mean macro, support-weighted mean and class scores.
    Single-label macro averages only classes present in the targets.
    Undefined ratios give zero. eps (float, 1e-12) is kept for compatibility.
    Targets must be nonnegative integer labels below the score width,
    or 0/1 for binary and multilabel data. Invalid targets raise ValueError.
    Use dtype=int for label tensors.
    """

    def _result(self, counts, size, multilabel):
        micro, macro, weighted, per_class = super()._result(counts, size, multilabel)
        if not multilabel:
            # Balanced accuracy averages recall only over observed targets.
            tp, _, fn = counts
            present = tp + fn > 0
            macro = float(per_class[present].mean()) if present.any() else 0.0
        return micro, macro, weighted, per_class

    def _ratio(self, tp, fp, fn, size, multilabel):
        if multilabel:
            return size - fp - fn, np.full_like(tp, size)
        return tp, tp + fn
