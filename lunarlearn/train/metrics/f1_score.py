from lunarlearn.train.metrics.utils import _DecisionMetric


class F1_score(_DecisionMetric):
    """F1 score 2 TP / (2 TP + FP + FN).

    Pass Tensor or array labels (N,), scores (N, C) with labels (argmax),
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores use > threshold (float, default 0.5).
    Returns pooled micro, mean macro, support-weighted mean and class scores.
    Undefined ratios give zero. eps (float, 1e-12) is kept for compatibility.
    Targets must be nonnegative integer labels below the score width,
    or 0/1 for binary and multilabel data. Invalid targets raise ValueError.
    Use dtype=int for label tensors.
    """

    def _ratio(self, tp, fp, fn, size, multilabel):
        return 2 * tp, 2 * tp + fp + fn
