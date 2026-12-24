from lunarlearn.train.metrics.utils import _RankingMetric, _binary_auroc


class Auroc(_RankingMetric):
    """ROC area (fraction of correctly ordered pairs, half credit for ties).

    Tensor or array scores (N,) or (N, 1) rank the positive class. Scores
    (N, C) accept labels (N,) one-vs-rest or multilabel targets (N, C).
    Returns flattened micro, mean macro, positive-support-weighted mean and
    per-class scores. Undefined ratios give zero. eps (float, default 1e-12)
    is retained for compatibility.
    Targets must be nonnegative integer labels below the score width,
    or 0/1 for binary and multilabel data. Invalid targets raise ValueError.
    Use dtype=int for label tensors. NaN scores also raise ValueError.
    """

    _binary = staticmethod(_binary_auroc)
