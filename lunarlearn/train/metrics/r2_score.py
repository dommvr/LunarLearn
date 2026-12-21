from lunarlearn.train.metrics.basemetric import _RegressionMetric


class R2Score(_RegressionMetric):
    """Mean of 1 - residual SS / total SS over output columns.

    Predictions and targets are (N,) or (N, D) tensors or arrays. Constant
    targets score one for exact predictions and zero otherwise. eps (float,
    default 1e-12) is retained for compatibility.
    """

    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def _sums(self, xp, error, targets):
        mean = targets.mean(axis=0)
        return xp.stack(((error**2).sum(axis=0), mean, ((targets - mean)**2).sum(axis=0)))

    def _merge(self, state, batch):
        n, (residual, mean, total) = state
        m, (other_residual, other_mean, other_total) = batch
        # Shifting each batch to the combined mean adds between-batch variation.
        delta = other_mean - mean
        combined = total + other_total + delta**2 * n * m / (n + m)
        return n + m, (residual + other_residual, mean + delta * m / (n + m), combined)

    def _result(self, size, sums):
        residual, _, total = sums
        scores = (residual == 0).astype(float)
        varying = total != 0
        scores[varying] = 1 - residual[varying] / total[varying]
        return float(scores.mean())
