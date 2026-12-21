import numpy as np

from lunarlearn.train.metrics.basemetric import _RegressionMetric


class RMSE(_RegressionMetric):
    """Root mean squared error, uniformly averaged over outputs.

    Predictions and targets are matching (N,) or (N, D) tensors or arrays.
    """

    def __init__(self):
        super().__init__(expect_vector=False)

    def _sums(self, xp, error, targets):
        return xp.sum(error**2, axis=0)

    def _result(self, size, sums):
        return float(np.sqrt(sums / size).mean())
