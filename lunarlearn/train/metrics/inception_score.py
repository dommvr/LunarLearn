import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor, ops



class InceptionScore(BaseMetric):
    """Inception score for (N, C) logits as tensors or arrays.

    Accumulate sample count, class probability sums and S = sum(p log p)
    using log-softmax probabilities p. With global class means q, return
    exp(S/N - sum(q log(q + eps))). eps (float, 1e-12) also stabilizes
    log-softmax. Targets supplied by Trainer are ignored.
    """

    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, preds: Tensor):
        """Return the score of one batch without accumulating its logits."""
        return self._result(*self._statistics(preds))

    def update(self, preds, targets=None, **kwargs):
        """Accumulate logits and return the batch score, ignoring optional targets."""
        return super().update(preds, None)

    def _statistics(self, preds, targets=None):
        if not isinstance(preds, Tensor):
            preds = Tensor(preds, dtype=preds.dtype, device=backend.device_of(preds))
        log_probs = ops.log_softmax(preds, axis=1, epsilon=self.eps).data
        xp = backend.get_array_module(log_probs)
        log_probs = log_probs.astype(xp.float64, copy=False)
        probs = xp.exp(log_probs)
        totals = backend.to_device(probs.sum(axis=0), "cpu")
        return len(probs), totals, float((probs * log_probs).sum())

    def _result(self, count, totals, entropy_sum):
        marginal = totals / count
        return float(np.exp(entropy_sum / count - marginal @ np.log(marginal + self.eps)))
