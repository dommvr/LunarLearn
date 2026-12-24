import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor, ops
from typing import Optional



class Perplexity(BaseMetric):
    """Exponentiated mean token loss with log-softmax offset eps (float, 1e-12).

    For logits (N, V) or (N, T, V), accumulate weighted negative log
    likelihood and token weight across batches. Return exp(sum(w * nll)
    / sum(w)), with unit weights by default and 1.0 for zero total weight.
    """
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, logits: Tensor, targets: Tensor, mask: Optional[Tensor] = None, **kwargs):
        """Return float perplexity for logits (N, V) or (N, T, V).

        Targets are integer token IDs with the vocabulary axis removed.
        Optional mask weights have the target shape. Invalid logit ranks
        raise ValueError.
        """
        return self._result(*self._statistics(logits, targets, mask))

    def _statistics(self, logits, targets, mask=None, **kwargs):
        if logits.ndim not in (2, 3):
            raise ValueError(f"Expected logits (N, V) or (N, T, V), got {logits.shape}")
        if not isinstance(logits, Tensor):
            logits = Tensor(logits, dtype=logits.dtype, device=backend.device_of(logits))
        logits_flat = logits.reshape(-1, logits.shape[-1])
        log_probs = ops.log_softmax(logits_flat, axis=-1, epsilon=self.eps).data
        labels = targets.data if isinstance(targets, Tensor) else targets
        xp = backend.get_array_module(log_probs, labels)
        rows = xp.arange(len(log_probs))
        nll = -log_probs[rows, labels.reshape(-1).astype(xp.int64)]

        if mask is None:
            return float(nll.sum(dtype=xp.float64)), nll.size
        weights = mask.data if isinstance(mask, Tensor) else mask
        weights = weights.reshape(-1).astype(xp.float64, copy=False)
        return float((nll * weights).sum()), float(weights.sum())

    def _result(self, loss, weight):
        return float(np.exp(loss / weight)) if weight else 1.0
