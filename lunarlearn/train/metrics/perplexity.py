import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor, ops
from typing import Optional



class Perplexity(BaseMetric):
    """Exponentiated mean token loss with log-softmax offset eps (float, 1e-12)."""
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, logits: Tensor, targets: Tensor, mask: Optional[Tensor] = None, **kwargs):
        """Return float perplexity for logits (N, V) or (N, T, V).

        Targets are integer token IDs with the vocabulary axis removed.
        Optional mask weights have the target shape. Invalid logit ranks
        raise ValueError.
        """
        if logits.ndim not in (2, 3):
            raise ValueError(f"Expected logits (N, V) or (N, T, V), got {logits.shape}")
        logits_flat = logits.reshape(-1, logits.shape[-1])
        log_probs = ops.log_softmax(logits_flat, axis=-1, epsilon=self.eps).data
        labels = targets.data if isinstance(targets, Tensor) else targets
        xp = backend.get_array_module(log_probs, labels)
        rows = xp.arange(len(log_probs))
        nll = -log_probs[rows, labels.reshape(-1).astype(xp.int64)]

        if mask is not None:
            weights = mask.data if isinstance(mask, Tensor) else mask
            weights = weights.reshape(-1).astype(log_probs.dtype)
            mean_nll = (nll * weights).sum() / (weights.sum() + self.eps)
        else:
            mean_nll = nll.mean()
        return float(xp.exp(mean_nll))
