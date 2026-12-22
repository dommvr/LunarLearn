import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor
from lunarlearn.train.metrics.utils import _modified_precision



class BLEU(BaseMetric):
    """Sentence BLEU with clipped n-gram precision and a brevity penalty.

    max_n (int, 4) sets the highest order. eps (float, 1e-12) replaces
    zero precisions before averaging their logarithms.
    Each update scores one sentence pair. value() averages sentence
    scores equally. Use CorpusBLEU for corpus-wide n-gram precision.
    """
    def __init__(self, max_n: int = 4, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.max_n = max_n
        self.eps = eps

    def compute(self, preds: Tensor, targets: Tensor, **kwargs):
        """Return a float for two sequences of hashable tokens or 1-D integer tensors or arrays."""
        xp = backend.xp
        # Modified precisions p1..pN
        precisions = []
        for n in range(1, self.max_n + 1):
            precisions.append(_modified_precision(preds, targets, n))

        # If any precision is zero, BLEU would collapse to zero.
        # We epsilon it to avoid log(0).
        precisions = [p if p > 0 else self.eps for p in precisions]

        # Geometric mean of the precisions
        log_sum = sum((1 / self.max_n) * xp.log(p) for p in precisions)
        geo_mean = xp.exp(log_sum)

        # Brevity penalty
        c = len(preds)
        r = len(targets)

        if c == 0:
            return 0.0

        if c < r:
            BP = xp.exp(1 - r / (c + self.eps))
        else:
            BP = 1.0

        return float(BP * geo_mean)