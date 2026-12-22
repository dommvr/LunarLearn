import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _count_ngrams
from lunarlearn.core import Tensor
from typing import List



class CorpusBLEU(BaseMetric):
    """
    Compute corpus-level BLEU with clipped counts and a brevity penalty.

    max_n (int, 4) sets the highest order. eps (float, 1e-12) is used
    when no candidate n-grams exist for an order. Each sequence may be
    a list of hashable tokens or a 1-D integer tensor or array.
    The closest reference length wins, with ties going to the shorter one.
    
    preds: list of token lists   (K, *)
    targets: list of list of token lists  (K, R, *)

        Example format:
        preds = [
            ["the", "cat", "is", "cute"],
            ["hello", "world"]
        ]
        
        targets = [
            [["the", "cat", "is", "very", "cute"]],
            [["hello", "beautiful", "world"], ["hi", "world"]]
        ]

    Returns:
        float BLEU score (corpus-level)
    """
    def __init__(self, max_n: int = 4, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.max_n = max_n
        self.eps = eps

    def compute(self, preds: List[Tensor], targets: List[Tensor], **kwargs):
        """Return float BLEU for candidates and their respective reference lists."""
        xp = backend.xp
        # total clipped counts per n
        clipped_counts = xp.zeros(self.max_n)
        total_counts = xp.zeros(self.max_n)

        # total reference length (closest reference for each candidate)
        preds_length = 0
        targets_length = 0

        for pred, tgt_list in zip(preds, targets, strict=False):
            pred_len = len(pred)
            preds_length += pred_len

            # NLTK closest_ref_length and sacreBLEU break distance ties in favor of the shorter reference.
            closest = min(tgt_list, key=lambda r: (abs(len(r) - pred_len), len(r)))
            targets_length += len(closest)

            # aggregate n-gram counts
            for n in range(1, self.max_n + 1):
                pred_counts = _count_ngrams(pred, n)

                # sum of clipped counts
                clipped = 0
                total = 0

                # max reference n-gram counts across all refs
                tgt_max_counts = {}
                for tgt in tgt_list:
                    tgt_counts = _count_ngrams(tgt, n)
                    for ng, count in tgt_counts.items():
                        tgt_max_counts[ng] = max(tgt_max_counts.get(ng, 0), count)

                # compute clipped precision statistics
                for ng, count in pred_counts.items():
                    total += count
                    clipped += min(count, tgt_max_counts.get(ng, 0))

                clipped_counts[n-1] += clipped
                total_counts[n-1] += total

        # modified precisions p_n
        precisions = []
        for clipped, total in zip(clipped_counts, total_counts, strict=True):
            if total == 0:
                precisions.append(self.eps)  # avoid log(0)
            else:
                precisions.append(clipped / total)

        # geometric mean
        geo_mean = xp.exp(
            sum((1/self.max_n) * xp.log(p) for p in precisions)
        )

        # brevity penalty
        if preds_length < targets_length:
            BP = xp.exp(1 - targets_length / (preds_length + self.eps))
        else:
            BP = 1.0

        return float(BP * geo_mean)