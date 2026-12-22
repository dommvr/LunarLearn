import numpy as np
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
    Accumulate clipped and total counts per order across batches.
    The score is exp(min(0, 1 - r/c)) times the geometric mean of
    corpus precisions, where c and r are total candidate and reference lengths.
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
        return self._result(*self._statistics(preds, targets, **kwargs))

    def _statistics(self, preds, targets, **kwargs):
        # total clipped counts per n
        clipped_counts = np.zeros(self.max_n)
        total_counts = np.zeros(self.max_n)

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

        return clipped_counts, total_counts, preds_length, targets_length

    def _result(self, clipped_counts, total_counts, preds_length, targets_length):
        precisions = np.full(self.max_n, self.eps, dtype=np.float64)
        np.divide(clipped_counts, total_counts, out=precisions, where=total_counts > 0)
        if np.any(precisions == 0):
            return 0.0
        penalty = 1.0
        if preds_length < targets_length:
            penalty = np.exp(1 - targets_length / (preds_length + self.eps))
        return float(penalty * np.exp(np.log(precisions).mean()))
