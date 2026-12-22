from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.rouge_l import RougeL
from lunarlearn.core import Tensor
from typing import List



class CorpusRougeLMultiRef(BaseMetric):
    """Mean sentence ROUGE-L over all candidates in all batches.

    Compare (N, *) token sequences with (N, R, *) reference groups, taking the best score per candidate.
    Sum sentence F_beta scores based on longest common subsequences
    and divide by the total sentence count. beta (float, 1.2) weights
    recall and eps (float, 1e-12) stabilizes sentence ratios.
    """

    def __init__(self, beta: float = 1.2, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps
        self._rouge_l_metric = RougeL(beta, eps)

    def compute(self, preds: List[Tensor], list_of_tgt_lists: List[List[Tensor]], **kwargs):
        """Return the mean sentence score for one batch, or zero if empty."""
        return self._result(*self._statistics(preds, list_of_tgt_lists, **kwargs))

    def _statistics(self, preds, targets, **kwargs):
        total = 0.0
        count = 0
        for pred, target in zip(preds, targets, strict=False):
            total += max((self._rouge_l_metric(pred, ref) for ref in target), default=0.0)
            count += 1
        return total, count

    def _result(self, total, count):
        return total / count if count else 0.0
