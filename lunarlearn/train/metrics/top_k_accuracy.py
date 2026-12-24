from lunarlearn.train.metrics.basemetric import _BatchMetric, _arrays


class TopKAccuracy(_BatchMetric):
    """Fraction of (N,) labels among the k highest scores in each (N, C) row.

    Inputs are tensors or arrays. k (int, default 5) counts larger class
    indices first on ties. Raises ValueError for non-matrix scores.
    """

    def __init__(self, k: int = 5):
        super().__init__(expect_vector=False)
        self.k = k

    def _statistics(self, preds, targets, **kwargs):
        xp, preds, targets = _arrays(preds, targets)

        if preds.ndim != 2:
            raise ValueError("topk_accuracy requires prediction matrix of shape (N, C).")

        # sort descending, take top-k indices
        topk = xp.argsort(preds, axis=1, kind="stable")[:, ::-1][:, :self.k]

        # check whether true label is in the row's top-k
        correct = xp.any(topk == targets.reshape(-1, 1), axis=1)

        return int(correct.sum()), len(correct)

    def _result(self, hits, size):
        return hits / size if size else 0.0