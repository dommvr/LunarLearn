import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _inception_score_split
from lunarlearn.core import Tensor



class InceptionScoreSplit(BaseMetric):
    """Compute exp(mean KL(p(y|x) || p(y))) on equal-sized logits batches.

    num_splits (int, 10) sets the split count. Leftover samples are ignored.
    eps (float, 1e-12) stabilizes logarithms.
    """
    def __init__(self, num_splits: int = 10, eps: float = 1e-12):
        # we don't actually use micro/macro/weighted/per_class here
        super().__init__(expect_vector=False)
        self.num_splits = num_splits
        self.eps = eps
        self._logits_list = []

    def reset(self):
        """Discard all saved logits."""
        super().reset()
        self._logits_list = []

    def update(self, preds: Tensor, targets: Tensor = None, **kwargs):
        """Append (N, C) classifier logits. Targets are unused."""
        self._logits_list.append(preds)
        self.count += 1

    def compute(self, logits: Tensor, **kwargs):
        """Return float mean, standard deviation and a (num_splits,) score array.

        Raises ValueError if the (N, C) tensor has fewer rows than splits.
        """
        return _inception_score_split(logits, num_splits=self.num_splits, eps=self.eps)

    def value(self):
        """Score accumulated logits, returning zeros and an empty array before update."""
        xp = backend.xp
        if not self._logits_list:
            return 0.0, 0.0, xp.array([], dtype=xp.float32)

        # concatenate along batch dimension
        logits = Tensor(xp.concatenate([t.data for t in self._logits_list], axis=0))
        mean_is, std_is, split_scores = _inception_score_split(
            logits, num_splits=self.num_splits, eps=self.eps
        )
        return mean_is, std_is, split_scores