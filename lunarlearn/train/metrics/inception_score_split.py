import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _inception_score_split
from lunarlearn.core import Tensor



class InceptionScoreSplit(BaseMetric):
    """Compute exp(mean KL(p(y|x) || p(y))) within each equal-sized split.

    num_splits (int, 10) sets the split count. Trailing samples are ignored.
    eps (float, 1e-12) stabilizes logarithms.
    Inputs are (N, C) tensors or NumPy/CuPy arrays of classifier logits.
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
        """Store detached (N, C) logits on CPU. Optional targets are ignored."""
        data = preds.data if isinstance(preds, Tensor) else preds
        self._logits_list.append(backend.to_device(data, "cpu"))
        self.count += 1

    def compute(self, logits: Tensor, **kwargs):
        """Score logits on their device without changing the accumulated state.

        Return Python floats for the mean and population standard deviation
        and a float32 NumPy array of shape (num_splits,).
        Raise ValueError if the (N, C) input has fewer rows than splits.
        """
        if not isinstance(logits, Tensor):
            xp = backend.get_array_module(logits)
            device = "cpu" if xp is np else "gpu"
            logits = Tensor(logits, device=device, dtype=logits.dtype)
        return _inception_score_split(logits, num_splits=self.num_splits, eps=self.eps)

    def value(self):
        """Return compute's result for all batches in arrival order.

        Before update return two zeros and an empty float32 NumPy array.
        Raise ValueError if the accumulated rows are fewer than the splits.
        """
        if not self._logits_list:
            return 0.0, 0.0, np.empty(0, dtype=np.float32)

        # A split can span several batches, even from different devices.
        return self.compute(np.concatenate(self._logits_list, axis=0))
