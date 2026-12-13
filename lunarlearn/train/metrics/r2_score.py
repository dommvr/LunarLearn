import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor



class R2Score(BaseMetric):
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, preds: Tensor, targets: Tensor, **kwargs):
        xp = backend.xp
        preds = preds.data
        targets = targets.data

        SS_res = xp.sum((targets - preds)**2)
        SS_tot = xp.sum((targets - xp.mean(targets))**2)
        R2 = float(1 - SS_res / (SS_tot + self.eps))
        return R2