import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _box_iou
from lunarlearn.core import Tensor

xp = backend.xp


class BoxIoU(BaseMetric):
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, boxes1: Tensor, boxes2: Tensor):
        return _box_iou(boxes1, boxes2, self.eps)