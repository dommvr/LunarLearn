from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _box_iou
from lunarlearn.core import Tensor



class BoxIoU(BaseMetric):
    """Pairwise intersection over union, with zero for zero union.

    The eps argument (float, default 1e-12) is kept for compatibility
    and ignored so that exact IoU threshold matches are preserved.
    """
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.eps = eps

    def compute(self, boxes1: Tensor, boxes2: Tensor):
        """Return an (N, M) array for (N, 4) and (M, 4) xyxy tensors or arrays."""
        return _box_iou(boxes1, boxes2, self.eps)