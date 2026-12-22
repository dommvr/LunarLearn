import numpy as np
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _mean_average_precision
from lunarlearn.core import Tensor
from typing import List, Tuple



class MeanAveragePrecision(BaseMetric):
    """Mean interpolated AP across classes with ground truth.

    For each of num_classes (int) classes, VOC processes predictions in
    descending score order, preserving input order for ties. Select the
    highest-IoU ground truth in the same image and class (first on ties).
    A match at or above iou_threshold (float, default 0.5) counts as a true
    positive only if that box is unused. Otherwise count a false positive
    without trying another box.

    AP integrates the all-point precision envelope over recall. eps (float,
    default 1e-12) stabilizes precision, recall and averaging, but not IoU.
    Classes without ground truth have zero AP and are excluded from mAP.
    compute and value return float mAP and a (num_classes,) numpy.ndarray
    of AP scores on CPU.
    """
    def __init__(
        self,
        num_classes: int,
        iou_threshold: float = 0.5,
        eps: float = 1e-12,
    ):
        # we’re not using BaseMetric's scalar/vector accumulation here,
        # just the API surface (__call__, reset, etc.)
        super().__init__(expect_vector=False)
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.eps = eps
        # buffers
        self._pred_boxes: List[Tensor] = []
        self._pred_scores: List[Tensor] = []
        self._pred_labels: List[Tensor] = []
        self._gt_boxes: List[Tensor] = []
        self._gt_labels: List[Tensor] = []

    def reset(self):
        """Discard detections and ground truth for all images."""
        super().reset()
        self._pred_boxes = []
        self._pred_scores = []
        self._pred_labels = []
        self._gt_boxes = []
        self._gt_labels = []

    def update(
        self,
        pred_boxes: List[Tensor],
        pred_scores: List[Tensor],
        pred_labels: List[Tensor],
        gt_boxes: List[Tensor],
        gt_labels: List[Tensor],
        **kwargs,
    ):
        """
        Accumulate batch detections and ground truth.

        Each argument lists tensors or NumPy/CuPy arrays by image:
          - pred_boxes[i]: (Pi, 4)
          - pred_scores[i]: (Pi,)
          - pred_labels[i]: (Pi,)
          - gt_boxes[i]: (Gi, 4)
          - gt_labels[i]: (Gi,)
        """
        self._pred_boxes.extend(pred_boxes)
        self._pred_scores.extend(pred_scores)
        self._pred_labels.extend(pred_labels)
        self._gt_boxes.extend(gt_boxes)
        self._gt_labels.extend(gt_labels)
        self.count += 1  # just for bookkeeping

    def compute(
        self,
        pred_boxes: List[Tensor],
        pred_scores: List[Tensor],
        pred_labels: List[Tensor],
        gt_boxes: List[Tensor],
        gt_labels: List[Tensor],
        **kwargs,
    ) -> Tuple[float, np.ndarray]:
        """
        Return float mAP and a (num_classes,) AP array without changing state.
        """
        return _mean_average_precision(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            num_classes=self.num_classes,
            iou_threshold=self.iou_threshold,
            eps=self.eps,
        )

    def value(self) -> Tuple[float, np.ndarray]:
        """
        Compute mAP over all accumulated detections/GT.
        """
        if len(self._pred_boxes) == 0:
            # no data, return zero and zero per-class AP
            return 0.0, np.zeros(self.num_classes, dtype=np.float32)

        mAP, per_class_ap = _mean_average_precision(
            pred_boxes=self._pred_boxes,
            pred_scores=self._pred_scores,
            pred_labels=self._pred_labels,
            gt_boxes=self._gt_boxes,
            gt_labels=self._gt_labels,
            num_classes=self.num_classes,
            iou_threshold=self.iou_threshold,
            eps=self.eps,
        )
        return mAP, per_class_ap
