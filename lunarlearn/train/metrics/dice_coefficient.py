from lunarlearn.train.metrics.utils import _MaskMetric


class DiceCoefficient(_MaskMetric):
    """Segmentation DiceCoefficient computed as 2 * TP / (2 * TP + FP + FN) over accumulated pixels.

    Pass Tensor, NumPy or CuPy logits (N, C, H, W) with labels (N, H, W),
    flattened pixel logits (M, C) with labels (M,),
    or matching binary (N, H, W) or multilabel (N, C, H, W) masks.
    Floating masks use > threshold (float, default 0.5) for predictions
    and > 0.5 for targets. Incompatible shapes raise ValueError.
    Returns micro, macro, support-weighted and NumPy per-class scores.
    Empty classes score zero and count towards macro. Binary masks score
    foreground only. eps (float, 1e-12) is retained for compatibility.
    """

    def _ratio(self, tp, fp, fn, size, multilabel):
        return 2 * tp, 2 * tp + fp + fn
