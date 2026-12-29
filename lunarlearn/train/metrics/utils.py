import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.tensor.tensor import Tensor
from lunarlearn.core.tensor import ops
from lunarlearn.train.metrics.basemetric import _BatchMetric, _arrays
from lunarlearn.utils.linalg import _eigh
from typing import Tuple, List


def _validate_targets(xp, targets, width=None):
    """Check labels before comparison so invalid rows cannot silently disappear."""
    valid = targets >= 0
    if width is not None:
        valid &= targets < width
    if targets.dtype.kind == "f":
        valid &= xp.isfinite(targets) & (targets == xp.floor(targets))
    if not valid.all():
        expected = "nonnegative integers" if width is None else f"integers in [0, {width})"
        bad = targets[~valid][0]
        raise ValueError(f"Expected targets to be {expected}, got {bad}. Use dtype=int for class labels.")


def _decide_labels(xp, preds, targets, threshold):
    """Return true and predicted labels (N,) and the number of classes for targets (N,) or (N, 1)."""
    targets = targets.ravel()
    width = None
    if preds.ndim == 2 and preds.shape[1] > 1:
        width = preds.shape[1]
        labels = preds.argmax(axis=1)
    elif preds.dtype.kind == "f":
        width = 2
        labels = preds.ravel() > threshold
    else:
        labels = preds.ravel()
    _validate_targets(xp, targets, width)
    if width is None:
        width = max(int(labels.max()), int(targets.max())) + 1
    return targets, labels, width


def _counts(preds, targets, threshold):
    xp, preds, targets = _arrays(preds, targets)
    multilabel = targets.ndim == 2 and targets.shape[1] > 1
    if multilabel:
        if preds.shape != targets.shape:
            raise ValueError(f"Expected multilabel scores of shape {targets.shape}, got {preds.shape}")
        _validate_targets(xp, targets, 2)
        predicted = preds > threshold if preds.dtype.kind == "f" else preds == 1
        actual = targets == 1
    else:
        targets, labels, width = _decide_labels(xp, preds, targets, threshold)
        classes = xp.arange(width)
        predicted = labels[:, None] == classes
        actual = targets[:, None] == classes

    tp = (predicted & actual).sum(axis=0)
    fp = predicted.sum(axis=0) - tp
    fn = actual.sum(axis=0) - tp
    counts = backend.to_device(xp.stack((tp, fp, fn)), "cpu")
    return counts, len(targets), multilabel


def _averages(micro, per_class, support):
    total = support.sum()
    weighted = float(per_class @ support / total) if total else 0.0
    return float(micro), float(per_class.mean()), weighted, per_class


class _DecisionMetric(_BatchMetric):
    def __init__(self, threshold: float = 0.5, eps: float = 1e-12):
        super().__init__(expect_vector=True)
        self.threshold = threshold
        self.eps = eps

    def _statistics(self, preds, targets, **kwargs):
        return _counts(preds, targets, self.threshold)

    def _merge(self, state, batch):
        counts, size, multilabel = state
        extra, n, multi = batch
        if multilabel != multi:
            raise ValueError("Cannot combine single-label and multilabel batches.")
        # A class absent from an earlier batch contributed no TP, FP or FN.
        width = max(counts.shape[1], extra.shape[1])
        merged = np.zeros((3, width), dtype=counts.dtype)
        merged[:, :counts.shape[1]] = counts
        merged[:, :extra.shape[1]] += extra
        return merged, size + n, multilabel

    def _result(self, counts, size, multilabel):
        tp, fp, fn = counts
        numerator, denominator = self._ratio(tp, fp, fn, size, multilabel)
        per_class = np.divide(numerator, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0)
        total = denominator.sum()
        micro = numerator.sum() / total if total else 0.0
        return _averages(micro, per_class, tp + fn)


class _MaskMetric(_DecisionMetric):
    """Accumulate per-channel TP, FP and FN across images and batches."""

    def _statistics(self, preds, targets, **kwargs):
        p = preds.data if isinstance(preds, Tensor) else preds
        t = targets.data if isinstance(targets, Tensor) else targets
        xp = backend.get_array_module(p, t)

        # Trainer passes one row per counted pixel. Treat each as a 1x1 image.
        if p.ndim == 2 and t.shape == p.shape[:1]:
            p, t = p[:, :, None, None], t[:, None, None]

        logits = p.ndim == 4 and t.shape == (p.shape[0], *p.shape[2:])
        if logits:
            # Broadcast class IDs over pixels, including channels never predicted.
            classes = xp.arange(p.shape[1])[None, :, None, None]
            predicted = p.argmax(axis=1, keepdims=True) == classes
            actual = t[:, None] == classes
        else:
            if p.shape != t.shape or p.ndim not in (3, 4):
                raise ValueError(f"Expected matching masks, (N,C,H,W) logits and (N,H,W) labels, "
                                 f"or (M,C) pixel logits and (M,) labels, "
                                 f"got {p.shape} and {t.shape}")
            if p.ndim == 3:
                # Binary masks score only the foreground.
                p, t = p[:, None], t[:, None]
            predicted = p > self.threshold if p.dtype.kind == "f" else p == 1
            actual = t > 0.5 if t.dtype.kind == "f" else t != 0
        axes = (0, 2, 3)
        tp = (predicted & actual).sum(axis=axes)
        fp = predicted.sum(axis=axes) - tp
        fn = actual.sum(axis=axes) - tp
        counts = backend.to_device(xp.stack((tp, fp, fn)), "cpu")
        return counts, actual.size // actual.shape[1], not logits


def true_positive(preds, targets, threshold: float = 0.5):
    """Return total and NumPy per-class true positive counts.

    Tensor or array inputs may be labels (N,), scores (N, C) with labels,
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores must exceed threshold (default 0.5).
    """
    counts, _, _ = _counts(preds, targets, threshold)
    values = counts[0]
    return int(values.sum()), values


def true_negative(preds, targets, threshold: float = 0.5):
    """Return total and NumPy per-class true negative counts.

    Tensor or array inputs may be labels (N,), scores (N, C) with labels,
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores must exceed threshold (default 0.5).
    """
    counts, size, _ = _counts(preds, targets, threshold)
    values = size - counts.sum(axis=0)
    return int(values.sum()), values


def false_positive(preds, targets, threshold: float = 0.5):
    """Return total and NumPy per-class false positive counts.

    Tensor or array inputs may be labels (N,), scores (N, C) with labels,
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores must exceed threshold (default 0.5).
    """
    counts, _, _ = _counts(preds, targets, threshold)
    values = counts[1]
    return int(values.sum()), values


def false_negative(preds, targets, threshold: float = 0.5):
    """Return total and NumPy per-class false negative counts.

    Tensor or array inputs may be labels (N,), scores (N, C) with labels,
    binary scores (N,) or (N, 1), or matching multilabel matrices (N, C).
    Binary and multilabel scores must exceed threshold (default 0.5).
    """
    counts, _, _ = _counts(preds, targets, threshold)
    values = counts[2]
    return int(values.sum()), values


def _ranking_arrays(preds, targets):
    xp, preds, targets = _arrays(preds, targets)
    if xp.isnan(preds).any():
        raise ValueError("Ranking scores contain NaN. Provide scores without missing values.")
    if preds.ndim == 1:
        preds = preds[:, None]
    if targets.ndim == 1 or targets.shape[1] == 1:
        _validate_targets(xp, targets, max(2, preds.shape[1]))
        targets = targets.reshape(-1, 1)
        if preds.shape[1] > 1:
            targets = targets == xp.arange(preds.shape[1])
    else:
        _validate_targets(xp, targets, 2)
    if preds.shape != targets.shape:
        raise ValueError(f"Expected targets matching scores {preds.shape}, got {targets.shape}")
    return preds, targets


class _RankingMetric(_BatchMetric):
    def __init__(self, eps: float = 1e-12):
        super().__init__(expect_vector=True)
        self.eps = eps

    def _statistics(self, preds, targets, **kwargs):
        scores, labels = _ranking_arrays(preds, targets)
        # Snapshot batches without retaining the graph, device storage or mutable views.
        return [backend.to_device(scores, "cpu").copy()], [backend.to_device(labels, "cpu").copy()]

    def _result(self, score_batches, label_batches):
        scores = np.concatenate(score_batches)
        labels = np.concatenate(label_batches)
        per_class = np.array([self._binary(scores[:, c], labels[:, c], self.eps)
                              for c in range(scores.shape[1])])
        micro = self._binary(scores.ravel(), labels.ravel(), self.eps)
        return _averages(micro, per_class, labels.sum(axis=0))


def _curve_counts(scores, labels):
    """Count positives and negatives at each distinct descending threshold."""
    xp = backend.get_array_module(scores, labels)
    order = xp.argsort(scores)[::-1]
    scores = scores[order]
    # Include the origin and advance only after a complete group of ties.
    ends = xp.nonzero(scores[:-1] != scores[1:])[0] + 1
    sizes = xp.concatenate((xp.array([0]), ends, xp.array([scores.size])))
    positives = xp.concatenate((xp.zeros(1), xp.cumsum(labels[order] == 1)))
    tp = positives[sizes]
    return xp, tp, sizes - tp


def _binary_auroc(scores, labels, eps=1e-12):
    """Return ROC area for (N,) scores and binary labels, with half credit for ties."""
    xp, tp, fp = _curve_counts(scores, labels)
    if tp[-1] == 0 or fp[-1] == 0:
        return 0.0
    # Each new negative ranks below earlier positives and ties the new ones.
    area = xp.sum(xp.diff(fp) * (tp[:-1] + tp[1:]) / 2)
    return float(area / (tp[-1] * fp[-1]))


def _binary_auprc(scores, labels, eps=1e-12):
    """Return average precision for (N,) scores and binary labels."""
    xp, tp, fp = _curve_counts(scores, labels)
    if tp[-1] == 0:
        return 0.0
    precision = tp[1:] / (tp[1:] + fp[1:])
    # Weight precision by the recall gained at this threshold, including the first.
    return float(xp.sum(precision * xp.diff(tp)) / tp[-1])


def _count_ngrams(tokens, n: int):
    if isinstance(tokens, Tensor):
        tokens = tokens.data
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    counts = {}
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        counts[ngram] = counts.get(ngram, 0) + 1
    return counts


def _modified_precision(preds, targets, n: int):
    preds_ngrams = _count_ngrams(preds, n)
    tgt_ngrams = _count_ngrams(targets, n)

    clipped = 0
    total = 0

    for ng, count in preds_ngrams.items():
        total += count
        clipped += min(count, tgt_ngrams.get(ng, 0))

    if total == 0:
        return 0.0

    return clipped / total


def _lcs_length(a: Tensor, b: Tensor):
    """
    Compute length of LCS between token lists a and b.
    Classic DP O(n*m). Fine for sentence-level use.
    """
    n = len(a)
    m = len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]

    for i in range(1, n+1):
        for j in range(1, m+1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    return dp[n][m]


def _activation_stats(acts: Tensor, eps: float = 1e-6):
    """
    Compute mean and covariance of activations.

    acts: Tensor of shape (N, D)
    Returns:
        mu: xp.ndarray, shape (D,)
        cov: xp.ndarray, shape (D, D)
    """
    return _mean_covariance(_activation_moments(acts), eps)


def _activation_moments(acts):
    """Return sample count, mean and centered scatter, including singletons."""
    x = acts.data if isinstance(acts, Tensor) else acts
    xp = backend.get_array_module(x)
    x = x.astype(xp.float64)
    if x.ndim != 2:
        raise ValueError("FID expects activations of shape (N, D).")
    if len(x) == 0:
        raise ValueError("FID expects a nonempty feature batch.")
    mu = xp.mean(x, axis=0)
    xc = x - mu
    return len(x), mu, xc.T @ xc


def _mean_covariance(moments, eps):
    n, mean, m2 = moments
    if n < 2:
        raise ValueError("Need at least 2 samples to compute covariance.")
    return mean, m2 / (n - 1 + eps)


def _matrix_sqrt(mat):
    """Return the symmetric square root of a positive semidefinite matrix."""
    xp = backend.get_array_module(mat)
    w, v = _eigh((mat + mat.T) / 2)
    # Roundoff may put zero eigenvalues just below zero.
    return (v * xp.sqrt(xp.maximum(w, 0))) @ v.T


def _gaussian_kernel(size: int, sigma: float, xp=None):
    """Return normalized 1-D Gaussian weights of shape (size,) for standard deviation sigma.

    The optional array module xp defaults to the active backend for standalone calls.
    """
    if xp is None:
        xp = backend.xp
    ax = xp.arange(size) - size // 2
    kernel = xp.exp(-(ax**2) / (2 * sigma**2))
    kernel = kernel / xp.sum(kernel)
    return kernel


def _gaussian_filter(img, size: int, sigma: float):
    """Blur an (N, C, H, W) array with a separable Gaussian of width size and standard deviation sigma."""
    # Keep both the kernel and the horizontal and vertical convolutions on the image device.
    xp = backend.get_array_module(img)
    kernel = _gaussian_kernel(size, sigma, xp=xp)
    kernel = kernel.reshape(1, 1, 1, size)  # horizontal
    img = xp.apply_along_axis(lambda m: xp.convolve(m, kernel[0,0,0], mode="same"), 3, img)
    kernel = kernel.transpose(0, 1, 3, 2)      # vertical
    img = xp.apply_along_axis(lambda m: xp.convolve(m, kernel[0,0,:,0], mode="same"), 2, img)
    return img


def _inception_score_split(
    logits: Tensor,
    num_splits: int = 10,
    eps: float = 1e-12
) -> Tuple[float, float, np.ndarray]:
    """
    Split Inception Score.

    Args:
        logits: Tensor of shape (N, C)
        num_splits: number of splits (default 10)
        eps: numeric stabilizer

    Returns:
        mean_IS: float
        std_IS: float
        split_IS: float32 NumPy array of shape (num_splits,)
    """
    x = logits.data
    xp = backend.get_array_module(x)
    N = x.shape[0]

    if N < num_splits:
        raise ValueError("Number of samples must be >= num_splits.")

    # Compute log-softmax ONCE
    log_probs = ops.log_softmax(logits, axis=1, epsilon=eps).data
    probs = xp.exp(log_probs)

    # Split into chunks
    split_size = N // num_splits
    split_scores = []

    for k in range(num_splits):
        start = k * split_size
        end = (k + 1) * split_size

        p_yx = probs[start:end]          # (split_size, C)
        p_y = xp.mean(p_yx, axis=0)      # (C,)
        log_p_y = xp.log(p_y + eps)

        # KL divergence for the split
        kl = xp.sum(p_yx * (log_probs[start:end] - log_p_y[None, :]), axis=1)
        kl_mean = xp.mean(kl)

        split_scores.append(float(xp.exp(kl_mean)))

    split_scores = np.array(split_scores, dtype=np.float32)

    mean_IS = float(np.mean(split_scores))
    std_IS = float(np.std(split_scores))

    return mean_IS, std_IS, split_scores


def _box_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-12):
    """Return pairwise xyxy IoU for (N, 4) and (M, 4) tensors or arrays.

    The (N, M) result is zero for zero union. The eps argument (float,
    default 1e-12) is retained for compatibility and has no effect.
    """
    boxes1 = boxes1.data if isinstance(boxes1, Tensor) else boxes1
    boxes2 = boxes2.data if isinstance(boxes2, Tensor) else boxes2
    xp = backend.get_array_module(boxes1, boxes2)

    if boxes1.size == 0 or boxes2.size == 0:
        return xp.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=xp.float32)

    x11, y11, x12, y12 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    x21, y21, x22, y22 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    # broadcast to (N, M)
    x1 = xp.maximum(x11[:, None], x21[None, :])
    y1 = xp.maximum(y11[:, None], y21[None, :])
    x2 = xp.minimum(x12[:, None], x22[None, :])
    y2 = xp.minimum(y12[:, None], y22[None, :])

    inter_w = xp.clip(x2 - x1, a_min=0, a_max=None)
    inter_h = xp.clip(y2 - y1, a_min=0, a_max=None)
    inter = inter_w * inter_h

    area1 = (x12 - x11) * (y12 - y11)
    area2 = (x22 - x21) * (y22 - y21)

    union = area1[:, None] + area2[None, :] - inter
    # Keep exact threshold matches and avoid dividing by zero on either backend.
    nonempty = union != 0
    return xp.where(nonempty, inter / xp.where(nonempty, union, 1), 0)


def _mean_average_precision(
    pred_boxes: List[Tensor],
    pred_scores: List[Tensor],
    pred_labels: List[Tensor],
    gt_boxes: List[Tensor],
    gt_labels: List[Tensor],
    num_classes: int,
    iou_threshold: float = 0.5,
    eps: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """
    VOC-style mAP@IoU threshold.

    Args:
        pred_boxes:  list of (Pi, 4) tensors or arrays - predicted boxes per image
        pred_scores: list of (Pi,) tensors or arrays - scores per predicted box
        pred_labels: list of (Pi,) tensors or arrays - predicted class ids
        gt_boxes:    list of (Gi, 4) tensors or arrays - ground truth boxes per image
        gt_labels:   list of (Gi,) tensors or arrays - GT class ids
        num_classes: number of classes (int)
        iou_threshold: IoU threshold to consider a prediction TP
        eps: small constant

    Returns:
        mAP: float - mean of per-class AP over classes with at least one GT
        per_class_ap: numpy.ndarray of shape (num_classes,)
    """

    def arrays(items):
        return [item.data if isinstance(item, Tensor) else item for item in items]

    pred_boxes = arrays(pred_boxes)
    pred_scores = arrays(pred_scores)
    pred_labels = arrays(pred_labels)
    gt_boxes = arrays(gt_boxes)
    gt_labels = arrays(gt_labels)
    xp = backend.get_array_module(*pred_boxes, *pred_scores, *pred_labels, *gt_boxes, *gt_labels)
    # Count GT boxes per class
    gt_per_class = xp.zeros(num_classes, dtype=xp.int64)
    for g in gt_labels:
        for c in range(num_classes):
            gt_per_class[c] += xp.sum(g == c)

    per_class_ap = xp.zeros(num_classes, dtype=xp.float32)

    # Process each class independently (one-vs-rest)
    for c in range(num_classes):
        n_gt = int(gt_per_class[c])
        if n_gt == 0:
            # no GT for this class → ignore in mAP
            per_class_ap[c] = 0.0
            continue

        # Collect predictions of class c across all images
        class_preds = []  # list of (score, image_idx, box_tensor)
        for img_idx, (p_boxes, p_scores, p_labels) in enumerate(
            zip(pred_boxes, pred_scores, pred_labels, strict=False)
        ):
            mask = (p_labels == c)
            if xp.any(mask):
                b = p_boxes[mask]
                s = p_scores[mask]
                for j in range(b.shape[0]):
                    class_preds.append((float(s[j]), img_idx, b[j]))

        if len(class_preds) == 0:
            per_class_ap[c] = 0.0
            continue

        # Sort predictions by descending score
        class_preds.sort(key=lambda x: x[0], reverse=True)

        # Build map from image_idx -> GT boxes of class c
        gt_boxes_c = {}
        gt_used_c = {}

        for img_idx, (g_boxes, g_labels) in enumerate(zip(gt_boxes, gt_labels, strict=False)):
            mask = (g_labels == c)
            if xp.any(mask):
                boxes_c = g_boxes[mask]
                gt_boxes_c[img_idx] = boxes_c
                gt_used_c[img_idx] = xp.zeros(boxes_c.shape[0], dtype=bool)

        # Evaluate predictions as TP / FP
        tp = xp.zeros(len(class_preds), dtype=xp.float32)
        fp = xp.zeros(len(class_preds), dtype=xp.float32)

        for i, (_, img_idx, box_pred) in enumerate(class_preds):
            if img_idx not in gt_boxes_c:
                # no GT of this class in this image → FP
                fp[i] = 1.0
                continue

            g_boxes = gt_boxes_c[img_idx]
            used = gt_used_c[img_idx]

            # IoU between this pred and all GT boxes of class c in this image
            ious = _box_iou(box_pred[None, :], g_boxes)[0]  # shape (G,)

            best_iou_idx = int(xp.argmax(ious))
            best_iou = float(ious[best_iou_idx])

            if best_iou >= iou_threshold and not bool(used[best_iou_idx]):
                tp[i] = 1.0
                used[best_iou_idx] = True
            else:
                fp[i] = 1.0

        # cumulative TP / FP
        tp_cum = xp.cumsum(tp)
        fp_cum = xp.cumsum(fp)

        recalls = tp_cum / (n_gt + eps)
        precisions = tp_cum / (tp_cum + fp_cum + eps)

        # AP: integrate precision–recall curve (VOC2010+ style)
        # add sentinel points
        mrec = xp.concatenate([xp.array([0.0]), recalls, xp.array([1.0])])
        mpre = xp.concatenate([xp.array([0.0]), precisions, xp.array([0.0])])

        # precision envelope
        for i in range(mpre.shape[0] - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])

        # sum over recall changes
        idx = xp.where(mrec[1:] != mrec[:-1])[0]
        ap = xp.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
        per_class_ap[c] = float(ap)

    # mAP over classes that actually appear in GT
    valid = gt_per_class > 0
    if xp.any(valid):
        mAP = float(xp.sum(per_class_ap[valid]) / (xp.sum(valid) + eps))
    else:
        mAP = 0.0

    return mAP, backend.to_device(per_class_ap, "cpu")
