import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor

def accuracy(preds: Tensor, targets: Tensor, threshold: float = 0.5, axis: int = 1,
             ignore_index: int | None = None) -> float:
    """
    Compute classification accuracy (binary or multi-class).

    This function automatically detects whether the task is binary
    (preds shape (B, 1)) or multi-class (preds shape (B, C)).

    Args:
        preds (Tensor): Model predictions.
            - Binary: shape (B, 1), typically sigmoid output.
            - Multi-class: shape (B, C), or (B, C, ...) for maps.
        targets (Tensor or array): Ground-truth labels.
            - Binary: shape (B,) or (B, 1).
            - Multi-class: shape (B,) with class indices, or (B, C) one-hot or
              class probabilities. Maps retain the trailing spatial dimensions.
              Probabilities count as their most probable class: for the labels
              of mixup and cutmix the class with the larger share.
        threshold (float, optional): Probability threshold for binary
            classification. Default is 0.5.
        axis (int): Class dimension, default 1. Use -1 for (B, T, C)
            logits with (B, T) labels.
        ignore_index (int or None): Omit this label from both counts.
            By default every position counts.

    Returns:
        float: Correct / counted positions, or NaN if none count.

    Raises:
        ValueError: If target and predicted class shapes differ after
            converting binary columns or one-hot labels to class indices.
    """
    correct, count, _ = _accuracy_counts(preds, targets, threshold, axis, ignore_index)
    if ignore_index is None:
        return (correct / count).item()
    xp = backend.get_array_module(preds.data)
    correct, count = backend.to_device(xp.stack((correct, count)), "cpu").tolist()
    return correct / count if count else float("nan")


def _accuracy_counts(preds, targets, threshold, axis, ignore_index):
    """Keep counts on the input device so Trainer can read them with the loss."""
    preds_data = preds.data
    if isinstance(targets, Tensor):
        targets = targets.data
    targets = backend.to_device(targets, backend.device_of(preds_data))

    # ----- Binary classification -----
    if preds_data.ndim == 2 and axis in (1, -1) and preds_data.shape[1] == 1:
        pred_labels = (preds_data > threshold).astype(int).reshape(-1)
        targets = targets.reshape(-1).astype(int)

    # ----- Multi-class classification -----
    else:
        pred_labels = preds_data.argmax(axis=axis)
        if targets.shape == preds_data.shape:  # one-hot
            targets = targets.argmax(axis=axis)

    if targets.shape != pred_labels.shape:
        raise ValueError(
            f"Target shape {targets.shape} must match predicted class shape {pred_labels.shape}."
        )

    matches = pred_labels == targets
    if ignore_index is None:
        return matches.sum(), targets.size, None
    valid = targets != ignore_index
    return (matches & valid).sum(), valid.sum(), valid
