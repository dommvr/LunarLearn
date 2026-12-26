import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor

def accuracy(preds: Tensor, targets: Tensor, threshold: float = 0.5) -> float:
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

    Returns:
        float: Accuracy in [0, 1].

    Raises:
        ValueError: If target and predicted class shapes differ after
            converting binary columns or one-hot labels to class indices.
    """
    preds_data = preds.data
    if isinstance(targets, Tensor):
        targets = targets.data
    targets = backend.to_device(targets, backend.device_of(preds_data))

    # ----- Binary classification -----
    if preds_data.ndim == 2 and preds_data.shape[1] == 1:
        pred_labels = (preds_data > threshold).astype(int).reshape(-1)
        targets = targets.reshape(-1).astype(int)

    # ----- Multi-class classification -----
    else:
        pred_labels = preds_data.argmax(axis=1)
        if targets.shape == preds_data.shape:  # one-hot
            targets = targets.argmax(axis=1)

    if targets.shape != pred_labels.shape:
        raise ValueError(
            f"Target shape {targets.shape} must match predicted class shape {pred_labels.shape}."
        )

    correct = (pred_labels == targets).sum()
    return (correct / targets.size).item()