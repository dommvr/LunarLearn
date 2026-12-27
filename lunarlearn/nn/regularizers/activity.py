from lunarlearn.core import ops
from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer, _master_precision


class Activity(ActivityRegularizer):
    """
    Penalize large layer outputs, like Keras' ``activity_regularizer``.

    Set it as ``layer.activity_regularizer``. In each training forward pass
    the layer output A (after its activation) gives

        l1: penalty = lam * mean(|A|)
        l2: penalty = lam * mean(A²)

    with the mean over all elements, batch included (D-127).

    Args:
        lam (float): Regularization strength (default: 1e-4).
        mode (str): 'l1' (default) or 'l2', case-insensitive.
        combine_mode (str): Kept for a common interface with weight
            penalties: 'override' (default) or 'additive'.

    Raises:
        ValueError: If mode is unknown.

    Example:
        >>> layer = Dense(64, activation="relu")
        >>> layer.activity_regularizer = Activity(1e-3, mode="l1")
    """
    def __init__(self, lam=1e-4, mode="l1", combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam
        self.mode = mode.lower()
        if self.mode not in ("l1", "l2"):
            raise ValueError(f"Activity mode must be 'l1' or 'l2', got {mode!r}")

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return lam * mean(|A|) or lam * mean(A²) for the layer output A.

        Under autocast the formula uses master precision (D-236). Remaining
        arguments of the layer call (D-136) are ignored.
        """
        with _master_precision(output) as output:
            if self.mode == "l1":
                return self.lam * ops.mean(ops.abs(output))
            return self.lam * ops.mean(output ** 2)
