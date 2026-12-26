import math

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _check_column, _check_same_length


def _resolve_max_features(n_features: int, max_features):
    """
    Resolve max_features spec into an integer m in [1, n_features].

    max_features can be (numbers of NumPy work like numbers of Python):
      - None: use all features
      - int >= 1: that many features, or all of them if there are fewer
      - float in (0, 1]: fraction of features
      - "sqrt": sqrt(n_features)
      - "log2": log2(n_features)

    Raises ValueError for a number out of range or an unknown string, and TypeError for
    another type.
    """
    if max_features is None:
        m = n_features
    elif isinstance(max_features, (int, np.integer)):
        m = int(max_features)
        if m < 1:
            raise ValueError(f"max_features must be at least 1 if it is an integer, got {m}.")
    elif isinstance(max_features, (float, np.floating)):
        fraction = float(max_features)
        if not (0.0 < fraction <= 1.0):
            raise ValueError(
                f"max_features must be in (0, 1] if it is a fraction, got {fraction}."
            )
        m = int(fraction * n_features)
    elif isinstance(max_features, str):
        key = max_features.lower()
        if key == "sqrt":
            m = int(math.sqrt(n_features))
        elif key == "log2":
            m = int(math.log2(n_features))
        else:
            raise ValueError(f"Unsupported max_features string: {max_features}")
    else:
        raise TypeError(f"Unsupported type for max_features: {type(max_features)}")

    m = max(1, min(m, n_features))
    return m


def _check_sample_weight(sample_weight, n_samples):
    """
    Check the weights of the samples and scale them to the range [0, 1).

    Parameters
    ----------
    sample_weight : Tensor, array or list of shape (n,) or (n, 1), or None
    n_samples : int
        Number of samples in X.

    Returns
    -------
    array of shape (n,) or None
        New array of the backend dtype, or None without weights.

    Raises
    ------
    ValueError
        If the weights have a wrong shape or length, NaN or infinity, a negative value, or if
        all of them are 0.
    RuntimeError
        If the weights are on another device than the active backend.
    """
    if sample_weight is None:
        return None
    xp = backend.xp
    weights = _check_column(sample_weight, "sample_weight")
    _check_same_length(n_samples, weights, "sample_weight")
    weights = weights.astype(xp.float64)
    smallest, largest = xp.stack([weights.min(), weights.max()]).tolist()
    if smallest < 0:
        raise ValueError(f"sample_weight must not be negative, got {smallest}.")
    if largest == 0:
        raise ValueError("sample_weight must have a positive sum, but all weights are 0.")
    # Only the ratios of the weights matter. Without scaling, 1e-50 would become 0 in float32
    # and the sum of weights near 1e308 would overflow. A power of two changes only the
    # exponents, so whole weights still have exact sums.
    _, exponent = math.frexp(largest)
    return xp.ldexp(weights, -exponent).astype(backend.DTYPE)


def _left_and_right_sums(values):
    """
    Return the sums on both sides of every cut of the last axis, two arrays (..., n - 1).

    Cut i separates the elements 0, ..., i from i + 1, ..., n - 1. The right sums are added from
    the end and not computed as total - left. If the last samples have tiny weights, this
    difference would keep only rounding errors, and it could even be 0, which is a divisor.
    """
    xp = backend.xp
    left = xp.cumsum(values, axis=-1)[..., :-1]
    right = xp.cumsum(values[..., ::-1], axis=-1)[..., ::-1][..., 1:]
    return left, right


def _threshold_between(lower: float, upper: float) -> float:
    """
    Return a threshold t of the backend dtype with lower <= t < upper, if possible the midpoint.

    Samples with x <= t go left, so t = upper would send both values to the left. This happens
    if no number of the dtype lies between them: the midpoint rounds to one of the two, to the
    one with an even last digit. The sum can also overflow. In both cases t = lower.
    """
    threshold = float(np.dtype(backend.DTYPE).type(0.5 * (lower + upper)))
    return threshold if lower <= threshold < upper else lower


def _normalize_importances(importances):
    """Divide a NumPy array (d,) by its sum. Zeros, e.g. of a tree without a split, stay zeros."""
    total = importances.sum()
    return importances / total if total > 0 else np.zeros_like(importances)


class _TreeNode:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "value")

    def __init__(self,
                 is_leaf: bool = True,
                 feature: int | None = None,
                 threshold: float | None = None,
                 left: "_TreeNode | None" = None,
                 right: "_TreeNode | None" = None,
                 value=None):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value # classifier: probs (C,), regressor: scalar
