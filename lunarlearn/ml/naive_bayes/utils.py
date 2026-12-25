import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor

# scikit-learn uses the same limit (force_alpha=False).
_MIN_ALPHA = 1e-10


def _class_members(codes, n_classes):
    """
    Return who belongs to which class, in the form needed for sums over classes.

    Parameters
    ----------
    codes : array of shape (n,)
        Encoded labels 0, ..., n_classes - 1.
    n_classes : int

    Returns
    -------
    Y : array of shape (n, n_classes)
        1 if the sample belongs to the class and 0 otherwise. The matrix product Y.T @ X adds the
        rows of X separately for every class, with the result (n_classes, d).
    counts : array of shape (n_classes,)
        Number of samples of every class, at least 1. Both arrays have the backend dtype.
    """
    xp = backend.xp
    Y = (codes[:, None] == xp.arange(n_classes)).astype(backend.DTYPE)
    counts = xp.bincount(codes, minlength=n_classes).astype(backend.DTYPE)
    return Y, counts


def _smoothing(alpha):
    """
    Return alpha, but at least 1e-10. A negative number raises ValueError.

    With alpha = 0 a feature that never occurs in a class has the probability 0. Its logarithm is
    -inf, and a sample without the feature then gives 0 * (-inf) = NaN.
    """
    if not alpha >= 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    return max(alpha, _MIN_ALPHA)


def _posterior(joint):
    """
    Turn log P(x, k) into P(k | x) = P(x, k) / sum_c P(x, c).

    Parameters
    ----------
    joint : array of shape (n, n_classes)
        Joint log-likelihoods, often below -1000, where exp gives 0.

    Returns
    -------
    Tensor of shape (n, n_classes)
        Every row has the sum 1.
    """
    xp = backend.xp
    # Dividing all P(x, c) of a row by the largest one does not change the ratio. The largest
    # term becomes exp(0) = 1, so the sum is at least 1 and never 0.
    terms = xp.exp(joint - joint.max(axis=1, keepdims=True))
    return Tensor._from_result(terms / terms.sum(axis=1, keepdims=True))
