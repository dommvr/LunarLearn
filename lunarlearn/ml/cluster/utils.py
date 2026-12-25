import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _squared_distances


def _check_n_clusters(n_clusters, n_samples, name="n_clusters"):
    """Raise ValueError unless 1 <= n_clusters <= n_samples. name is the argument of the user."""
    if not 1 <= n_clusters <= n_samples:
        raise ValueError(
            f"{name} must be between 1 and the number of samples, {n_samples}, got {n_clusters}."
        )


def _shift_threshold(X, tol):
    """
    Return tol * sqrt(mean variance of the features) for centered X of shape (n, d).

    KMeans stops when no center moves farther than this. The threshold has the unit of the data,
    so meters and kilometers need the same number of steps.
    """
    # The mean of every feature is 0, so its variance is the mean of its squares.
    return tol * backend.xp.sqrt((X ** 2).mean())


def _nearest_centers(X, centers):
    """
    Return the index of the nearest center for every sample as int64 (n,), the lowest in a tie.

    X (n, d) and centers (k, d) must be shifted by the mean of the training data, see
    _squared_distances.
    """
    return _squared_distances(X, centers).argmin(axis=1).astype("int64")
