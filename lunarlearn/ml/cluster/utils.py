import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _check_finite_state, _squared_distances


def _check_n_clusters(n_clusters, n_samples, name="n_clusters"):
    """Raise ValueError unless 1 <= n_clusters <= n_samples. name is the argument of the user."""
    if not 1 <= n_clusters <= n_samples:
        raise ValueError(
            f"{name} must be between 1 and the number of samples, {n_samples}, got {n_clusters}."
        )


def _check_spread(estimator, squares, name="inertia_"):
    """
    Raise ValueError if squared distances between the centered samples can be infinite.

    squares holds x_ij^2 of all entries or |x_i|^2 of all samples, and name is the attribute for
    the error message.

    This must happen before the first centers are drawn: k-means++ uses probabilities
    proportional to the squared distances, and inf / inf is NaN. Later the labels would be wrong
    without any error, because infinite distances cannot be compared.

    The means of samples are never farther from 0 than the farthest sample, so for a sample x and
    a center c

        |x - c|^2 <= 2 |x|^2 + 2 |c|^2 <= 4 max_i |x_i|^2 <= 4 sum_i |x_i|^2.

    One number therefore limits all distances and also the threshold of _shift_threshold. The sum
    itself is the inertia of a single cluster and n_samples - 1 times the trace of the covariance.
    """
    _check_finite_state(estimator, **{name: 4 * squares.sum()})


def _shift_threshold(X, tol):
    """
    Return tol * sqrt(mean variance of the features) for centered X of shape (n, d).

    KMeans stops when no center moves farther than this. The threshold has the unit of the data,
    so meters and kilometers need the same number of steps.
    """
    # The mean of every feature is 0, so its variance is the mean of its squares.
    return tol * backend.xp.sqrt((X ** 2).mean())


def _nearest_centers(X, centers, X_sq=None):
    """
    Return the index of the nearest center for every sample as int64 (n,), the lowest in a tie.

    Parameters
    ----------
    X : array of shape (n, d)
    centers : array of shape (k, d)
        Both must be shifted by the mean of the training data, see _squared_distances.
    X_sq : array of shape (n, 1), optional
        |x|^2 of every sample. It does not change between the iterations of KMeans, so computing
        it once saves a pass over X in every step.
    """
    if X_sq is None:
        distances = _squared_distances(X, centers)
    else:
        # The same formula, |x - c|^2 = |x|^2 + |c|^2 - 2 x c. Rounding can give a value below 0
        # for samples equal to a center. With 0 instead, equal centers stay a tie.
        distances = X @ centers.T  # (n, k)
        distances *= -2
        distances += X_sq
        distances += (centers ** 2).sum(axis=1)
        distances = backend.xp.maximum(distances, 0, out=distances)
    return distances.argmin(axis=1).astype("int64")
