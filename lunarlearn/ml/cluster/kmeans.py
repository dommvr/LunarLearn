import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, ClusterMixin, _check_finite_state, _check_fitted, _check_X, _column_mean,
)
from lunarlearn.ml.cluster.utils import (
    _check_n_clusters, _check_spread, _nearest_centers, _shift_threshold,
)
from lunarlearn.ml.naive_bayes.utils import _class_members
from lunarlearn.core import Tensor



class KMeans(Estimator, ClusterMixin):
    """
    K-Means clustering with Lloyd's algorithm.

    It looks for centers c_1, ..., c_k with a small inertia, the sum of the squared distances of
    all samples to their nearest centers:

        inertia = sum_i min_j |x_i - c_j|^2.

    Every iteration assigns the samples to the nearest centers and then moves every center to the
    mean of its samples. Neither step can increase the inertia, but the result is only a local
    minimum that depends on the first centers. A center that has no samples moves to a random
    sample.

    Parameters
    ----------
    n_clusters : int
        Number of clusters, at most the number of samples. Defaults to 8.
    max_iter : int
        Maximum number of iterations for a single run. Defaults to 300.
    tol : float
        Relative tolerance. A run ends when no center moves farther than
        tol * sqrt(mean variance of the features), so the unit of the data does not matter.
        Defaults to 1e-4.
    n_init : int
        Number of runs with different first centers. The run with the lowest inertia is kept.
        Defaults to 10.
    init : str
        'k-means++' picks the first centers one after another, with a probability proportional to
        the squared distance to the nearest center picked before. 'random' picks distinct samples
        with equal probabilities. Defaults to 'k-means++'.

    Attributes
    ----------
    cluster_centers_ : array of shape (n_clusters, n_features)
    labels_ : array of shape (n_samples,), int64
        Index of the nearest center for every training sample.
    inertia_ : float
        Sum of the squared distances of the training samples to these centers.
    mean_ : array of shape (n_features,)
        Mean of the training data. Distances are computed after subtracting it, because the squares
        of numbers far from zero lose the digits of small distances.

    Examples
    --------
    >>> model = KMeans(n_clusters=3).fit(X)
    >>> model.predict(X_new)
    """

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 10,
        init: str = "k-means++",
    ):
        xp = backend.xp
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.init = init

        self.cluster_centers_: xp.ndarray | None = None  # (k, d)
        self.labels_: xp.ndarray | None = None           # (n,)
        self.inertia_: float | None = None               # sum of squared distances
        self.mean_: xp.ndarray | None = None             # (d,)

    def _init_centers_random(self, X_arr: backend.xp.ndarray) -> backend.xp.ndarray:
        """Return n_clusters distinct samples."""
        xp = backend.xp
        idx = xp.random.choice(X_arr.shape[0], size=self.n_clusters, replace=False)
        return X_arr[idx].copy()

    def _init_centers_kmeanspp(self, X_arr: backend.xp.ndarray) -> backend.xp.ndarray:
        """Draw (k, d) centers from (n, d) using D^2 sampling (Arthur and Vassilvitskii, 2007).

        Draw uniformly if all distances vanish. GPU draws use inverse transform sampling
        and can differ from earlier CuPy choice draws with the same seed.
        """
        xp = backend.xp
        n_samples, n_features = X_arr.shape

        centers = xp.empty((self.n_clusters, n_features), dtype=backend.DTYPE)

        # pick first center uniformly
        gpu = backend.get_device() == "gpu"
        if gpu:
            # One uniform variate per remaining center. Only the distances depend on earlier draws.
            # CuPy randint can synchronize during rejection sampling.
            draws = xp.random.random(self.n_clusters)
            first_idx = (draws[0] * n_samples).astype(xp.int64)
            uniform = xp.arange(1, n_samples + 1, dtype=xp.float64)
        else:
            first_idx = xp.random.randint(0, n_samples)
        centers[0] = X_arr[first_idx]

        # squared distances to nearest center
        # start with distance to first center
        diff = X_arr - centers[0][None, :]
        dist_sq = (diff * diff).sum(axis=1)  # (n,)

        for c in range(1, self.n_clusters):
            if gpu:
                # The last cumulative weight is the normalizer. Keep it and the index on
                # the device, skipping zero-weight intervals even when the draw is zero.
                cdf = xp.cumsum(dist_sq, dtype=xp.float64)
                cdf = xp.where(cdf[-1] > 0, cdf, uniform)
                next_idx = xp.searchsorted(cdf, draws[c] * cdf[-1], side="right")
            else:
                # Preserve NumPy's exact normalization and sequence of draws.
                probs = dist_sq.astype(xp.float64)
                dist_sum = float(probs.sum())
                if dist_sum > 0.0:
                    probs /= dist_sum
                else:
                    probs[:] = 1.0 / n_samples
                next_idx = xp.random.choice(n_samples, size=1, p=probs)[0]
            centers[c] = X_arr[next_idx]

            # update distances to nearest center
            diff = X_arr - centers[c][None, :]
            new_dist_sq = (diff * diff).sum(axis=1)
            dist_sq = xp.minimum(dist_sq, new_dist_sq)

        return centers

    def _run_kmeans_single(self, X_arr: backend.xp.ndarray, X_sq: backend.xp.ndarray, mean, threshold):
        """
        Run a single k-means init on centered X and return (centers, labels, inertia).

        X_sq (n, 1) are the squared lengths of the samples, the same in all runs.
        The returned centers belong to the original data, so they include the mean (d,).
        """
        xp = backend.xp
        n_samples = X_arr.shape[0]

        if self.init == "k-means++":
            centers = self._init_centers_kmeanspp(X_arr)
        else:
            centers = self._init_centers_random(X_arr)

        for _ in range(self.max_iter):
            labels = _nearest_centers(X_arr, centers, X_sq)

            # compute new centers
            # One matrix product adds the samples of all clusters: (k, n) @ (n, d) -> (k, d). A
            # mask for every cluster would read all labels k times.
            members, counts = _class_members(labels, self.n_clusters)
            new_centers = members.T @ X_arr / xp.maximum(counts, 1)[:, None]

            for k, count in enumerate(counts.tolist()):  # one read from the GPU
                if count == 0:
                    # empty cluster: reinitialize to random point
                    rand_idx = int(xp.random.randint(0, n_samples))
                    new_centers[k] = X_arr[rand_idx]

            # check center shift
            shift = xp.sqrt(((centers - new_centers) ** 2).sum(axis=1)).max()
            centers = new_centers

            if shift <= threshold:
                break

        # Adding the mean rounds the centers. The labels and the inertia must belong to the rounded
        # centers, because the user and predict see only these.
        stored = centers + mean
        centers = stored - mean
        labels = _nearest_centers(X_arr, centers, X_sq)
        # |x|^2 + |c|^2 - 2 x c is accurate enough to compare centers. The difference x - c gives
        # all digits also for samples close to their center.
        inertia = float(((X_arr - centers[labels]) ** 2).sum())
        return stored, labels, inertia

    def fit(self, X: Tensor):
        """
        Find the centers.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        KMeans
            The fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity, if n_clusters is below 1 or
            above the number of samples, if init is unknown, or if the squared distances are too
            large for the dtype.
        RuntimeError
            If X is on another device than the active backend.
        """
        X = _check_X(X)
        _check_n_clusters(self.n_clusters, len(X))
        if self.init not in ("k-means++", "random"):
            raise ValueError(f"init must be 'k-means++' or 'random', got {self.init!r}.")

        mean = _column_mean(X)
        X = X - mean
        threshold = _shift_threshold(X, self.tol)
        X_sq = (X ** 2).sum(axis=1)[:, None]
        _check_spread(self, X_sq)

        best_inertia = None
        best_centers = None
        best_labels = None

        for _ in range(max(self.n_init, 1)):
            centers, labels, inertia = self._run_kmeans_single(X, X_sq, mean, threshold)
            if best_inertia is None or inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels

        # The centers are means of samples, so only the sum in the inertia can still be infinite.
        _check_finite_state(self, inertia_=best_inertia)
        self.mean_ = mean
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia

        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the index of the nearest center for every sample.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,), int64

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        _check_fitted(self, self.cluster_centers_)
        X = _check_X(X, self.cluster_centers_.shape[1])
        centers = self.cluster_centers_ - self.mean_
        return Tensor._from_result(_nearest_centers(X - self.mean_, centers))
