import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, ClusterMixin, _check_finite_state, _check_fitted, _check_X, _column_mean,
)
from lunarlearn.ml.cluster.kmeans import KMeans
from lunarlearn.ml.cluster.utils import (
    _check_n_clusters, _check_spread, _nearest_centers, _shift_threshold,
)
from lunarlearn.ml.naive_bayes.utils import _class_members
from lunarlearn.core import Tensor



class MiniBatchKMeans(Estimator, ClusterMixin):
    """
    Mini-Batch K-Means clustering.

    It minimizes the same inertia as KMeans, but every step uses only a random batch. A center is
    the mean of all batch samples assigned to it so far. For m new samples with the sum s and n
    samples before them

        c <- (n c + s) / (n + m),

    so the steps get smaller and the centers settle. A center without samples in the batch does not
    move. One step is much cheaper than in KMeans for many samples, but the inertia is usually a
    few percent higher.

    Parameters
    ----------
    n_clusters : int
        Number of clusters, at most the number of samples. Defaults to 8.
    batch_size : int
        Size of the mini-batches, drawn with replacement. A value above the number of samples is
        reduced to this number. Defaults to 100.
    max_iter : int
        Maximum number of mini-batch updates. Defaults to 100.
    tol : float
        Relative tolerance. Training ends when a batch moves no center farther than
        tol * sqrt(mean variance of the features), so the unit of the data does not matter.
        Defaults to 1e-3.
    init : str
        First centers: 'k-means++' takes the result of up to 10 iterations of KMeans on all samples,
        'random' takes distinct samples. Defaults to 'k-means++'.

    Attributes
    ----------
    cluster_centers_ : array of shape (n_clusters, n_features)
    labels_ : array of shape (n_samples,), int64
        Index of the nearest center for every training sample.
    inertia_ : float
        Sum of the squared distances of the training samples to these centers.
    mean_ : array of shape (n_features,)
        Mean of the training data. Distances are computed after subtracting it, as in KMeans.

    Examples
    --------
    >>> model = MiniBatchKMeans(n_clusters=3, batch_size=256).fit(X)
    >>> model.predict(X_new)
    """

    def __init__(
        self,
        n_clusters: int = 8,
        batch_size: int = 100,
        max_iter: int = 100,
        tol: float = 1e-3,
        init: str = "k-means++",
    ):
        xp = backend.xp
        self.n_clusters = int(n_clusters)
        self.batch_size = int(batch_size)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.init = init

        self.cluster_centers_: xp.ndarray | None = None  # (k, d)
        self.labels_: xp.ndarray | None = None
        self.inertia_: float | None = None
        self.mean_: xp.ndarray | None = None             # (d,)

        self._counts: xp.ndarray | None = None           # (k,)

    def _init_centers(self, X_arr: backend.xp.ndarray) -> backend.xp.ndarray:
        """Return the first centers (k, d) for centered X."""
        xp = backend.xp
        if self.init == "k-means++":
            # reuse KMeans logic
            km = KMeans(
                n_clusters=self.n_clusters,
                max_iter=10,
                tol=1e-4,
                n_init=1,
                init="k-means++",
            )
            # quick init run
            return km.fit(X_arr).cluster_centers_.copy()
        idx = xp.random.choice(X_arr.shape[0], size=self.n_clusters, replace=False)
        return X_arr[idx].copy()

    def fit(self, X: Tensor):
        """
        Find the centers.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        MiniBatchKMeans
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
        xp = backend.xp
        X = _check_X(X)
        n_samples = len(X)
        _check_n_clusters(self.n_clusters, n_samples)
        if self.init not in ("k-means++", "random"):
            raise ValueError(f"init must be 'k-means++' or 'random', got {self.init!r}.")

        mean = _column_mean(X)
        X = X - mean
        _check_spread(self, X ** 2)
        threshold = _shift_threshold(X, self.tol)

        centers = self._init_centers(X)
        counts = xp.zeros((self.n_clusters,), dtype=backend.DTYPE)

        batch_size = min(self.batch_size, n_samples)

        prev_centers = centers.copy()

        for _ in range(self.max_iter):
            # sample a mini-batch
            indices = xp.random.randint(0, n_samples, size=(batch_size,))
            X_batch = X[indices]

            # assign batch to clusters
            labels_batch = _nearest_centers(X_batch, centers)

            # accumulate stats per cluster
            # One matrix product adds the samples of all clusters: (k, b) @ (b, d) -> (k, d)
            members, batch_counts = _class_members(labels_batch, self.n_clusters)
            counts += batch_counts

            # c' = (n c + s) / (n + m) = c + (s - m c) / (n + m)
            # Without samples s = 0 and m = 0, so the center stays exactly the same.
            step = members.T @ X_batch - batch_counts[:, None] * centers
            centers += step / xp.maximum(counts, 1)[:, None]

            # check center movement (optional early stopping)
            shift = xp.sqrt(((centers - prev_centers) ** 2).sum(axis=1)).max()
            prev_centers[...] = centers
            if shift <= threshold:
                break

        # Adding the mean rounds the centers. The labels and the inertia must belong to the rounded
        # centers, because the user and predict see only these.
        stored = centers + mean
        centers = stored - mean
        labels = _nearest_centers(X, centers)
        inertia = float(((X - centers[labels]) ** 2).sum())
        # The centers are means of samples, so only the sum in the inertia can still be infinite.
        _check_finite_state(self, inertia_=inertia)

        self.mean_ = mean
        self.cluster_centers_ = stored
        self.labels_ = labels
        self.inertia_ = inertia
        self._counts = counts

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
