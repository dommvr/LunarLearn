import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, _check_fitted, _check_X, _check_X_y, _column_mean, _squared_distances,
)
from lunarlearn.core import Tensor



class BaseKNeighbors(Estimator):
    """
    Base class for KNN models.

    KNN has no training. fit stores a copy of the data, and a prediction compares every query
    with all training samples by the Euclidean distance.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors to use, at most the number of training samples. Defaults to 5.

    Attributes
    ----------
    mean_ : array of shape (n_features,)
        Mean of the training data.
    X_train : Tensor of shape (n_samples, n_features)
        Training data minus mean_. Centered data have accurate distances also in float32, see
        Notes.
    y_train : Tensor of shape (n_samples,)
        Targets of the training samples.

    Notes
    -----
    Features with a larger scale dominate the distance, so standardize them first. If several
    training samples are equally far from a query, any of them can be chosen.

    A prediction needs an array of n_queries * n_samples distances and one of the same shape with
    indices. Pass many queries in parts if they do not fit in memory.

    The distances are accurate relative to the spread of the training data and not to the size of
    the numbers, so a common offset of all samples does no harm. In float32 neighbors that are
    closer to each other than about 1e-3 of this spread can be mixed up.
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = int(n_neighbors)
        self.mean_ = None  # xp.ndarray, (d,)
        self.X_train: Tensor | None = None
        self.y_train: Tensor | None = None

    def _check_n_neighbors(self, n_train):
        """Raise ValueError unless there are n_neighbors training samples to choose from."""
        if not 1 <= self.n_neighbors <= n_train:
            raise ValueError(
                f"n_neighbors must be between 1 and the number of training samples, {n_train}, "
                f"got {self.n_neighbors}."
            )

    def _store(self, X, y: Tensor):
        """Store checked features (n, d) and targets (n,). y must not share memory with the user."""
        self._check_n_neighbors(len(X))
        self.mean_ = _column_mean(X)
        # The difference is a new array, so it is also the copy that makes the model independent
        # of later changes to the data of the user.
        self.X_train = Tensor._from_result(X - self.mean_)
        self.y_train = y

    def fit(self, X: Tensor, y: Tensor):
        """
        Store the training data.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        BaseKNeighbors
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            or if n_neighbors is below 1 or above the number of samples.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y)
        self._store(X, Tensor(y))  # the constructor copies y
        return self

    def _kneighbors_indices(self, X: Tensor):
        """
        Return the indices of the nearest training samples of every query.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_queries, n_features) or (n_queries,)

        Returns
        -------
        idx : array of shape (n_queries, k), integers
            The k = n_neighbors nearest samples in any order.
        k : int
        """
        xp = backend.xp
        _check_fitted(self, self.X_train)
        X_train = self.X_train.data
        k = self.n_neighbors
        self._check_n_neighbors(len(X_train))  # the attribute can change after fit

        X = _check_X(X, X_train.shape[1]) - self.mean_
        dist_sq = _squared_distances(X, X_train)  # (n_queries, n_samples)

        # The square root does not change the order, so it is not needed. argpartition puts the k
        # smallest numbers first, without sorting all of them.
        idx = xp.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
        return idx, k
