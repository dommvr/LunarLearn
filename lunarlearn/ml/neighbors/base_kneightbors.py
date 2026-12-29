import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, _check_finite_state, _check_fitted, _check_X, _check_X_y, _column_mean, _power_of_two,
    _squared_distances,
)
from lunarlearn.core import Tensor

# A query farther than 2**53 times the size of the training data is equally far from all samples
# even in float64, where the relative precision is 2**-53.
_FAR_EXPONENT = 53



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

    The unit of the features does not matter, also if the squares of the features are outside of
    the range of the dtype. From a query much farther away than the size of the training data all
    samples are equally far.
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
        mean = _column_mean(X)
        # The difference is a new array, so it is also the copy that makes the model independent
        # of later changes to the data of the user.
        centered = X - mean
        _check_finite_state(self, mean_=mean, X_train=centered)
        self.mean_ = mean
        self.X_train = Tensor._from_result(centered)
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
            if centering overflows, or if n_neighbors is below 1 or above the number of samples.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y)
        self._store(X, Tensor(y))  # the constructor copies y
        return self

    @staticmethod
    def _scale(X, X_train):
        """
        Divide queries and training data by a power of two near the largest training value.

        In float32 the square of 1e20 is infinite and the square of 1e-25 is 0. All distances would
        then be equal or NaN. A common factor does not change the order of the distances, and a
        power of two changes only the exponents of the numbers, so there is no new rounding.

        A query can be much larger than the training data. It is moved closer along its direction,
        to about 2^53 times the size of the training data. A common factor chosen for this query
        would turn the squares of all other queries into 0.

        Parameters
        ----------
        X : array of shape (n_queries, d)
        X_train : array of shape (n_samples, d)
            Both minus the mean of the training data.

        Returns
        -------
        X, X_train : arrays of the same shapes
        """
        xp = backend.xp
        # |x| <= max = m * 2^exponent with 1/2 <= m < 1
        _, exponent = xp.frexp(xp.abs(X_train).max())
        _, query_exponents = xp.frexp(xp.abs(X).max(axis=1, keepdims=True))  # (n_queries, 1)
        query_exponents = xp.maximum(exponent, query_exponents - _FAR_EXPONENT)
        return X * _power_of_two(-query_exponents), X_train * _power_of_two(-exponent)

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
        dist_sq = _squared_distances(*self._scale(X, X_train))  # (n_queries, n_samples)

        # The square root does not change the order, so it is not needed. argpartition puts the k
        # smallest numbers first, without sorting all of them.
        idx = xp.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
        return idx, k
