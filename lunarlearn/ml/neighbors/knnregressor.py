from lunarlearn.ml.base import RegressorMixin
from lunarlearn.ml.neighbors.base_kneightbors import BaseKNeighbors
from lunarlearn.core import Tensor



class KNNRegressor(BaseKNeighbors, RegressorMixin):
    """
    k-Nearest Neighbors regressor.

    The prediction is the mean target of the k training samples nearest to x:

        f(x) = 1/k sum_{i in N(x)} y_i.

    See BaseKNeighbors for the distances, their accuracy and the memory they need.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors k, at most the number of training samples. Defaults to 5.

    Attributes
    ----------
    mean_ : array of shape (n_features,)
        Mean of the training data.
    X_train : Tensor of shape (n_samples, n_features)
        Training data minus mean_.
    y_train : Tensor of shape (n_samples,)
        Copy of the targets.

    Examples
    --------
    >>> model = KNNRegressor(n_neighbors=3).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(self, n_neighbors: int = 5):
        super().__init__(n_neighbors=n_neighbors)

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the mean target of the neighbors.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        idx, _ = self._kneighbors_indices(X)
        targets = self.y_train.data[idx]  # (n_samples, k)
        return Tensor._from_result(targets.mean(axis=1))
