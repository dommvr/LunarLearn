import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import ClassifierMixin, _check_X_y, _encode_labels
from lunarlearn.ml.neighbors.base_kneightbors import BaseKNeighbors
from lunarlearn.core import Tensor



class KNNClassifier(BaseKNeighbors, ClassifierMixin):
    """
    k-Nearest Neighbors classifier.

    The k training samples nearest to x vote with equal weights:

        P(c | x) = (number of neighbors with class c) / k.

    See BaseKNeighbors for the distances, their accuracy and the memory they need.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors k, at most the number of training samples. Defaults to 5.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    mean_ : array of shape (n_features,)
        Mean of the training data.
    X_train : Tensor of shape (n_samples, n_features)
        Training data minus mean_.
    y_train : Tensor of shape (n_samples,), int64
        Classes of the training samples as positions in classes_.

    Examples
    --------
    >>> model = KNNClassifier(n_neighbors=3).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(self, n_neighbors: int = 5):
        super().__init__(n_neighbors=n_neighbors)
        self.classes_ = None

    def fit(self, X: Tensor, y: Tensor):
        """
        Store the training data and encode the labels.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is enough.

        Returns
        -------
        KNNClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, or if n_neighbors is below 1 or above the number of samples.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y)
        self._store(X, Tensor._from_result(codes))
        self.classes_ = classes
        return self

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the shares of the classes among the neighbors.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, n_classes)
            Column c belongs to classes_[c].

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        xp = backend.xp
        idx, k = self._kneighbors_indices(X)
        n_query, n_classes = len(idx), len(self.classes_)

        # Number the cells of the matrix (n_query, n_classes) row by row. Every vote is then one
        # number, row * n_classes + class, and bincount counts the votes of all cells at once.
        rows = xp.arange(n_query)[:, None]
        cells = rows * n_classes + self.y_train.data[idx]  # (n_query, k)
        votes = xp.bincount(cells.ravel(), minlength=n_query * n_classes)
        votes = votes.reshape(n_query, n_classes).astype(backend.DTYPE)
        return Tensor._from_result(votes / k)

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the most frequent class among the neighbors, the smallest one in a tie.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,)
            Labels in the dtype of classes_.

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        codes = self.predict_proba(X).data.argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
