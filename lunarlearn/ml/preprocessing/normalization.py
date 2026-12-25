import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, TransformMixin, _check_fitted, _check_X
from lunarlearn.core import Tensor



class Normalizer(Estimator, TransformMixin):
    """
    Normalize samples individually to unit norm.

    For each sample i:
        X[i, :] <- X[i, :] / ||X[i, :]||_norm

    where the norm is sum_j |x_j| for "l1", sqrt(sum_j x_j^2) for "l2" and max_j |x_j| for
    "max". A row of zeros stays zero.

    Parameters
    ----------
    norm : {"l1", "l2", "max"}
        Which norm to use for normalization. Defaults to "l2".

    Attributes
    ----------
    n_features_ : int
        Number of features seen in fit.
    """

    def __init__(self, norm: str = "l2"):
        if norm not in ("l1", "l2", "max"):
            raise ValueError(f"norm must be one of 'l1', 'l2', 'max', got {norm!r}.")
        self.norm = norm

        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Remember the number of features. Rows are normalized independently of each other.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Normalizer
            The fitted transformer.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        with backend.no_grad():
            self.n_features_ = _check_X(X).shape[1]

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Divide every row by its norm.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features)

        Returns
        -------
        Tensor of shape (n_samples, n_features)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            _check_fitted(self, self.n_features_)
            X_arr = _check_X(X, self.n_features_)

            # Divide by the largest absolute value first. All norms scale with the row,
            # ||c x|| = c ||x||, so this does not change the result. Values near 1e-25 or 1e25
            # would otherwise underflow to 0 or overflow to infinity when squared in float32.
            largest = xp.abs(X_arr).max(axis=1, keepdims=True)  # (n, 1)
            # Only a row of zeros has the norm 0. Dividing it by 1 keeps the zeros.
            X_out = X_arr / xp.where(largest == 0, 1, largest)
            if self.norm != "max":
                if self.norm == "l2":
                    norms = xp.sqrt((X_out ** 2).sum(axis=1, keepdims=True))
                else:  # "l1"
                    norms = xp.abs(X_out).sum(axis=1, keepdims=True)
                X_out = X_out / xp.where(norms == 0, 1, norms)

            return Tensor._from_result(X_out, dtype=backend.DTYPE)


class Binarizer(Estimator, TransformMixin):
    """
    Binarize data based on a threshold.

    For each value x:
        x <- 1 if x > threshold else 0

    Parameters
    ----------
    threshold : float
        Values greater than threshold are mapped to 1, others to 0. Defaults to 0.

    Attributes
    ----------
    n_features_ : int
        Number of features seen in fit.
    """

    def __init__(self, threshold: float = 0.0):
        self.threshold = float(threshold)

        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Remember the number of features. The threshold does not depend on the data.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Binarizer
            The fitted transformer.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        with backend.no_grad():
            self.n_features_ = _check_X(X).shape[1]

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Compare every value with the threshold and return 0 or 1.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features)

        Returns
        -------
        Tensor of shape (n_samples, n_features)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X is on another device than the active backend.
        """
        with backend.no_grad():
            _check_fitted(self, self.n_features_)
            X_arr = _check_X(X, self.n_features_)
            X_out = (X_arr > self.threshold).astype(backend.DTYPE)
            return Tensor._from_result(X_out, dtype=backend.DTYPE)
