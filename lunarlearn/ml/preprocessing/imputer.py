import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, TransformMixin, _check_finite_state, _check_fitted, _check_X, _mean_scale
from lunarlearn.core import Tensor



class Imputer(Estimator, TransformMixin):
    """
    Simple strategy for imputing missing values (NaNs).

    Parameters
    ----------
    strategy : {"mean", "median", "most_frequent", "constant"}
        Imputation strategy. The statistic of a column ignores its NaNs. Defaults to "mean".
        "most_frequent" takes the smallest of equally frequent values.
    fill_value : float | int | None
        When strategy="constant", this value is used to replace NaNs.
        Ignored otherwise.

    Attributes
    ----------
    statistics_ : array of shape (n_features,)
        Value that replaces NaN in every column. It is 0 for a column without any values,
        unless strategy="constant".
    n_features_ : int
        Number of features seen in fit.
    """

    def __init__(self, strategy: str = "mean", fill_value=None):
        xp = backend.xp
        if strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ValueError(
                "strategy must be one of 'mean', 'median', 'most_frequent', 'constant', "
                f"got {strategy!r}."
            )
        self.strategy = strategy
        self.fill_value = fill_value

        self.statistics_: xp.ndarray | None = None  # (d,)
        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the replacement value of every column.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
            Data in which NaN marks a missing value.

        Returns
        -------
        Imputer
            The fitted transformer.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape or infinity, or if strategy="constant" has no
            fill_value, or if a replacement is not finite.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr = _check_X(X, allow_nan=True)
            n_features = X_arr.shape[1]

            stats = xp.empty((n_features,), dtype=backend.DTYPE)

            if self.strategy == "constant":
                # Fill each feature with the same constant
                if self.fill_value is None:
                    raise ValueError("fill_value must be set when strategy='constant'.")
                stats.fill(self.fill_value)
            else:
                if self.strategy == "mean":
                    # Choose divisors for all features together. Missing entries
                    # contribute no magnitude and stay NaN for the masks below.
                    scale = _mean_scale(xp.where(xp.isnan(X_arr), 0, X_arr).T)
                    X_arr = X_arr / scale
                for j in range(n_features):
                    col = X_arr[:, j]
                    mask = ~xp.isnan(col)
                    if not xp.any(mask):
                        # all values missing, fallback to 0
                        stats[j] = 0.0
                        continue

                    valid = col[mask]

                    if self.strategy == "mean":
                        stats[j] = valid.mean()
                    elif self.strategy == "median":
                        stats[j] = xp.median(valid)
                    elif self.strategy == "most_frequent":
                        # mode via unique + counts
                        uniq, counts = xp.unique(valid, return_counts=True)
                        idx = counts.argmax()
                        stats[j] = uniq[idx]

                if self.strategy == "mean":
                    stats *= scale

            _check_finite_state(self, statistics_=stats)
            self.n_features_ = n_features
            self.statistics_ = stats

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Replace every NaN with the statistic of its column.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features)

        Returns
        -------
        Tensor of shape (n_samples, n_features)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or infinity.
        RuntimeError
            If called before fit, or if X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            _check_fitted(self, self.statistics_)
            X_arr = _check_X(X, self.n_features_, allow_nan=True)

            # One operation for the whole matrix: (d,) broadcasts to (n, d). A loop over the
            # columns with `if xp.any(mask)` would wait for the GPU in every step.
            X_out = xp.where(xp.isnan(X_arr), self.statistics_, X_arr)
            return Tensor._from_result(X_out, dtype=backend.DTYPE)
