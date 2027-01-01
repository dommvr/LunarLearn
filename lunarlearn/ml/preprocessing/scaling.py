import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, TransformMixin, _check_finite_state, _check_fitted, _check_X, _column_mean,
)
from lunarlearn.core import Tensor



class StandardScaler(Estimator, TransformMixin):
    """
    Standardize features by removing the mean and scaling to unit variance.

    For each feature j:
        X[:, j] <- (X[:, j] - mean_j) / scale_j

    where scale_j = sqrt(mean((X[:, j] - mean_j)^2)) is the standard deviation. It is
    replaced by 1 for a constant feature.

    Parameters
    ----------
    with_mean : bool
        Whether to center data before scaling. Defaults to True.
    with_std : bool
        Whether to scale data to unit variance. Defaults to True.

    Attributes
    ----------
    mean_ : array of shape (n_features,)
        Mean of every feature, or zeros if with_mean=False.
    scale_ : array of shape (n_features,)
        Divisor of every feature, or ones if with_std=False.
    n_features_ : int
        Number of features seen in fit.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        xp = backend.xp
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)

        self.mean_: xp.ndarray | None = None   # (d,)
        self.scale_: xp.ndarray | None = None  # (d,)
        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the mean and the standard deviation of every feature.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        StandardScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity,
            or if the fitted statistics are not finite.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr = _check_X(X)
            n_features = X_arr.shape[1]

            # The standard deviation needs the mean even if transform does not subtract it.
            mean = _column_mean(X_arr)

            if self.with_std:
                X_min, X_max = X_arr.min(axis=0), X_arr.max(axis=0)

                # Dividing by the largest deviation keeps the squares in [0, 1]. Otherwise the
                # squares of numbers near 1e20 or 1e-30 would be inf or 0 in float32.
                largest = xp.maximum(X_max - mean, mean - X_min)
                largest = xp.where(largest == 0, 1, largest)

                # Variance with ddof=0 (population) on a copy of X.T, where every column is
                # contiguous and is summed accurately, see _column_mean.
                scaled = X_arr.T.copy()  # (d, n)
                scaled -= mean[:, None]
                scaled /= largest[:, None]
                # The stored mean is rounded, so the centered data have a small mean e:
                # mean((x - e)^2) = mean(x^2) - e^2.
                e = scaled.mean(axis=1)
                var = (scaled ** 2).mean(axis=1) - e ** 2
                std = largest * xp.sqrt(xp.maximum(var, 0))

                # Equal numbers can have a mean that differs from them by rounding, which
                # gives a tiny std instead of 0. Comparing the extremes is exact. A std up to
                # the relative precision of the dtype means that the values themselves differ
                # only by rounding. Dividing by such a scale would blow up new data.
                constant = X_max == X_min
                constant |= std <= xp.finfo(backend.DTYPE).eps * xp.abs(mean)
                scale = xp.where(constant, 1, std)
            else:
                scale = xp.ones((n_features,), dtype=backend.DTYPE)

            if not self.with_mean:
                mean = xp.zeros((n_features,), dtype=backend.DTYPE)

            _check_finite_state(self, mean_=mean, scale_=scale)
            self.n_features_ = n_features
            self.mean_ = mean.astype(backend.DTYPE, copy=False)
            self.scale_ = scale.astype(backend.DTYPE, copy=False)

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Return (X - mean_) / scale_.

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
            _check_fitted(self, self.mean_)
            X_arr = _check_X(X, self.n_features_)

            X_out = X_arr
            if self.with_mean:
                X_out = X_out - self.mean_[None, :]

            if self.with_std:
                X_out = X_out / self.scale_[None, :]

            if X_out is X_arr:
                X_out = X_arr.copy()  # both steps are off, and X_arr may belong to the user
            return Tensor._from_result(X_out, dtype=backend.DTYPE)

    def inverse_transform(self, X: Tensor) -> Tensor:
        """
        Undo transform: return X * scale_ + mean_.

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
            _check_fitted(self, self.mean_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr

            if self.with_std:
                X_out = X_out * self.scale_[None, :]

            if self.with_mean:
                X_out = X_out + self.mean_[None, :]

            if X_out is X_arr:
                X_out = X_arr.copy()  # both steps are off, and X_arr may belong to the user
            return Tensor._from_result(X_out, dtype=backend.DTYPE)


class MinMaxScaler(Estimator, TransformMixin):
    """
    Transform features by scaling each feature to a given range.

    For each feature j:
        X[:, j] <- X_min + (X[:, j] - data_min_j) * (X_max - X_min) / (data_max_j - data_min_j)

    A constant feature is mapped to the lower end of the range.

    Parameters
    ----------
    feature_range : tuple[float, float]
        Desired output range (min, max) with min < max. Defaults to (0, 1).

    Attributes
    ----------
    data_min_, data_max_ : array of shape (n_features,)
        Minimum and maximum of every feature.
    data_range_ : array of shape (n_features,)
        data_max_ - data_min_, so 0 for a constant feature.
    scale_ : array of shape (n_features,)
        (max - min) / data_range_, with 1 instead of a zero range.
    min_ : array of shape (n_features,)
        Offset min - data_min_ * scale_, so transform computes X * scale_ + min_.
    n_features_ : int
        Number of features seen in fit.

    Raises
    ------
    ValueError
        If feature_range does not have two finite values or min >= max.
    """

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)):
        xp = backend.xp
        if len(feature_range) != 2:
            raise ValueError(f"feature_range must be a tuple (min, max), got {feature_range}.")
        self.feature_range = (float(feature_range[0]), float(feature_range[1]))
        f_min, f_max = self.feature_range
        if not (math.isfinite(f_min) and math.isfinite(f_max) and f_min < f_max):
            raise ValueError(f"feature_range must be finite with min < max, got {feature_range}.")

        self.data_min_: xp.ndarray | None = None   # (d,)
        self.data_max_: xp.ndarray | None = None   # (d,)
        self.data_range_: xp.ndarray | None = None # (d,)
        self.scale_: xp.ndarray | None = None      # (d,)
        self.min_: xp.ndarray | None = None        # (d,)
        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the minimum and the maximum of every feature.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        MinMaxScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity,
            if the fitted ranges, scales or offsets are not finite, or if a nonconstant
            feature has a scale that underflows to zero.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr = _check_X(X)

            data_min = X_arr.min(axis=0)
            data_max = X_arr.max(axis=0)
            data_range = data_max - data_min

            f_min, f_max = self.feature_range
            # Avoid zero division. data_range_ still describes the data and stays 0.
            scale = (f_max - f_min) / xp.where(data_range == 0, 1, data_range)
            min_offset = f_min - data_min * scale

            _check_finite_state(self, data_range_=data_range, scale_=scale, min_=min_offset)
            # Some devices flush subnormal reciprocals to zero, losing the entire feature.
            if xp.any((data_range > 0) & (scale == 0)):
                raise ValueError(
                    "Fitting MinMaxScaler gave zero in scale_ for a nonconstant feature. "
                    "Rescale the data or use float64."
                )
            self.n_features_ = X_arr.shape[1]
            self.data_min_ = data_min.astype(backend.DTYPE, copy=False)
            self.data_max_ = data_max.astype(backend.DTYPE, copy=False)
            self.data_range_ = data_range.astype(backend.DTYPE, copy=False)
            self.scale_ = scale.astype(backend.DTYPE, copy=False)
            self.min_ = min_offset.astype(backend.DTYPE, copy=False)

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Return X * scale_ + min_.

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
            _check_fitted(self, self.scale_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr * self.scale_[None, :] + self.min_[None, :]
            return Tensor._from_result(X_out, dtype=backend.DTYPE)

    def inverse_transform(self, X: Tensor) -> Tensor:
        """
        Undo transform: return (X - min_) / scale_.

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
            _check_fitted(self, self.scale_)
            X_arr = _check_X(X, self.n_features_)
            # undo: X_scaled = X * scale + min  =>  X = (X_scaled - min) / scale
            X_out = (X_arr - self.min_[None, :]) / self.scale_[None, :]
            return Tensor._from_result(X_out, dtype=backend.DTYPE)


class MaxAbsScaler(Estimator, TransformMixin):
    """
    Scale each feature by its maximum absolute value.

    For each feature j:
        X[:, j] <- X[:, j] / max(|X[:, j]|)

    This preserves sparsity patterns (no centering).

    Attributes
    ----------
    max_abs_ : array of shape (n_features,)
        Largest absolute value of every feature, so 0 for a feature of zeros.
    scale_ : array of shape (n_features,)
        Divisor of every feature: max_abs_ with 1 instead of 0.
    n_features_ : int
        Number of features seen in fit.
    """

    def __init__(self):
        xp = backend.xp
        self.max_abs_: xp.ndarray | None = None   # (d,)
        self.scale_: xp.ndarray | None = None     # (d,)
        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the largest absolute value of every feature.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        MaxAbsScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr = _check_X(X)

            max_abs = xp.max(xp.abs(X_arr), axis=0)
            # Avoid zero division. max_abs_ still describes the data and stays 0.
            scale = xp.where(max_abs == 0, 1, max_abs)

            self.n_features_ = X_arr.shape[1]
            self.max_abs_ = max_abs.astype(backend.DTYPE, copy=False)
            self.scale_ = scale.astype(backend.DTYPE, copy=False)

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Return X / scale_.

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
            _check_fitted(self, self.max_abs_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr / self.scale_[None, :]
            return Tensor._from_result(X_out, dtype=backend.DTYPE)

    def inverse_transform(self, X: Tensor) -> Tensor:
        """
        Undo transform: return X * scale_.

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
            _check_fitted(self, self.max_abs_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr * self.scale_[None, :]
            return Tensor._from_result(X_out, dtype=backend.DTYPE)


def _quantile_difference(X_sorted, q, reference):
    """
    Return the q-th percentile of every sorted column (n, d) minus reference (d,).

    The percentile has the position p = q / 100 * (n - 1) and is interpolated linearly
    between the rows floor(p) and floor(p) + 1. Subtracting the reference first keeps
    the digits of float32: near 1e4 the percentile itself would be rounded to 1e-3.
    """
    last = len(X_sorted) - 1
    position = q * last / 100  # multiply first, so that whole positions are exact
    row = int(position)
    low = X_sorted[row] - reference
    high = X_sorted[min(row + 1, last)] - reference
    return low + (position - row) * (high - low)


class RobustScaler(Estimator, TransformMixin):
    """
    Scale features using statistics robust to outliers.

    For each feature j:
        X[:, j] <- (X[:, j] - median_j) / IQR_j

    where IQR_j = q75_j - q25_j, or 1 if both quantiles are equal.

    Parameters
    ----------
    with_centering : bool
        Whether to subtract the median. Defaults to True.
    with_scaling : bool
        Whether to scale by IQR. Defaults to True.
    quantile_range : tuple[float, float]
        Quantile range used to compute IQR (default (25.0, 75.0)).

    Attributes
    ----------
    center_ : array of shape (n_features,)
        Median of every feature, or zeros if with_centering=False.
    scale_ : array of shape (n_features,)
        Divisor of every feature, or ones if with_scaling=False.
    n_features_ : int
        Number of features seen in fit.

    Raises
    ------
    ValueError
        If quantile_range does not satisfy 0 <= q_min < q_max <= 100.
    """

    def __init__(
        self,
        with_centering: bool = True,
        with_scaling: bool = True,
        quantile_range: tuple[float, float] = (25.0, 75.0),
    ):
        xp = backend.xp
        self.with_centering = bool(with_centering)
        self.with_scaling = bool(with_scaling)

        if len(quantile_range) != 2:
            raise ValueError(
                f"quantile_range must be a tuple (q_min, q_max), got {quantile_range}."
            )
        q_min, q_max = quantile_range
        if not (0.0 <= q_min < q_max <= 100.0):
            raise ValueError(
                f"quantile_range must satisfy 0 <= q_min < q_max <= 100, got {quantile_range}."
            )
        self.quantile_range = (float(q_min), float(q_max))

        self.center_: xp.ndarray | None = None   # (d,)
        self.scale_: xp.ndarray | None = None    # (d,)
        self.n_features_: int | None = None

    def fit(self, X: Tensor):
        """
        Compute the median and the quantile range of every feature.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        RobustScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            X_arr = _check_X(X)
            n_features = X_arr.shape[1]

            q_min, q_max = self.quantile_range

            # One sort gives the median and both quantiles. Do not use xp.percentile here:
            # for a matrix (n, 1) and two quantiles CuPy reads outside the array. Its kernel
            # expects the indices (feature, quantile), but CuPy joins them into one index if
            # there is only one feature. The scale was then random.
            X_sorted = xp.sort(X_arr, axis=0)
            median = X_sorted[0] + _quantile_difference(X_sorted, 50, X_sorted[0])
            q_low = _quantile_difference(X_sorted, q_min, median)
            q_high = _quantile_difference(X_sorted, q_max, median)

            iqr = q_high - q_low
            # avoid zero IQR
            iqr = xp.where(iqr == 0, 1.0, iqr)

            if self.with_centering:
                center = median
            else:
                center = xp.zeros((n_features,), dtype=backend.DTYPE)

            if self.with_scaling:
                scale = iqr
            else:
                scale = xp.ones((n_features,), dtype=backend.DTYPE)

            self.n_features_ = n_features
            self.center_ = center.astype(backend.DTYPE, copy=False)
            self.scale_ = scale.astype(backend.DTYPE, copy=False)

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Return (X - center_) / scale_.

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
            _check_fitted(self, self.center_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr

            if self.with_centering:
                X_out = X_out - self.center_[None, :]
            if self.with_scaling:
                X_out = X_out / self.scale_[None, :]

            if X_out is X_arr:
                X_out = X_arr.copy()  # both steps are off, and X_arr may belong to the user
            return Tensor._from_result(X_out, dtype=backend.DTYPE)

    def inverse_transform(self, X: Tensor) -> Tensor:
        """
        Undo transform: return X * scale_ + center_.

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
            _check_fitted(self, self.center_)
            X_arr = _check_X(X, self.n_features_)
            X_out = X_arr

            if self.with_scaling:
                X_out = X_out * self.scale_[None, :]
            if self.with_centering:
                X_out = X_out + self.center_[None, :]

            if X_out is X_arr:
                X_out = X_arr.copy()  # both steps are off, and X_arr may belong to the user
            return Tensor._from_result(X_out, dtype=backend.DTYPE)
