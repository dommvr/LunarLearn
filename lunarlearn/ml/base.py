import math
import operator
from abc import ABC, abstractmethod
from functools import reduce

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.tensor import ensure_tensor
from lunarlearn.train.metrics import R2Score


# ======================================================
# Input checks shared by all estimators
# ======================================================
def _to_tensor(values, name="X", dtype=None):
    """
    Convert user data to a tensor on the active device.

    Parameters
    ----------
    values : Tensor, NumPy or CuPy array, or nested list
        NumPy arrays and lists are host data and go to the active device. Tensors and CuPy
        arrays are never moved between devices.
    name : str
        Name of the argument in error messages.
    dtype : dtype, optional
        Dtype of a new tensor. By default the data keep their own dtype, because float32
        would merge the labels 2**24 and 2**24 + 1. A Tensor is returned unchanged.

    Returns
    -------
    Tensor
        The data. It may be the tensor of the user, so never write to it.

    Raises
    ------
    ValueError
        If the data are not real numbers, e.g. text.
    RuntimeError
        If the data are on another device than the active backend.
    """
    if isinstance(values, (Tensor, Parameter)):
        values = ensure_tensor(values)
    elif not backend.is_array(values):
        values = np.asarray(values)
    if values.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numbers, got dtype {values.dtype}.")

    tensor = ensure_tensor(values, dtype=values.dtype if dtype is None else dtype)
    device = backend.get_device()
    if tensor.device != device:
        raise RuntimeError(
            f"{name} is on {tensor.device}, but the active backend uses {device}. "
            f"Move the data with Tensor.to('{device}') or call use_{tensor.device}() before fit."
        )
    return tensor


def _to_column(values, name, dtype=None):
    """Convert one value per sample, (n,) or (n, 1), to an array (n,). See _check_column."""
    array = _to_tensor(values, name, dtype).data
    if array.ndim not in (1, 2) or (array.ndim == 2 and array.shape[1] != 1):
        # Flattening (n, k) would silently give k * n targets.
        raise ValueError(f"{name} must have shape (n,) or (n, 1), got {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} must have at least one sample, got shape {array.shape}.")
    array = array.reshape(-1)
    return array if dtype is None else array.astype(dtype, copy=False)


def _to_matrix(X, n_features=None):
    """Convert features to a matrix (n, d) of the backend dtype. See _check_X."""
    X = _to_tensor(X, "X", backend.DTYPE).data
    shape = X.shape
    if X.ndim == 1:
        X = X.reshape(-1, 1)  # (n,) -> (n, 1), one feature
    if X.ndim != 2:
        raise ValueError(f"X must have shape (n, d) or (n,), got {shape}.")
    if X.size == 0:
        raise ValueError(f"X must have at least one sample and one feature, got shape {shape}.")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"X must have {n_features} features, as in fit, got {X.shape[1]} (shape {shape}). "
            "A vector (n,) holds n samples of one feature. Pass a single sample as (1, d)."
        )
    return X.astype(backend.DTYPE, copy=False)


def _check_finite(allow_nan=False, **arrays):
    """Raise ValueError if an array has NaN (unless allowed) or infinity. Keywords name the arrays."""
    xp = backend.xp

    def is_valid(array):
        return (~xp.isinf(array) if allow_nan else xp.isfinite(array)).all()

    # Integers are always finite.
    arrays = {name: array for name, array in arrays.items() if array.dtype.kind == "f"}
    if not arrays:
        return
    # An `if` on a GPU array waits for the GPU and copies the value to the host. Joining the
    # results on the device first needs one such read for X and y together. Only an error
    # needs more reads, to find the array to blame.
    if reduce(operator.and_, map(is_valid, arrays.values())):
        return
    for name, array in arrays.items():
        if not is_valid(array):
            found = "infinity" if allow_nan else "NaN, infinity"
            raise ValueError(
                f"{name} contains {found} or a value too large for {array.dtype}. "
                "Remove or replace these values before calling the estimator."
            )


def _check_finite_state(estimator, **arrays):
    """
    Raise ValueError if a part of a new model has NaN or infinity.

    The input can be finite and the model still infinite: the squares of features near 1e20 are
    near 1e40, while float32 ends at 3.4e38, and gradient descent with a step that is too long
    moves farther from the minimum in every step. Such a model would give NaN or always the same
    class without any error.

    fit calls this function before it sets any attribute, so after the error a new estimator is
    still not fitted and an estimator fitted before keeps its model. One call reads one value
    from the GPU.

    Parameters
    ----------
    estimator : Estimator
        Its class name goes to the error message.
    **arrays : array or float
        Parts of the model. Keywords are the names of the attributes for the error message, which
        names the first wrong one.
    """
    xp = backend.xp

    def is_finite(value):
        # A Python number is already on the host.
        return math.isfinite(value) if isinstance(value, float) else xp.isfinite(value).all()

    finite = [is_finite(array) for array in arrays.values()]
    if reduce(operator.and_, finite):  # one read for all arrays, see _check_finite
        return
    wrong = next(name for name, ok in zip(arrays, finite, strict=True) if not ok)
    raise ValueError(
        f"Fitting {type(estimator).__name__} gave NaN or infinity in {wrong}, so the new model was "
        "rejected. Scale the data, e.g. with StandardScaler, use a smaller lr if the training "
        "has one, or use float64."
    )


def _check_X(X, n_features=None, allow_nan=False):
    """
    Check features and convert them to a matrix of the backend dtype.

    One call reads one value from the GPU, see _check_finite.

    Parameters
    ----------
    X : Tensor, array or list of shape (n, d) or (n,)
        A vector is one feature, like (n, 1).
    n_features : int, optional
        Number of features seen in fit. Leave it out in fit.
    allow_nan : bool
        Whether NaN marks a missing value. Infinity is never allowed.

    Returns
    -------
    array of shape (n, d)
        Constant data without a graph. It may share memory with X, so never write to it.

    Raises
    ------
    ValueError
        If X has a wrong shape, no data, another number of features, or NaN or infinity.
    RuntimeError
        If X is on another device than the active backend.
    """
    X = _to_matrix(X, n_features)
    _check_finite(allow_nan, X=X)
    return X


def _check_column(values, name="y"):
    """
    Check one value per sample, e.g. labels, and convert the values to a vector.

    Parameters
    ----------
    values : Tensor, array or list of shape (n,) or (n, 1)
    name : str
        Name of the argument in error messages.

    Returns
    -------
    array of shape (n,)
        The values in their own dtype. It may share memory with the input, so never write to it.

    Raises
    ------
    ValueError
        If the values have a wrong shape, no data, or NaN or infinity.
    RuntimeError
        If the values are on another device than the active backend.
    """
    array = _to_column(values, name)
    _check_finite(**{name: array})
    return array


def _check_same_length(n_samples, values, name="y"):
    """Raise ValueError unless there is one value, e.g. a target, for every sample of X."""
    if len(values) != n_samples:
        raise ValueError(
            f"X and {name} must have the same number of samples, "
            f"got {n_samples} and {len(values)}."
        )


def _check_X_y(X, y, labels=False):
    """
    Check the training data of a supervised estimator.

    Both arrays need only one read from the GPU, see _check_finite.

    Parameters
    ----------
    X : Tensor, array or list of shape (n, d) or (n,)
    y : Tensor, array or list of shape (n,) or (n, 1)
    labels : bool
        If True, y keeps its dtype for _encode_labels. If False, y has the backend dtype.

    Returns
    -------
    X : array of shape (n, d)
    y : array of shape (n,)
        Constant data without a graph. They may share memory with the input.

    Raises
    ------
    ValueError
        If X or y has a wrong shape, no data, or NaN or infinity, or their lengths differ.
    RuntimeError
        If X or y is on another device than the active backend.
    """
    X = _to_matrix(X)
    y = _to_column(y, "y", None if labels else backend.DTYPE)
    _check_same_length(len(X), y)
    _check_finite(X=X, y=y)
    return X, y


def _check_fitted(estimator, state):
    """
    Check that the estimator is fitted and that its state is on the active device.

    Parameters
    ----------
    estimator : Estimator
        Its class name goes to the error messages.
    state : array, Tensor, Parameter or other value
        An attribute that fit sets and that is None before. Prefer an array: plain numbers
        and lists are on no device, so they cannot show where the model is.

    Raises
    ------
    RuntimeError
        If state is None, or if it is on another device than the active backend.
    """
    name = type(estimator).__name__
    if state is None:
        raise RuntimeError(f"{name} is not fitted. Call {name}.fit before this method.")

    if isinstance(state, (Tensor, Parameter)):
        state = state.data
    device = backend.get_device()
    if backend.is_array(state) and backend.device_of(state) != device:
        fitted_on = backend.device_of(state)
        raise RuntimeError(
            f"{name} was fitted on {fitted_on}, but the active backend uses {device}. "
            f"Call use_{fitted_on}() before this method or fit the model again on {device}."
        )


# ======================================================
# Labels and categories
# ======================================================
def _whole_numbers(values, name="Labels"):
    """
    Return integers unchanged and whole floats as int64.

    Fractions and floats outside the range of int64 raise ValueError.
    """
    if values.dtype.kind != "f":
        return values
    xp = backend.xp
    # The conversion would turn all numbers outside the range of int64 into the same integer.
    limit = xp.float64(2.0**63)  # as float64, because float16 ends at 65504
    wrong = (values != xp.rint(values)) | (xp.abs(values) >= limit)
    if wrong.any():
        value = values[wrong][0].item()
        if abs(value) >= limit:
            raise ValueError(f"{name} must fit in int64, so below 2**63 in size, got {value}.")
        raise ValueError(f"{name} must be whole numbers, got {value}.")
    return values.astype(xp.int64)


def _find_categories(values, categories):
    """
    Return the index of every value (n,) in the sorted categories (C,) as int64.

    Raises ValueError for a value that is not a category.
    """
    xp = backend.xp
    # searchsorted gives the place where the value would keep the order. This is the index of
    # a known value, but a number between two categories gets the index of the next one, and a
    # number above all of them gets C. Clip C before indexing (NumPy raises IndexError and CuPy
    # wraps around), then compare: only a known value is equal to its category.
    index = xp.minimum(xp.searchsorted(categories, values), len(categories) - 1)
    unknown = categories[index] != values
    if unknown.any():
        raise ValueError(
            f"Found unknown category {values[unknown][0].item()}. "
            f"fit has seen {len(categories)} categories from {categories[0].item()} "
            f"to {categories[-1].item()}."
        )
    return index.astype(xp.int64)


def _encode_labels(y, classes=None):
    """
    Encode whole-number labels as 0, ..., C - 1 in the order of the sorted classes.

    Parameters
    ----------
    y : array of shape (n,)
        Labels from _check_X_y(..., labels=True) or _check_column. Whole floats become int64.
    classes : array of shape (C,), optional
        Classes from an earlier call. By default they are the distinct labels in y.

    Returns
    -------
    classes : array of shape (C,)
        Sorted classes in the dtype of the labels, so classes[codes] restores y.
    codes : array of shape (n,), int64

    Raises
    ------
    ValueError
        If a label is fractional or is not in the given classes.
    """
    xp = backend.xp
    y = _whole_numbers(y)
    if classes is None:
        classes = xp.unique(y)
        return classes, xp.searchsorted(classes, y).astype(xp.int64)
    return classes, _find_categories(y, classes)


# ======================================================
# Statistics
# ======================================================
def _mean_scale(columns):
    """Return one power-of-two divisor per row before summing its n values."""
    xp = backend.xp
    n = columns.shape[-1]
    # Leave room for n terms and for the second pass over deviations
    # up to twice the original magnitude. Ordinary rows stay unchanged.
    divisor = 1 << (n.bit_length() + 1)
    limit = xp.finfo(columns.dtype).max / divisor
    large = (columns.max(axis=-1) > limit) | (columns.min(axis=-1) < -limit)
    return xp.where(large, divisor, 1).astype(columns.dtype)


def _column_mean(X):
    """
    Return the mean of every column of X (n, d) as an array (d,), also for large offsets.

    NumPy uses accurate pairwise summation only along the fast axis of memory. Along axis 0
    of a row-major matrix it adds the rows one after another. The partial sum of 2 million
    numbers near 1e4 reaches 2e10, where neighboring float32 values differ by 2048, so every
    new row is rounded to a multiple of this step and the errors add up. In a copy of X.T
    every column is contiguous, and the error no longer grows with the number of samples.

    The second pass removes the rounding error of the first one. With m0 = mean(X), exactly

        mean(X) = m0 + mean(X - m0),

    and the differences are small, so their sum and its rounding errors are small too.
    Without it, the mean of a long constant column would differ from the constant.
    """
    columns = X.T.copy()  # (d, n), a copy because the next step changes it in place
    scale = _mean_scale(columns)
    columns /= scale[:, None]
    m0 = columns.mean(axis=1)
    columns -= m0[:, None]
    return (m0 + columns.mean(axis=1)) * scale


# ======================================================
# Distances
# ======================================================
def _power_of_two(exponents):
    """
    Return 2^exponents in the backend dtype, limited to its normal numbers.

    Multiplication by a power of two changes only the exponent of a number, so it adds no rounding.
    It is also much faster than ldexp for every element of a matrix. In float32 the limits are
    2^-126 and 2^127. Subnormal numbers go down to 2^-149, and after scaling by 2^127 they are at
    least 2^-22, so their squares are normal numbers.

    Parameters
    ----------
    exponents : integer array

    Returns
    -------
    array of the same shape
    """
    xp = backend.xp
    info = xp.finfo(backend.DTYPE)
    exponents = xp.clip(exponents, info.minexp, info.maxexp - 1)
    return xp.ldexp(xp.ones(exponents.shape, dtype=backend.DTYPE), exponents)


def _squared_distances(X, C, C_sq=None):
    """
    Return the squared Euclidean distances of all pairs of rows, for centered data.

    The formula |x - c|^2 = |x|^2 + |c|^2 - 2 x c needs one matrix product and the result
    (n, m). Subtracting the rows directly would need an array (n, m, d).

    The formula subtracts numbers of the size |x|^2, so its error is about u (|x|^2 + |c|^2),
    where u is the relative precision, 6e-8 in float32. Far from zero this is more than the
    distance itself: for points near 1e4 with 3 features the squares are near 3e8, where
    neighboring float32 numbers differ by 32. A distance does not change if the same vector is
    subtracted from both points, so the caller first subtracts the mean of the training data
    from X and C. The error is then small compared with the squared spread of the data. Only
    points closer to each other than about 1e-3 of this spread cannot be ordered in float32.

    Parameters
    ----------
    X : array of shape (n, d)
    C : array of shape (m, d)
        Both have the same dtype and were shifted by the same vector.
    C_sq : array of shape (m,), optional
        Squared row norms of C. By default they are computed here.

    Returns
    -------
    array of shape (n, m)
        Entry (i, j) is the squared distance of X[i] and C[j], never below 0.
    """
    xp = backend.xp
    # Operations in place, because the result can take most of the memory of a GPU.
    distances = X @ C.T  # (n, m)
    distances *= -2
    distances += (X**2).sum(axis=1)[:, None]
    if C_sq is None:
        C_sq = (C**2).sum(axis=1)
    distances += C_sq
    return xp.maximum(distances, 0, out=distances)  # rounding can give a value below 0


# ======================================================
# Base class and mixins
# ======================================================
class Estimator(ABC):
    """
    Base estimator with sklearn-like interface.

    Subclasses implement fit, which returns the estimator, and predict or transform. Data may
    be tensors, NumPy or CuPy arrays, or lists. They are constants: no graph is recorded.
    """

    @abstractmethod
    def fit(self, X, y=None):
        """Learn from X of shape (n, d) and optional targets y of shape (n,). Return self."""
        raise NotImplementedError

    def predict(self, X):
        """Return one prediction for every row of X of shape (n, d)."""
        raise NotImplementedError


class RegressorMixin:
    """Mixin adding a default score method for regressors."""

    def score(self, X, y):
        """
        Return the coefficient of determination of the predictions,

            R^2 = 1 - sum((y - y_pred)^2) / sum((y - mean(y))^2).

        Parameters
        ----------
        X : Tensor, array or list of shape (n, d) or (n,)
        y : Tensor, array or list of shape (n,) or (n, 1)

        Returns
        -------
        float
            1 for exact predictions, 0 for a constant prediction equal to mean(y). For
            constant y it is 1 if the predictions are exact and 0 otherwise.

        Raises
        ------
        ValueError
            If y has a wrong shape or length, or NaN or infinity.
        RuntimeError
            If y is on another device than the active backend.
        """
        y = _check_column(y)
        y_pred = self.predict(_to_tensor(X)).data
        _check_same_length(len(y_pred), y)
        return R2Score()(y_pred, y)


class ClassifierMixin:
    """Mixin adding a default score method for classifiers."""

    def score(self, X, y):
        """
        Return the accuracy, the fraction of samples with the correct class.

        Parameters
        ----------
        X : Tensor, array or list of shape (n, d) or (n,)
        y : Tensor, array or list of shape (n,) or (n, 1)
            Whole-number labels, also negative or with gaps.

        Returns
        -------
        float
            Accuracy in [0, 1].

        Raises
        ------
        ValueError
            If y has a wrong shape or length, fractional labels, or NaN or infinity.
        RuntimeError
            If y is on another device than the active backend.
        """
        y = _whole_numbers(_check_column(y))
        y_pred = self.predict(_to_tensor(X)).data
        _check_same_length(len(y_pred), y)
        # The Accuracy metric needs class scores or labels 0, ..., C - 1. Here classes are
        # arbitrary integers, and equality is all that accuracy needs.
        return float((y_pred.reshape(-1) == y).mean())


class ClusterMixin:
    """Mixin adding fit_predict for clustering."""

    def fit_predict(self, X, y=None, **fit_params):
        """
        Fit on X of shape (n, d) and return the cluster of every sample as a Tensor (n,).

        y is ignored. It exists so that all estimators can be called in the same way.
        """
        X = _to_tensor(X)  # convert only once, without rounding identifiers to float32
        return self.fit(X, **fit_params).predict(X)


class TransformMixin:
    """
    Mixin for estimators that implement transform.

    Provides:
    - fit_transform(X, y=None, **fit_params)
    """

    def fit_transform(self, X, y=None, **fit_params):
        """
        Fit on X and return transform(X).

        Parameters
        ----------
        X : Tensor, array or list of shape (n, d) or (n,)
        y : Tensor, array or list of shape (n,), optional
            Targets for fit, e.g. classes for LDA.
        **fit_params
            Other keyword arguments of fit.

        Returns
        -------
        Tensor
            The transformed training data.

        Raises
        ------
        TypeError
            If y is given, but fit does not use targets.
        """
        # Convert only once. The data keep their dtype, because LabelEncoder needs exact labels.
        X = _to_tensor(X)
        if y is not None:
            fit_params["y"] = y  # the fit of most transformers has no such argument
        self.fit(X, **fit_params)
        return self.transform(X)
