from numbers import Integral

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    _check_finite, _check_same_length, _to_column, _to_tensor, _whole_numbers,
)

# Number of updates from which row_scatter_add uses a flat index on NumPy. The measured break-even
# is between 512 and 1024.
_MIN_FLAT_SIZE = 1024


def row_scatter_add(arr, idx, updates):
    """Add updates in place along the first axis, accumulating repeated indices.

    Args:
        arr (ndarray): NumPy or CuPy array of shape (N,) or (N, K).
        idx (ndarray): Row indices of shape (M,) on the same device as arr.
        updates (ndarray): Values of shape (M,) or (M, K) on the same device.
    """
    xp = backend.get_array_module(arr)
    # NumPy has a fast loop of add.at only for one-dimensional arrays. Number the entries of arr
    # row by row, so that entry (i, j) is i * K + j, and add single numbers instead of rows.
    # Building this index costs more than it saves for small batches, and always on CuPy.
    if xp is np and arr.ndim == 2 and updates.size >= _MIN_FLAT_SIZE and arr.flags.c_contiguous:
        width = arr.shape[1]
        idx = (idx[:, None] * width + np.arange(width)).reshape(-1)  # (M, K) -> (M * K,)
        arr = arr.reshape(-1)  # a view, so the sums go to the array of the caller
        updates = updates.reshape(-1)
    xp.add.at(arr, idx, updates)


# ======================================================
# Input checks
# ======================================================
def _check_pairs(X, n_users=None, n_items=None):
    """
    Check pairs of identifiers and find the numbers of users and items.

    Identifiers never pass through the dtype of the backend. float32 has no 2**24 + 1 and would
    read it as 2**24, which is another user.

    Parameters
    ----------
    X : Tensor, array or list of shape (n, 2)
        Each row: [user_index, item_index].
    n_users, n_items : int, optional
        Numbers of users and items. By default the largest identifier plus 1.

    Returns
    -------
    users, items : arrays of shape (n,), int64
    n_users, n_items : int

    Raises
    ------
    ValueError
        If X has a wrong shape or no rows, or if an identifier is negative, fractional or not
        below the number of users or items.
    RuntimeError
        If X is on another device than the active backend.
    """
    X = _to_tensor(X).data
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(
            f"X must have shape (n, 2) with one pair [user, item] in every row, got {X.shape}."
        )
    if len(X) == 0:
        raise ValueError(f"X must have at least one pair [user, item], got shape {X.shape}.")
    X = _whole_numbers(X, "Identifiers of users and items")

    # NumPy counts a negative index from the end and CuPy wraps every index around, so a wrong
    # identifier would silently train another user. One read from the GPU brings all four limits.
    xp = backend.xp
    lowest, highest = xp.stack([X.min(axis=0), X.max(axis=0)]).tolist()
    counts = []
    for name, low, high, count in zip(
        ("user", "item"), lowest, highest, (n_users, n_items), strict=True
    ):
        if low < 0:
            raise ValueError(f"Identifiers of {name}s must not be negative, got {low}.")
        if count is not None and high >= count:
            raise ValueError(
                f"Identifiers of {name}s must be below n_{name}s = {count}, got {high}."
            )
        counts.append(high + 1 if count is None else count)

    X = X.astype(xp.int64, copy=False)
    return X[:, 0], X[:, 1], *counts


def _check_ratings(X, y, n_users=None, n_items=None):
    """
    Check the training data of a recommender.

    Parameters
    ----------
    X : Tensor, array or list of shape (n, 2)
    y : Tensor, array or list of shape (n,) or (n, 1)
    n_users, n_items : int, optional
        See _check_pairs.

    Returns
    -------
    users, items : arrays of shape (n,), int64
    ratings : array of shape (n,) of the backend dtype
    n_users, n_items : int

    Raises
    ------
    ValueError
        For the reasons in _check_pairs, or if y has a wrong shape or length, or NaN or infinity.
    RuntimeError
        If X or y is on another device than the active backend.
    """
    users, items, n_users, n_items = _check_pairs(X, n_users, n_items)
    ratings = _to_column(y, "y", backend.DTYPE)
    _check_same_length(len(users), ratings)
    _check_finite(y=ratings)
    return users, items, ratings, n_users, n_items


def _check_batch_size(batch_size):
    """Return batch_size as int or raise ValueError unless it is a positive integer."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    return int(batch_size)


# ======================================================
# Training
# ======================================================
def _init_factors(count, n_factors, std):
    """Draw the first factors (count, n_factors) of users or items from N(0, std^2)."""
    factors = backend.xp.random.normal(0.0, std, size=(count, n_factors))
    return factors.astype(backend.DTYPE)


def _mini_batches(users, items, ratings, batch_size, n_epochs, shuffle):
    """
    Yield (users, items, ratings) of every mini-batch in every epoch.

    An epoch uses every rating once. With n ratings its last batch has the remaining
    n mod batch_size ratings, if batch_size does not divide n.
    """
    xp = backend.xp
    n_ratings = len(ratings)
    epoch = (users, items, ratings)
    for _ in range(n_epochs):
        if shuffle:
            # Put the data in the new order once. Then every batch is a slice, i.e. a view, and
            # not a copy of selected rows.
            order = xp.random.permutation(n_ratings)
            epoch = (users[order], items[order], ratings[order])
        for start in range(0, n_ratings, batch_size):
            batch = slice(start, start + batch_size)
            yield tuple(values[batch] for values in epoch)


# ======================================================
# Predictions
# ======================================================
def _clip_ratings(ratings, min_rating, max_rating):
    """Limit the predictions (n,) to the range of the ratings. None means no limit."""
    xp = backend.xp
    if min_rating is not None:
        ratings = xp.maximum(ratings, min_rating)
    if max_rating is not None:
        ratings = xp.minimum(ratings, max_rating)
    return ratings
