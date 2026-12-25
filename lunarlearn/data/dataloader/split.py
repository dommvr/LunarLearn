from __future__ import annotations

import warnings
from math import ceil, floor
from typing import Iterable, Iterator, Tuple, Optional

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.data.dataloader.utils import _random_generator


# ============================================================
# Helpers. Splits are computed in NumPy, because datasets keep
# their samples on the CPU also when the model is on GPU.
# ============================================================
def _encode_labels(y, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Number the classes in y from 0 in sorted order.

    Returns the class number of every sample, shape (n_samples,), and the number of samples
    in every class, shape (n_classes,). Raises ValueError for another shape, NaN or infinity.
    """
    if isinstance(y, Tensor):
        y = y.data
    y = backend.to_device(y, "cpu")
    if y.shape != (n_samples,):
        raise ValueError(f"Labels must have shape ({n_samples},), one per sample, got {y.shape}.")
    # Only NaN differs from itself. This also finds it in an array of Python objects.
    invalid = ~np.isfinite(y) if y.dtype.kind in "fc" else y != y
    if np.any(invalid):
        raise ValueError("Labels contain NaN or infinity. Remove or relabel these samples.")
    _, codes, counts = np.unique(y, return_inverse=True, return_counts=True)
    return codes, counts


def _check_n_splits(n_splits: int):
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}.")


def _check_size(size, n_samples: int, name: str) -> str:
    """Return 'f' for a fraction in (0, 1) and 'i' for a number of samples in (0, n_samples)."""
    kind = np.asarray(size).dtype.kind
    if kind == "f" and 0 < size < 1:
        return "f"
    if kind in "iu" and 0 < size < n_samples:
        return "i"
    raise ValueError(
        f"{name} must be a fraction in (0, 1) or a number of samples in (0, {n_samples}), "
        f"got {size!r}."
    )


def _split_sizes(n_samples: int, test_size=None, train_size=None) -> Tuple[int, int]:
    """
    Return the numbers of training and test samples, the same as in scikit-learn.

    A fraction of the test set is rounded up and a fraction of the training set down, so the
    two never overlap. A size that is None takes the remaining samples. If both are None,
    test_size is 0.25.
    """
    if test_size is None and train_size is None:
        test_size = 0.25
    # A NumPy integer would change the rounding of a float32 fraction: 100 * 0.2 > 20.
    n_samples = int(n_samples)

    n_test = n_train = None
    test_kind = train_kind = None
    if test_size is not None:
        test_kind = _check_size(test_size, n_samples, "test_size")
        n_test = ceil(test_size * n_samples) if test_kind == "f" else int(test_size)
    if train_size is not None:
        train_kind = _check_size(train_size, n_samples, "train_size")
        n_train = floor(train_size * n_samples) if train_kind == "f" else int(train_size)
    # Rounding could hide this for a few samples: 0.6 and 0.6 of 3 samples give 2 and 1.
    if test_kind == train_kind == "f" and test_size + train_size > 1:
        raise ValueError(
            f"The fractions test_size={test_size} and train_size={train_size} add up to more than 1."
        )

    if n_train is None:
        n_train = n_samples - n_test
    elif n_test is None:
        n_test = n_samples - n_train

    if n_train <= 0 or n_train + n_test > n_samples:
        raise ValueError(
            f"test_size={test_size} and train_size={train_size} give {n_train} training and "
            f"{n_test} test samples, but there are {n_samples} samples and the training set "
            "must not be empty."
        )
    return n_train, n_test


def _allocate_class_counts(class_counts, n_draws: int, rng) -> np.ndarray:
    """
    Divide n_draws samples between the classes in proportion to their sizes.

    Class c should get q_c = n_c * n_draws / n samples. Every class gets floor(q_c), and the
    samples that are still missing go to the classes with the largest remainders. The sum is
    therefore exactly n_draws, and no class is further than 1 from q_c. Integer division
    keeps equal remainders equal, and such ties are broken at random.
    """
    n_samples = class_counts.sum()
    allocated, remainders = np.divmod(class_counts * n_draws, n_samples)
    missing = n_draws - allocated.sum()
    # The sort is stable, so classes with equal remainders stay in random order.
    order = rng.permutation(len(class_counts))
    order = order[np.argsort(-remainders[order], kind="stable")]
    allocated[order[:missing]] += 1
    return allocated


def _group_by_class(codes, rng=None) -> np.ndarray:
    """
    Return the indices of all samples, class after class.

    Within a class the indices are ascending, or in random order if rng is given.
    """
    indices = np.arange(len(codes), dtype=np.int64)
    if rng is not None:
        indices = rng.permutation(indices)
    return indices[np.argsort(codes[indices], kind="stable")]


def _check_stratified_sizes(class_counts, n_train: int, n_test: int):
    if class_counts.min() < 2:
        raise ValueError(
            "A stratified split needs at least 2 samples in every class, but the smallest class "
            "has 1. Remove or merge rare classes."
        )
    n_classes = len(class_counts)
    if min(n_train, n_test) < n_classes:
        raise ValueError(
            f"A stratified split needs at least one training and one test sample per class, got "
            f"{n_train} training and {n_test} test samples for {n_classes} classes."
        )


def _stratified_split(codes, class_counts, n_test: int, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Draw n_test test samples with the class proportions of all samples. The rest is for training."""
    test_counts = _allocate_class_counts(class_counts, n_test, rng)
    order = _group_by_class(codes, rng)
    # The first test_counts[c] samples of the shuffled class c form the test set.
    class_starts = np.cumsum(class_counts) - class_counts
    position = np.arange(len(codes)) - np.repeat(class_starts, class_counts)
    is_test = position < np.repeat(test_counts, class_counts)
    # Shuffle once more, because both parts are still grouped by class.
    return rng.permutation(order[~is_test]), rng.permutation(order[is_test])


def _iterate_folds(folds, n_splits: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield ascending (train_idx, val_idx), given the fold number of every sample."""
    indices = np.arange(len(folds), dtype=np.int64)
    for k in range(n_splits):
        is_val = folds == k
        yield indices[~is_val], indices[is_val]


# ============================================================
# Splits
# ============================================================
def train_test_split_indices(
    n_samples: int,
    test_size: float | int | None = None,
    shuffle: bool = True,
    stratify: Optional[Tensor | np.ndarray | Iterable] = None,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return train/test indices for splitting a dataset of size n_samples.

    This is index-only; you will plug these into your dataloaders. The sizes and the class
    counts are the same as in sklearn.model_selection.train_test_split.

    Parameters
    ----------
    n_samples : int
        Total number of samples, at least 2.
    test_size : float or int or None
        If float: fraction of samples for test in (0, 1). The number of samples is rounded up.
        If int: number of test samples in (0, n_samples).
        If None: default 0.25.
    shuffle : bool
        Whether to shuffle before splitting. If False, the test set is the last n_test samples,
        so for data ordered in time the model is tested on the future. Default True.
    stratify : array-like or Tensor or None
        Labels of shape (n_samples,). If given, both sets keep the class proportions, with a
        difference of at most one sample per class. Requires shuffle=True.
    random_state : int or None
        Seed of a local generator, which leaves the global one unchanged. If None, draw from
        the global NumPy generator, which backend.set_seed controls.

    Returns
    -------
    train_idx : np.ndarray of int64, shape (n_train,)
    test_idx : np.ndarray of int64, shape (n_test,)
        NumPy arrays also when the active backend is GPU. In random order if shuffle=True.

    Raises
    ------
    ValueError
        If a size is out of range or the training set would be empty. With stratify also if
        shuffle=False, labels have another shape or contain NaN or infinity, a class has only
        one sample, or one of the sets has fewer samples than there are classes.

    Examples
    --------
    >>> train_idx, test_idx = train_test_split_indices(10, test_size=0.3, shuffle=False)
    >>> test_idx
    array([7, 8, 9])
    """
    n_train, n_test = _split_sizes(n_samples, test_size)

    if not shuffle:
        if stratify is not None:
            raise ValueError("A stratified split draws samples at random. Use shuffle=True with stratify.")
        indices = np.arange(n_samples, dtype=np.int64)
        return indices[:n_train], indices[n_train:]

    rng = _random_generator(random_state)
    if stratify is None:
        indices = rng.permutation(np.arange(n_samples, dtype=np.int64))
        return indices[n_test:], indices[:n_test]

    codes, class_counts = _encode_labels(stratify, n_samples)
    _check_stratified_sizes(class_counts, n_train, n_test)
    return _stratified_split(codes, class_counts, n_test, rng)


class KFold:
    """
    K-fold cross-validator.

    Splits indices 0..n_samples-1 into K roughly equal folds. The first n_samples % n_splits
    folds have one more sample. Every sample is used for validation exactly once.

    Parameters
    ----------
    n_splits : int
        Number of folds, at least 2.
    shuffle : bool
        Whether to shuffle indices before splitting.
    random_state : int or None
        Seed of a local generator (used only if shuffle=True). If None, draw from the global
        NumPy generator.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None):
        _check_n_splits(n_splits)
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Yield (train_idx, val_idx) for each fold as ascending NumPy int64 arrays.

        Raises ValueError if n_samples < n_splits.
        """
        if n_samples < self.n_splits:
            raise ValueError(f"n_samples must be >= n_splits={self.n_splits}, got {n_samples}.")

        indices = np.arange(n_samples, dtype=np.int64)
        if self.shuffle:
            indices = _random_generator(self.random_state).permutation(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits)
        fold_sizes[: n_samples % self.n_splits] += 1

        # Consecutive blocks of indices go to consecutive folds.
        folds = np.empty(n_samples, dtype=np.int64)
        folds[indices] = np.repeat(np.arange(self.n_splits), fold_sizes)
        yield from _iterate_folds(folds, self.n_splits)


class StratifiedKFold:
    """
    Stratified K-Fold cross-validator.

    Preserves label proportions in each fold. The sizes of the folds, and the numbers of
    samples of one class in the folds, differ by at most 1. Without shuffling the folds are
    the same as in scikit-learn.

    Parameters
    ----------
    n_splits : int
        Number of folds, at least 2.
    shuffle : bool
        Whether to shuffle within each class before assigning to folds.
    random_state : int or None
        Seed of a local generator (used only if shuffle=True). If None, draw from the global
        NumPy generator.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None):
        _check_n_splits(n_splits)
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, n_samples: int, y: Tensor | np.ndarray | Iterable) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Yield (train_idx, val_idx) for each stratified fold as ascending NumPy int64 arrays.

        Parameters
        ----------
        n_samples : int
        y : labels array-like or Tensor of shape (n_samples,)

        Raises
        ------
        ValueError
            If y has another shape or contains NaN or infinity, or if every class has fewer
            than n_splits samples.

        Warns
        -----
        UserWarning
            If some class has fewer than n_splits samples, so it is missing in some folds.
        """
        codes, class_counts = _encode_labels(y, n_samples)
        if np.all(class_counts < self.n_splits):
            raise ValueError(
                f"n_splits={self.n_splits} is greater than the number of samples in every class."
            )
        if class_counts.min() < self.n_splits:
            warnings.warn(
                f"The smallest class has {class_counts.min()} samples, which is less than "
                f"n_splits={self.n_splits}. Some folds will not contain it.",
                UserWarning,
                stacklevel=2,
            )

        # Number the classes in order of their first sample, as scikit-learn does.
        _, first = np.unique(codes, return_index=True)
        codes = np.argsort(np.argsort(first))[codes]

        rng = _random_generator(self.random_state) if self.shuffle else None
        order = _group_by_class(codes, rng)

        # Deal the samples sorted by class to the folds in turn, 0, 1, ..., K-1, 0, 1, ...
        # A class starts where the previous one stopped, so the first folds do not collect
        # the remainders of all classes.
        dealt = np.arange(n_samples) % self.n_splits
        # Within a class, sort the fold numbers, so that each fold takes a block of samples.
        dealt = dealt[np.lexsort((dealt, codes[order]))]
        folds = np.empty(n_samples, dtype=np.int64)
        folds[order] = dealt
        yield from _iterate_folds(folds, self.n_splits)


class ShuffleSplit:
    """
    Random train/test splits for cross-validation.

    Parameters
    ----------
    n_splits : int
        Number of re-shuffling & splitting iterations.
    test_size : float or int or None
        Fraction (rounded up) or number of test samples. If None, all samples outside the
        training set, or 0.25 if train_size is also None.
    train_size : float or int or None
        Fraction (rounded down) or number of training samples. If None, all samples outside
        the test set.
    random_state : int or None
        Seed of one local generator for all splits, so every call of split() repeats the same
        sequence of different splits. If None, draw from the global NumPy generator.
    """

    def __init__(
        self,
        n_splits: int = 5,
        test_size: float | int | None = None,
        train_size: float | int | None = None,
        random_state: Optional[int] = None,
    ):
        if n_splits <= 0:
            raise ValueError(f"n_splits must be positive, got {n_splits}.")
        self.n_splits = int(n_splits)
        self.test_size = test_size
        self.train_size = train_size
        self.random_state = random_state

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Yield (train_idx, test_idx) for each split as NumPy int64 arrays in random order.

        Raises ValueError if a size is out of range or the two sets do not fit in n_samples.
        """
        n_train, n_test = _split_sizes(n_samples, self.test_size, self.train_size)
        rng = _random_generator(self.random_state)
        for _ in range(self.n_splits):
            indices = rng.permutation(np.arange(n_samples, dtype=np.int64))
            yield indices[n_test:n_test + n_train], indices[:n_test]


class StratifiedShuffleSplit:
    """
    Stratified random train/test splits for cross-validation.

    Both sets keep the class proportions, with a difference of at most one sample per class.

    Parameters
    ----------
    n_splits : int
        Number of re-shuffling & splitting iterations.
    test_size : float or int or None
        Fraction (rounded up) or number of test samples. Default 0.25 fraction.
    random_state : int or None
        Seed of one local generator for all splits, so every call of split() repeats the same
        sequence of different splits. If None, draw from the global NumPy generator.
    """

    def __init__(
        self,
        n_splits: int = 5,
        test_size: float | int | None = None,
        random_state: Optional[int] = None,
    ):
        if n_splits <= 0:
            raise ValueError(f"n_splits must be positive, got {n_splits}.")
        self.n_splits = int(n_splits)
        self.test_size = test_size
        self.random_state = random_state

    def split(self, n_samples: int, y: Tensor | np.ndarray | Iterable) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Yield (train_idx, test_idx) for each split as NumPy int64 arrays in random order.

        y holds labels of shape (n_samples,). Raises ValueError for the same sizes and labels
        as train_test_split_indices with stratify.
        """
        n_train, n_test = _split_sizes(n_samples, self.test_size)
        codes, class_counts = _encode_labels(y, n_samples)
        _check_stratified_sizes(class_counts, n_train, n_test)

        rng = _random_generator(self.random_state)
        for _ in range(self.n_splits):
            yield _stratified_split(codes, class_counts, n_test, rng)
