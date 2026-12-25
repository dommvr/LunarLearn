"""Index splits compared with sklearn.model_selection: sizes, class counts and errors.

The drawn indices themselves follow our own generator, so for random splits only their
sizes, class counts and properties are compared. Splits without shuffling must be equal.
"""

import warnings

import numpy as np
import pytest
from sklearn import model_selection as reference

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader import (
    ArrayDataset,
    DataLoader,
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    random_split,
    split_dataset_by_indices,
    train_test_split_indices,
)


def _known(values, issue, failing):
    """Mark the parameters that fail because of a known problem."""
    marks = pytest.mark.xfail(strict=True, reason=issue)
    return [pytest.param(v, marks=marks) if failing(v) else v for v in values]


def _labels(counts, seed=0):
    """Labels 0, 1, ... with the given number of samples per class, in random order."""
    y = np.repeat(np.arange(len(counts)), counts)
    return np.random.RandomState(seed).permutation(y)


def _random_split(y, seed):
    parts = random_split(range(len(y)), [len(y) - 12, 12], random_state=seed)
    return [tuple(np.array(part.indices) for part in parts)]


Y = _labels([20, 12, 8])

# Every public way to draw a split of the samples of y: (y, random_state) -> [(train, test), ...]
RANDOM = {
    "train_test": lambda y, seed: [train_test_split_indices(len(y), 0.3, random_state=seed)],
    "train_test_stratified": lambda y, seed: [
        train_test_split_indices(len(y), 0.3, stratify=y, random_state=seed)
    ],
    "kfold": lambda y, seed: list(KFold(4, shuffle=True, random_state=seed).split(len(y))),
    "stratified_kfold": lambda y, seed: list(
        StratifiedKFold(4, shuffle=True, random_state=seed).split(len(y), y)
    ),
    "shuffle_split": lambda y, seed: list(ShuffleSplit(4, 0.3, random_state=seed).split(len(y))),
    "stratified_shuffle_split": lambda y, seed: list(
        StratifiedShuffleSplit(4, 0.3, random_state=seed).split(len(y), y)
    ),
    "random_split": _random_split,
}
INDEX_SPLITS = [name for name in RANDOM if name != "random_split"]

# The stratified splits: (y, test_size) -> [(train, test), ...]
STRATIFIED = {
    "train_test": lambda y, size: [
        train_test_split_indices(len(y), size, stratify=y, random_state=1)
    ],
    "shuffle_split": lambda y, size: list(
        StratifiedShuffleSplit(3, size, random_state=1).split(len(y), y)
    ),
}


def _assert_same_splits(ours, theirs):
    for a, b in zip(ours, theirs, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


def _same_splits(a, b):
    return all(
        np.array_equal(x, y)
        for s, t in zip(a, b, strict=True)
        for x, y in zip(s, t, strict=True)
    )


# ----------------------------------------------------------------------
# Random generators
# ----------------------------------------------------------------------
def _assert_same_state(before, after):
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize("name", _known(RANDOM, "K-741", lambda name: name != "random_split"))
def test_random_state_keeps_the_global_generator(lunar, name):
    before = np.random.get_state()
    RANDOM[name](Y, 5)
    _assert_same_state(before, np.random.get_state())


@pytest.mark.gpu
@pytest.mark.parametrize("name", _known(RANDOM, "K-741", lambda name: name != "random_split"))
def test_gpu_random_state_keeps_the_global_generators(lunar, gpu, name):
    backend.use_gpu()
    gpu.random.seed(3)
    expected = gpu.asnumpy(gpu.random.random(5))
    gpu.random.seed(3)
    before = np.random.get_state()
    RANDOM[name](Y, 5)
    _assert_same_state(before, np.random.get_state())
    np.testing.assert_array_equal(gpu.asnumpy(gpu.random.random(5)), expected)


@pytest.mark.parametrize("name", RANDOM)
def test_random_state_repeats_the_split(lunar, name):
    first = RANDOM[name](Y, 5)
    np.random.random(3)
    assert _same_splits(first, RANDOM[name](Y, 5))
    assert not _same_splits(first, RANDOM[name](Y, 6))


@pytest.mark.parametrize("name", RANDOM)
def test_global_seed_repeats_the_split(lunar, name):
    backend.set_seed(31)
    first, second = RANDOM[name](Y, None), RANDOM[name](Y, None)
    assert not _same_splits(first, second)
    backend.set_seed(31)
    assert _same_splits(first, RANDOM[name](Y, None))
    assert _same_splits(second, RANDOM[name](Y, None))


@pytest.mark.parametrize("seed", [None, 5])
@pytest.mark.parametrize("name", ["shuffle_split", "stratified_shuffle_split"])
def test_repeated_splits_differ(lunar, name, seed):
    tests = {tuple(np.sort(test).tolist()) for _, test in RANDOM[name](Y, seed)}
    assert len(tests) == 4


# ----------------------------------------------------------------------
# Index arrays and devices
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", _known(INDEX_SPLITS, "K-742", lambda name: name == "shuffle_split"))
def test_indices_are_numpy_int64(lunar, name):
    for split in RANDOM[name](Y, 5):
        for indices in split:
            assert type(indices) is np.ndarray and indices.ndim == 1
            assert indices.dtype == np.int64


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [None, 5])
@pytest.mark.parametrize("name", RANDOM)
@pytest.mark.xfail(strict=True, reason="K-742")
def test_gpu_splits_match_cpu(lunar, gpu, name, seed):
    backend.set_seed(31)
    expected = RANDOM[name](Y, seed)
    backend.use_gpu()
    backend.set_seed(31)
    actual = RANDOM[name](Y, seed)
    for split in actual:
        assert all(type(indices) is np.ndarray for indices in split)
    _assert_same_splits(actual, expected)


def _check_subsets(subsets, sizes, x):
    rows = []
    for subset, size in zip(subsets, sizes, strict=True):
        assert len(subset) == size
        batches = list(DataLoader(subset, batch_size=4, shuffle=False, to_tensor=False))
        inputs = np.concatenate([backend.to_device(a, "cpu") for a, _ in batches])
        labels = np.concatenate([backend.to_device(b, "cpu") for _, b in batches])
        np.testing.assert_array_equal(inputs, x[labels])
        rows.append(labels)
    np.testing.assert_array_equal(np.sort(np.concatenate(rows)), np.arange(len(x)))


def _check_dataset_splits():
    x = np.random.RandomState(0).normal(size=(10, 3)).astype(np.float32)
    dataset = ArrayDataset(x, np.arange(10))
    _check_subsets(random_split(dataset, [7, 3], random_state=2), [7, 3], x)
    indices = train_test_split_indices(10, 0.3, random_state=2)
    _check_subsets(split_dataset_by_indices(dataset, *indices), [7, 3], x)


def test_split_datasets(lunar):
    _check_dataset_splits()


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-742")
def test_gpu_split_datasets(lunar, gpu):
    backend.use_gpu()
    _check_dataset_splits()


@pytest.mark.gpu
@pytest.mark.parametrize("name", INDEX_SPLITS)
@pytest.mark.xfail(strict=True, reason="K-742")
def test_gpu_indices_select_from_arrays_and_tensors(lunar, gpu, name):
    backend.use_gpu()
    values = np.arange(80, dtype=np.float32).reshape(40, 2)
    for split in RANDOM[name](Y, 5):
        for indices in split:
            assert type(indices) is np.ndarray
            rows = gpu.asarray(values)[indices]
            np.testing.assert_array_equal(gpu.asnumpy(rows), values[indices])
            for device in ("cpu", "gpu"):
                tensor = Tensor(values, device=device)[indices]
                assert tensor.device == device
                rows = backend.to_device(tensor.data, "cpu")
                np.testing.assert_array_equal(rows, values[indices])


# ----------------------------------------------------------------------
# Sizes of the training and the test set
# ----------------------------------------------------------------------
def _sizes(split):
    """Sizes of one (train, test) split, or the error that it raises."""
    try:
        train, test = split()
    except ValueError:
        return "ValueError"
    return len(train), len(test)


SAMPLE_COUNTS = (0, 1, 2, 3, 61, 100)
TEST_SIZES = [
    None, 0.1, 0.2, 0.25, 1 / 3, 0.5, 0.99, np.float32(0.2), np.float64(0.07), 1, 5, 60, np.int64(5),
    np.int32(2), 0, -1, 100, 0.0, 1.0, 1.5, -0.2, float("nan"), True,
]


def _rounded_or_bool(size):
    """The old code rounds fractions, rejects np.float32 and takes True as one sample."""
    return size is None or isinstance(size, bool) or 0 < size < 1


@pytest.mark.parametrize("test_size", _known(TEST_SIZES, "K-743", _rounded_or_bool), ids=repr)
def test_train_test_sizes(lunar, test_size):
    # The size rules of train_test_split, which itself does not accept np.float32.
    splitter = reference.ShuffleSplit(1, test_size=0.25 if test_size is None else test_size)
    for n in SAMPLE_COUNTS:
        theirs = _sizes(lambda n=n: next(splitter.split(np.zeros(n))))
        for shuffle in (True, False):
            ours = _sizes(lambda n=n, s=shuffle: train_test_split_indices(n, test_size, shuffle=s))
            assert ours == theirs, f"n_samples={n}, shuffle={shuffle}"


def _wrong_shuffle_split(sizes):
    test_size, train_size = sizes
    if train_size in (0, 100, 1.0, -0.5, 1.5) and train_size is not True:
        return False
    return _rounded_or_bool(test_size)


@pytest.mark.parametrize(
    "sizes",
    _known(
        [(size, None) for size in TEST_SIZES]
        + [
            (None, 0.5), (None, 0.1), (None, 2), (None, np.int64(5)), (None, np.float32(0.7)),
            (0.2, 0.5), (0.2, 0.8), (0.3, 0.05), (5, 0.5), (0.2, 10), (1, 1), (0.1, np.float32(0.2)),
            (0.6, 0.6), (50, 60), (None, 0), (None, 100), (None, 1.0), (None, -0.5), (0.2, 1.5),
            (0.2, True),
        ],
        "K-743",
        _wrong_shuffle_split,
    ),
    ids=repr,
)
def test_shuffle_split_sizes(lunar, sizes):
    test_size, train_size = sizes
    default = 0.25 if test_size is None and train_size is None else test_size
    theirs = reference.ShuffleSplit(2, test_size=default, train_size=train_size)
    for n in SAMPLE_COUNTS:
        ours = _sizes(lambda n=n: list(ShuffleSplit(2, test_size, train_size).split(n))[1])
        expected = _sizes(lambda n=n: list(theirs.split(np.zeros(n)))[1])
        assert ours == expected, f"n_samples={n}"


@pytest.mark.parametrize("n, test_size", [(10, 0.3), (10, 4), (61, 0.1), (7, None)])
@pytest.mark.xfail(strict=True, reason="K-761")
def test_unshuffled_test_set_is_the_end(lunar, n, test_size):
    ours = train_test_split_indices(n, test_size, shuffle=False)
    theirs = reference.train_test_split(np.arange(n), test_size=test_size, shuffle=False)
    _assert_same_splits([ours], [theirs])


@pytest.mark.xfail(strict=True, reason="K-761")
def test_unshuffled_stratified_split_is_rejected(lunar):
    with pytest.raises(ValueError, match="shuffle"):
        train_test_split_indices(len(Y), 0.3, shuffle=False, stratify=Y)


# ----------------------------------------------------------------------
# Stratified train and test sets
# ----------------------------------------------------------------------
def _assert_class_counts(ours, theirs, counts):
    """Compare the class counts of two test sets, where only tied classes may differ.

    A class of n_c samples gets n_c * n_test / n test samples. The samples left after
    rounding down go to the largest remainders, and any class may win a tie for the last one.
    """
    n, n_test = sum(counts), sum(theirs)
    assert sum(ours) == n_test
    quota, remainder = np.divmod(np.asarray(counts) * n_test, n)
    left = n_test - quota.sum()
    ranked = np.sort(remainder)[::-1]
    tied = np.zeros(len(counts), dtype=bool)
    if 0 < left < len(counts) and ranked[left - 1] == ranked[left]:
        tied = remainder == ranked[left]
    np.testing.assert_array_equal(ours[~tied], theirs[~tied])
    assert np.abs(ours - theirs).max() <= 1


CLASS_COUNTS = {
    "balanced-exact": ([20, 20, 20], 0.2),
    "balanced-tied": ([10, 10, 10], 10),
    "three-classes": ([50, 30, 20], 0.25),
    "size-71": ([31, 25, 15], 0.2),
    "rare-class": ([97, 3], 0.1),
    "rare-class-without-test-sample": ([98, 2], 10),
    "many-small": ([2] * 10 + [30], 0.3),
    "many-tied": ([7] * 10, 0.2),
    "remainders": ([13, 11, 7, 5, 3, 2], 0.37),
    "large-test": ([40, 9, 6], 0.8),
    "one-class": ([12], 0.3),
}

WRONG_COUNTS = {
    "balanced-tied", "size-71", "rare-class", "rare-class-without-test-sample", "many-small", "many-tied",
}


@pytest.mark.parametrize("case", _known(CLASS_COUNTS, "K-761", WRONG_COUNTS.__contains__))
@pytest.mark.parametrize("name", STRATIFIED)
def test_stratified_class_counts(lunar, name, case):
    counts, test_size = CLASS_COUNTS[case]
    y = _labels(counts)
    splitter = reference.StratifiedShuffleSplit(1, test_size=test_size, random_state=0)
    _, expected = next(splitter.split(y, y))
    for train, test in STRATIFIED[name](y, test_size):
        # Every sample belongs to exactly one of the two sets.
        np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(y)))
        _assert_class_counts(
            np.bincount(y[test], minlength=len(counts)),
            np.bincount(y[expected], minlength=len(counts)),
            counts,
        )


@pytest.mark.parametrize("name", STRATIFIED)
@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_split_mixes_the_classes(lunar, name):
    """Both sets come in random order, so unshuffled batches still contain all classes."""
    y = np.repeat([0, 1], 50)
    for split in STRATIFIED[name](y, 0.4):
        for indices in split:
            changes = np.count_nonzero(np.diff(y[indices]))
            # Grouped classes change once. In random order about half of the 39 or 59 steps do.
            assert changes > 5


BAD_LABELS = {
    "single-member": ([0] * 9 + [1], 0.3),
    "test-below-classes": ([0, 1, 2, 3] * 5, 3),
    "train-below-classes": ([0, 1, 2, 3] * 5, 17),
    "nan": ([0.0, 1.0] * 5 + [np.nan] * 2, 0.5),
    "inf": ([0.0, 1.0] * 5 + [np.inf] * 2, 0.5),
}


@pytest.mark.parametrize("case", BAD_LABELS)
@pytest.mark.parametrize("name", STRATIFIED)
@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_split_rejects_labels(lunar, name, case):
    y, test_size = BAD_LABELS[case]
    with pytest.raises(ValueError):
        next(reference.StratifiedShuffleSplit(1, test_size=test_size).split(y, y))
    with pytest.raises(ValueError):
        STRATIFIED[name](np.asarray(y), test_size)


STRATIFIED_BY_LABELS = {
    "train_test": lambda n, y: [train_test_split_indices(n, 0.3, stratify=y, random_state=1)],
    "shuffle_split": lambda n, y: list(StratifiedShuffleSplit(2, 0.3, random_state=1).split(n, y)),
    "kfold": lambda n, y: list(StratifiedKFold(3, shuffle=True, random_state=1).split(n, y)),
}


@pytest.mark.parametrize("name", STRATIFIED_BY_LABELS)
@pytest.mark.parametrize(
    "y",
    _known(
        [Y[:-1], Y[:, None], np.where(Y == 0, np.nan, Y), np.where(Y == 0, np.inf, Y)],
        "K-743",
        lambda y: len(y) == len(Y),
    ),
    ids=["length", "two-axes", "nan", "inf"],
)
def test_invalid_label_arrays(lunar, name, y):
    with pytest.raises(ValueError):
        STRATIFIED_BY_LABELS[name](len(Y), y)


LABEL_TYPES = {
    "list": lambda y: y.tolist(),
    "negative": lambda y: y - 5,
    "uint8": lambda y: y.astype(np.uint8),
    "float": lambda y: y * 0.5,
    "text": lambda y: np.array(["a", "b", "c"])[y],
    "tensor": lambda y: Tensor(y, dtype=y.dtype),
}


@pytest.mark.parametrize("name", STRATIFIED_BY_LABELS)
@pytest.mark.parametrize("kind", LABEL_TYPES)
def test_label_types(lunar, name, kind):
    """Only the order of the classes matters, not the values or the type of the labels."""
    split = STRATIFIED_BY_LABELS[name]
    _assert_same_splits(split(len(Y), LABEL_TYPES[kind](Y)), split(len(Y), Y))


@pytest.mark.gpu
@pytest.mark.parametrize("name", STRATIFIED_BY_LABELS)
@pytest.mark.xfail(strict=True, reason="K-742")
def test_gpu_labels(lunar, gpu, name):
    split = STRATIFIED_BY_LABELS[name]
    expected = split(len(Y), Y)
    labels = gpu.asarray(Y)
    # The device of the labels does not have to be the active one.
    for switch in (backend.use_cpu, backend.use_gpu):
        switch()
        for y in (Y, labels, Tensor(labels, dtype=labels.dtype)):
            actual = split(len(Y), y)
            assert all(type(indices) is np.ndarray for pair in actual for indices in pair)
            _assert_same_splits(actual, expected)


# ----------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------
@pytest.mark.parametrize("n, n_splits", [(2, 2), (10, 5), (11, 4), (23, 5), (7, 7)])
def test_kfold(lunar, n, n_splits):
    expected = list(reference.KFold(n_splits).split(np.zeros(n)))
    _assert_same_splits(KFold(n_splits).split(n), expected)
    shuffled = list(KFold(n_splits, shuffle=True, random_state=3).split(n))
    assert [len(test) for _, test in shuffled] == [len(test) for _, test in expected]


FOLD_LABELS = {
    "sorted": (np.repeat([0, 1, 2], [9, 7, 5]), 3),
    "interleaved": (np.tile([2, 0, 1], 8), 5),
    "five-by-six": (np.repeat(np.arange(5), 6), 4),
    "appearance-order": (np.repeat([3, 1, 2, 0], [5, 6, 7, 9]), 4),
    "random": (_labels([17, 12, 9, 5], seed=2), 5),
    "negative": (_labels([8, 11, 6], seed=3) - 2, 3),
}


@pytest.mark.parametrize("case", FOLD_LABELS)
@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_kfold(lunar, case):
    y, n_splits = FOLD_LABELS[case]
    expected = list(reference.StratifiedKFold(n_splits).split(y, y))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _assert_same_splits(StratifiedKFold(n_splits).split(len(y), y), expected)


@pytest.mark.parametrize("case", FOLD_LABELS)
@pytest.mark.xfail(strict=True, reason="K-743")
def test_shuffled_stratified_kfold_counts(lunar, case):
    y, n_splits = FOLD_LABELS[case]
    options = {"shuffle": True, "random_state": 4}
    classes = np.unique(y)
    ours, theirs = (
        [[np.count_nonzero(y[test] == c) for c in classes] for _, test in splits]
        for splits in (
            StratifiedKFold(n_splits, **options).split(len(y), y),
            reference.StratifiedKFold(n_splits, **options).split(y, y),
        )
    )
    assert ours == theirs


@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_kfold_balances_fold_sizes(lunar):
    y = np.repeat(np.arange(5), 6)
    for shuffle in (False, True):
        folds = StratifiedKFold(4, shuffle=shuffle, random_state=0).split(len(y), y)
        assert [len(test) for _, test in folds] == [8, 8, 7, 7]


@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_kfold_with_too_few_samples(lunar):
    y = np.repeat([0, 1], [3, 4])
    for splitter in (StratifiedKFold(5), reference.StratifiedKFold(5)):
        with pytest.raises(ValueError):
            list(splitter.split(len(y) if isinstance(splitter, StratifiedKFold) else y, y))


@pytest.mark.xfail(strict=True, reason="K-743")
def test_stratified_kfold_warns_about_a_small_class(lunar):
    y = np.repeat([0, 1], [10, 3])
    with pytest.warns(UserWarning):
        expected = list(reference.StratifiedKFold(5).split(y, y))
    with pytest.warns(UserWarning, match="5"):
        ours = list(StratifiedKFold(5).split(len(y), y))
    _assert_same_splits(ours, expected)


@pytest.mark.parametrize(
    "splitter", _known([KFold, StratifiedKFold], "K-743", lambda cls: cls is StratifiedKFold)
)
def test_number_of_folds(lunar, splitter):
    for n_splits in (1, 0, -3):
        with pytest.raises(ValueError, match="n_splits"):
            splitter(n_splits)
    args = (3,) if splitter is KFold else (3, np.zeros(3))
    with pytest.raises(ValueError):
        list(splitter(4).split(*args))


@pytest.mark.parametrize("splitter", [ShuffleSplit, StratifiedShuffleSplit])
def test_number_of_shuffle_splits(lunar, splitter):
    with pytest.raises(ValueError, match="n_splits"):
        splitter(0)


# ----------------------------------------------------------------------
# Properties of every split
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", RANDOM)
def test_training_and_test_sets(lunar, name):
    splits = RANDOM[name](Y, 5)
    for train, test in splits:
        np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(Y)))
    if "kfold" in name:
        tests = np.concatenate([test for _, test in splits])
        np.testing.assert_array_equal(np.sort(tests), np.arange(len(Y)))


@pytest.mark.parametrize(
    "name, shuffle",
    [
        ("kfold", False),
        pytest.param("kfold", True, marks=pytest.mark.xfail(strict=True, reason="K-743")),
        pytest.param("stratified_kfold", False, marks=pytest.mark.xfail(strict=True, reason="K-743")),
        pytest.param("stratified_kfold", True, marks=pytest.mark.xfail(strict=True, reason="K-743")),
    ],
)
def test_folds_are_ascending(lunar, name, shuffle):
    if name == "kfold":
        folds = KFold(4, shuffle=shuffle, random_state=2).split(len(Y))
    else:
        folds = StratifiedKFold(4, shuffle=shuffle, random_state=2).split(len(Y), Y)
    for train, test in folds:
        assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)


def test_partial_training_set(lunar):
    for train, test in ShuffleSplit(3, test_size=0.2, train_size=0.5, random_state=0).split(20):
        used = np.concatenate([train, test])
        assert len(np.unique(used)) == len(used) == 14
