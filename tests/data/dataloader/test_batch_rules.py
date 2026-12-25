"""Rules of samples and batches that the tables of the other modules do not reach.

The order of the samples, the way a batch is read and the type of the samples (NumPy or
Tensor) must not change the result.
"""

import json
import weakref

import numpy as np
import pytest

from lunarlearn.amp.amp import autocast
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader import (
    ArrayDataset,
    AugmentedDataset,
    DataLoader,
    GeneratorDataset,
    JSONLTextDataset,
    LazyDataset,
    MixedDataset,
    SequenceDataset,
    SubsetDataset,
    collate_lm_next_token,
    collate_pad_tokens,
    collate_seq2seq_pad,
    collate_xy_stack,
)
from lunarlearn.data.dataloader.collate import _collate
from tests.data.dataloader.checks import assert_tree, host, int64

IMAGES = np.random.RandomState(0).uniform(0, 100, size=(6, 2, 3, 2)).astype(np.float32)
LABELS = int64([3, 0, 2, 1, 1, 0])
MEAN, STD = [2.0, 50.0], [4.0, 0.5]


def _tensor(value):
    value = np.asarray(value)
    return Tensor(value, dtype=value.dtype)


def _normalized(x, channel=0):
    shape = [1] * x.ndim
    shape[channel] = 2
    return (x.astype(np.float64) - np.reshape(MEAN, shape)) / np.reshape(STD, shape)


# ----------------------------------------------------------------------
# A whole batch taken from the arrays
# ----------------------------------------------------------------------
class OneByOne(ArrayDataset):
    """The same samples, but the changed __getitem__ makes DataLoader read them one by one."""

    def __getitem__(self, index):
        return super().__getitem__(index)


@pytest.mark.parametrize("seed", range(12))
def test_whole_batch_equals_single_samples(device, seed):
    rng = np.random.RandomState(seed)
    dtypes = [np.bool_, np.int8, np.uint16, np.int32, np.float16, np.float64]
    n = rng.randint(3, 30)
    x = rng.uniform(0, 90, size=(n, 2, 3)[: rng.randint(1, 4)]).astype(dtypes[rng.randint(6)])
    y = rng.randint(0, 2, size=n).astype(dtypes[rng.randint(6)])
    levels = [rng.randint(-n, n, size=n) for _ in range(rng.randint(0, 3))]
    to_tensor = bool(seed % 2)
    size = int(rng.randint(1, n + 2))

    batches = []
    for cls in (ArrayDataset, OneByOne):
        dataset = cls(x, y, to_tensor=to_tensor)
        for indices in levels:
            dataset = SubsetDataset(dataset, indices)
        batches.append(list(DataLoader(dataset, size, shuffle=False, to_tensor=False)))
    order = np.arange(n)
    for indices in reversed(levels):
        order = indices[order]
    slices = [order[start : start + size] for start in range(0, n, size)]
    expected = [(x[rows], y[rows]) for rows in slices]
    for actual in batches:
        assert_tree(actual, expected, device=device, tensor=to_tensor)


@pytest.mark.parametrize("subset", [False, True], ids=["array", "subset"])
def test_custom_collate_gets_the_samples_of_an_array_dataset(lunar, subset):
    received = []

    def collate(samples):
        received.extend(samples)
        return len(samples)

    dataset = ArrayDataset(IMAGES, LABELS)
    if subset:
        dataset = SubsetDataset(dataset, range(6))
    loader = DataLoader(dataset, 4, shuffle=False, to_tensor=False, collate_fn=collate)
    assert [int(size) for size in loader] == [4, 2]
    assert_tree(received, list(zip(IMAGES, LABELS, strict=True)))


def test_string_labels_of_an_array_dataset_stay_a_list(device):
    names = ["cat", "dog", "cat", "owl", "dog", "cat"]
    (batch,) = DataLoader(ArrayDataset(IMAGES, names), 6, shuffle=False, to_tensor=False)
    images, labels = batch
    assert_tree(images, IMAGES, device=device)
    assert type(labels) is list and labels == names


def test_batches_have_the_native_byte_order(device):
    """Files often store big-endian numbers, which CuPy cannot use."""
    dataset = ArrayDataset(IMAGES.astype(">f4"), LABELS.astype(">i8"))
    (batch,) = DataLoader(dataset, 6, shuffle=False, to_tensor=False)
    assert all(field.dtype.isnative for field in batch)
    assert_tree(batch, (IMAGES, LABELS), device=device)


def test_subset_of_a_list(lunar):
    """The wrapped dataset can be any object with __len__ and __getitem__."""
    samples = list(zip(IMAGES, LABELS, strict=True))
    (batch,) = DataLoader(SubsetDataset(samples, [4, 1]), shuffle=False, to_tensor=False)
    assert_tree(batch, (IMAGES[[4, 1]], LABELS[[4, 1]]))


def test_subset_converts_the_batch(device):
    dataset = SubsetDataset(ArrayDataset(IMAGES, LABELS), [4, 1], to_tensor=True)
    (batch,) = DataLoader(dataset, shuffle=False, to_tensor=False)
    assert_tree(batch, (IMAGES[[4, 1]], LABELS[[4, 1]]), device=device, tensor=True)


@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "normalized"])
@pytest.mark.parametrize("source", ["array", "single", "stream"])
def test_previous_batches_are_released(device, source, normalize):
    """Only the current batch may stay in memory, which matters most on the GPU."""
    dataset = ArrayDataset(IMAGES, LABELS)
    if source == "single":
        dataset = OneByOne(IMAGES, LABELS)
    elif source == "stream":
        dataset = GeneratorDataset(lambda: zip(IMAGES, LABELS, strict=True))
    batches = []
    # The raw batch is the collated array itself, so a reference kept to it is visible too.
    options = {"normalize": True, "mean": MEAN, "std": STD} if normalize else {}
    for images, _ in DataLoader(dataset, 2, to_tensor=False, **options):
        batches.append(weakref.ref(images))
        assert sum(batch() is not None for batch in batches) == 1
    assert len(batches) == 3


# ----------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------
@pytest.mark.parametrize("channel_dim", [2, -2])
def test_channel_axis_outside_the_features(lunar, channel_dim):
    """For a batch (2, 2) axis -2 holds the samples, so the shapes would fit."""
    loader = DataLoader(
        ArrayDataset(np.eye(2), [0, 1]), normalize=True, mean=MEAN, std=STD, channel_dim=channel_dim
    )
    with pytest.raises(ValueError, match="channel_dim"):
        next(iter(loader))


@pytest.mark.parametrize("fields", [tuple, list])
def test_input_with_several_fields_is_not_normalized_silently(lunar, fields):
    samples = [(fields([image, image]), 0) for image in IMAGES]
    with pytest.raises(ValueError, match="normalize=True"):
        next(iter(DataLoader(samples, normalize=True, mean=MEAN, std=STD)))


@pytest.mark.parametrize("stack", [np.array, lambda rows: list(map(np.array, rows))], ids=["array", "list"])
def test_list_input_converted_by_a_custom_collate(lunar, stack):
    """Lists of numbers are fine if the function turns them into arrays."""

    def collate(samples):
        return stack([x for x, _ in samples]), np.array([y for _, y in samples])

    samples = [([1.0, 2.0], 0), ([3.0, 4.0], 1)]
    loader = DataLoader(
        samples, shuffle=False, to_tensor=False, collate_fn=collate, normalize=True, mean=MEAN, std=STD
    )
    (batch,) = loader
    np.testing.assert_allclose(batch[0], _normalized(np.array([[1, 2], [3, 4]]), 1))
    np.testing.assert_array_equal(batch[1], [0, 1])


@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
def test_custom_collate_of_single_arrays(device, tensor):
    """A list of images has no fields, but in a tuple only the first field is the input."""
    images = [IMAGES[0], IMAGES[1][:, :2]]
    samples = [_tensor(image) for image in images] if tensor else images
    options = {"shuffle": False, "normalize": True, "mean": MEAN, "std": STD}
    (batch,) = DataLoader(samples, collate_fn=list, **options)
    for actual, image in zip(batch, images, strict=True):
        assert isinstance(actual, Tensor)
        np.testing.assert_allclose(host(actual), _normalized(image), rtol=1e-5)

    def with_sizes(batch):
        return list(batch), np.array([image.shape[1] for image in batch])

    ((batch, sizes),) = DataLoader(samples, collate_fn=with_sizes, **options)
    for actual, image in zip(batch, images, strict=True):
        np.testing.assert_allclose(host(actual), _normalized(image), rtol=1e-5)
    np.testing.assert_array_equal(host(sizes), [3, 2])


def test_stream_as_the_source_of_statistics(lunar):
    stream = GeneratorDataset(lambda: iter(IMAGES), length=6)
    with pytest.raises(ValueError, match="mean and std"):
        DataLoader(ArrayDataset(IMAGES, LABELS), normalize=True, stats_from=stream)


def test_channel_axis_is_ignored_without_normalization(lunar):
    (batch,) = DataLoader(ArrayDataset(IMAGES, LABELS), shuffle=False, to_tensor=False, channel_dim=0)
    assert_tree(batch, (IMAGES, LABELS))


@pytest.mark.gpu
def test_gpu_statistics_follow_the_dtype(lunar, gpu):
    """These values are exact in both dtypes, so only the dtype tells that the copy is old."""
    backend.use_gpu()
    loader = DataLoader(ArrayDataset(IMAGES, LABELS), shuffle=False, normalize=True, mean=MEAN, std=STD)
    for dtype in ("float64", "float32"):
        backend.set_dtype(dtype)
        ((images, _),) = loader
        assert images.dtype == dtype
        np.testing.assert_allclose(host(images), _normalized(IMAGES, 1), rtol=1e-5)


@pytest.mark.gpu
def test_gpu_statistics_are_copied_once(lunar, gpu, monkeypatch):
    backend.use_gpu()
    copies = []
    to_device = backend.to_device

    def counted(array, device, *args, **kwargs):
        if device == "gpu" and np.shape(array) == (2,):
            copies.append(array)
        return to_device(array, device, *args, **kwargs)

    monkeypatch.setattr(backend, "to_device", counted)
    loader = DataLoader(IMAGES, 1, normalize=True, mean=MEAN, std=STD)
    assert len(list(loader)) == len(list(loader)) == 6
    assert len(copies) == 2  # mean and std


# ----------------------------------------------------------------------
# Collate
# ----------------------------------------------------------------------
ROW = np.array([1.0, 2.0])
TENSOR = _tensor(ROW)


@pytest.mark.parametrize(
    "samples, stacked",
    [
        ([1, 2.5], np.array([1, 2.5])),
        ([np.array(1.5), 2], np.array([1.5, 2])),
        ([np.float32(1), np.array(2, np.float32)], np.array([1, 2], np.float32)),
        ([1, "a"], None),
        ([np.float32(1), np.str_("a")], None),
        ([ROW, TENSOR], None),
        ([ROW, {"x": 1}], None),
        ([ROW, "a"], None),
        ([(1, 2), {"x": 1}], None),
        ([(1, 2), 3], None),
    ],
    ids=["int_float", "array_int", "scalar_array", "int_str", "numpy_str", "array_tensor",
         "array_dict", "array_str", "tuple_dict", "tuple_int"],
)  # fmt: skip
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_samples_do_not_depend_on_their_order(lunar, samples, stacked, reverse):
    """Numbers are stacked in a common dtype. Samples of different kinds stay in a list."""
    step = -1 if reverse else 1
    batch = _collate(samples[::step])
    if stacked is None:
        assert type(batch) is list
        assert all(a is b for a, b in zip(batch, samples[::step], strict=True))
    else:
        assert_tree(batch, stacked[::step])


def test_errors_of_stacking_are_not_hidden(lunar):
    """Equal shapes, but no common dtype. Only different shapes may give a list."""
    with pytest.raises(TypeError):
        _collate([np.array([1.5]), np.array(["2020-01-01"], dtype="datetime64[D]")])


@pytest.mark.gpu
def test_tensor_batch_keeps_its_dtype_inside_autocast(lunar, gpu):
    backend.use_gpu()
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    with autocast():
        batch = _collate([_tensor(image) for image in IMAGES])
    assert_tree(batch, IMAGES, device="gpu", tensor=True)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize(
    "function, first, second",
    [
        (collate_lm_next_token, "input_ids", "labels"),
        (collate_seq2seq_pad, "src", "tgt"),
        (collate_pad_tokens, "input_ids", "label"),
    ],
    ids=["lm", "seq2seq", "pad_tokens"],
)
def test_one_tensor_makes_a_list(lunar, function, first, second, position):
    samples = [{first: [1, 2], second: [3, 4]}, {first: [5, 6], second: [7, 8]}]
    ids = samples[position][first] = _tensor([1, 2])
    out = function(samples)
    names = {"src": "src_ids", "tgt": "tgt_ids", "label": "labels"}
    column, other = out[names.get(first, first)], out[names.get(second, second)]
    assert type(column) is list and column[position] is ids
    np.testing.assert_array_equal(column[1 - position], samples[1 - position][first])
    assert other == [sample[second] for sample in samples]


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("field", [0, 1])
def test_one_tensor_makes_lists_in_xy_stack(lunar, field, position):
    samples = [[ROW, 1], [ROW, 2]]
    samples[position][field] = TENSOR
    xs, ys = collate_xy_stack([tuple(sample) for sample in samples])
    for column, i in ((xs, 0), (ys, 1)):
        assert type(column) is list
        assert all(a is sample[i] for a, sample in zip(column, samples, strict=True))


def test_xy_stack_keeps_strings_and_none(lunar):
    xs, ys = collate_xy_stack([(ROW, "a"), (None, "bc")])
    assert xs[0] is ROW and xs[1] is None
    assert type(ys) is list and ys == ["a", "bc"]


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([True, False], int64([1, 0])),
        (list(np.array([2, 1], np.int32)), int64([2, 1])),
        (list(np.eye(2, dtype=np.uint8)), np.eye(2, dtype=np.uint8)),
    ],
    ids=["bool", "int32", "one_hot"],
)
def test_pad_tokens_label_dtypes(lunar, labels, expected):
    batch = [{"input_ids": [1], "label": label} for label in labels]
    assert_tree(collate_pad_tokens(batch)["labels"], expected)


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------
def test_numpy_boolean_becomes_a_tensor(lunar):
    dataset = AugmentedDataset(ArrayDataset(IMAGES, LABELS > 0), to_tensor=True)
    assert_tree(dataset[1], (IMAGES[1], np.array(False)), tensor=True)


@pytest.mark.parametrize("label", [-1, 3])
def test_one_hot_error_names_the_label_and_the_range(lunar, label):
    dataset = SequenceDataset([[1]], [label], one_hot=True, num_classes=3)
    with pytest.raises(ValueError, match=rf"\[0, 3\), got {label}"):
        dataset[0]


class Ordinals:
    def encode(self, text):
        return [ord(char) for char in text]


def test_jsonl_rows_without_a_text_key(lunar, tmp_path):
    """text_key=None returns the full rows, and only rows with a label get a one-hot one."""
    rows = [{"body": "a", "label": 1}, {"body": "b"}]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    dataset = JSONLTextDataset(str(path), text_key=None, tokenizer=Ordinals(), one_hot=True)
    assert_tree(dataset[0], {"body": "a", "label": np.array([0.0, 1.0])})
    assert dataset[1] == {"body": "b"}


def test_mixed_dataset_rejects_an_infinite_weight(lunar):
    with pytest.raises(ValueError, match="sampling_probs"):
        MixedDataset([[1], [2]], [np.inf, 1])


def test_fractional_index_is_an_error(lunar):
    with pytest.raises(TypeError):
        LazyDataset(lambda i: i, 3)[1.5]
