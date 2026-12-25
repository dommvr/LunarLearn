"""Collate functions compared with batches assembled in the test from the raw samples.

Collate runs on the host. On the GPU backend the same cases must still give NumPy batches,
which DataLoader then moves (D-173).
"""

import copy
from collections import OrderedDict, namedtuple

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data import dataloader
from lunarlearn.data.dataloader import (
    DataLoader,
    DictDataset,
    PackedSequenceDataset,
    TextFileDataset,
    collate_clip,
    collate_detection,
    collate_lm_next_token,
    collate_pad_fields,
    collate_pad_tokens,
    collate_segmentation,
    collate_seq2seq_pad,
    collate_tracking,
    collate_video,
    collate_xy_stack,
)
from lunarlearn.data.dataloader.collate import _collate
from lunarlearn.data.dataloader.utils import _to_tensor_tree, to_backend
from tests.data.dataloader.checks import assert_tree, host, int64, known

Pair = namedtuple("Pair", "image label")


def _pad(sequences, pad_id=0):
    """Reference padding: every row is the sequence and pad_id up to the longest one."""
    longest = max(len(row) for row in sequences)
    ids = [list(row) + [pad_id] * (longest - len(row)) for row in sequences]
    mask = [[1] * len(row) + [0] * (longest - len(row)) for row in sequences]
    shape = (len(sequences), longest)
    return int64(ids).reshape(shape), int64(mask).reshape(shape)


def _lengths(sequences):
    return int64([len(row) for row in sequences])


def _random_sequences(seed, n=6):
    """Sequences of 0 to 7 tokens, at least one of them empty and one not."""
    rng = np.random.RandomState(seed)
    lengths = [0, 7, *rng.randint(0, 8, size=n - 2)]
    return [rng.randint(1, 50, size=length).tolist() for length in rng.permutation(lengths)]


def _array(shape, dtype=np.float32, seed=0):
    return np.random.RandomState(seed).uniform(0, 200, size=shape).astype(dtype)


# ----------------------------------------------------------------------
# Default collate
# ----------------------------------------------------------------------
IMAGES = _array((3, 2, 4))
RAGGED = [_array((2, n)) for n in (3, 4, 5)]
F16 = np.float16

# name -> samples, reference batch
DEFAULT = {
    "arrays": (list(IMAGES), IMAGES),
    "uint8": (list(IMAGES.astype(np.uint8)), IMAGES.astype(np.uint8)),
    "float16": (list(IMAGES.astype(F16)), IMAGES.astype(F16)),
    "arrays_without_axes": ([np.array(i, dtype=np.int32) for i in (3, 1)], np.array([3, 1], np.int32)),
    "different_shapes": (RAGGED, RAGGED),
    "integers": ([3, 1, 2], int64([3, 1, 2])),
    "floats": ([0.5, 1.5], np.array([0.5, 1.5])),
    "booleans": ([True, False], np.array([True, False])),
    "numpy_scalars": ([F16(0.5), F16(2)], np.array([0.5, 2], F16)),
    "strings": (["a", "bc"], ["a", "bc"]),
    "none": ([None, None], [None, None]),
    "none_first": ([None, 1], [None, 1]),
    "none_later_array": ([IMAGES[0], None], [IMAGES[0], None]),
    "none_later_string": (["a", None], ["a", None]),
    "other_objects": ([{1}, {2}], [{1}, {2}]),
    "tuples": ([(IMAGES[i], i, str(i)) for i in range(3)], (IMAGES, int64([0, 1, 2]), ["0", "1", "2"])),
    "lists_are_fields": ([[IMAGES[i], i] for i in range(3)], [IMAGES, int64([0, 1, 2])]),
    "dicts": (
        [{"x": IMAGES[i], "note": None, "name": str(i)} for i in range(3)],
        {"x": IMAGES, "note": [None] * 3, "name": ["0", "1", "2"]},
    ),
    "nested": (
        [{"pair": (IMAGES[i], {"id": i, "crop": RAGGED[i]})} for i in range(3)],
        {"pair": (IMAGES, {"id": int64([0, 1, 2]), "crop": RAGGED})},
    ),
    "missing_array": ([{"x": IMAGES[0], "m": IMAGES[1]}, {"x": IMAGES[2]}],
                      {"x": IMAGES[[0, 2]], "m": [IMAGES[1], None]}),
    "missing_in_the_first": ([{"n": 1}, {"n": 2, "s": "a"}], {"n": int64([1, 2]), "s": [None, "a"]}),
    "single_sample": ([(IMAGES[0], 5)], (IMAGES[:1], int64([5]))),
    "empty_batch": ([], []),
}  # fmt: skip


@pytest.mark.parametrize("name", DEFAULT)
def test_default_collate(device, name):
    batch, expected = DEFAULT[name]
    before = copy.deepcopy(batch)
    assert_tree(_collate(batch), expected, ordered=False)
    assert_tree(batch, before)


@pytest.mark.parametrize(
    "batch, expected",
    [
        ([1, None], [1, None]),
        ([0.5, None], [0.5, None]),
        ([np.array(1), None], [np.array(1), None]),
        ([(1, 2), None], [(1, 2), None]),
        ([{"n": 1}, {}], {"n": [1, None]}),
    ],
    ids=["integer", "float", "array_without_axes", "tuple", "missing_key"],
)
@known("K-789")
def test_none_in_a_later_sample_gives_a_list(lunar, batch, expected):
    """None marks an optional field. The type of the first sample must not decide alone."""
    assert_tree(_collate(batch), expected)


@pytest.mark.parametrize(
    "batch",
    [
        [(1, 2, 3), (4, 5)],
        [(1, 2), (4, 5, 6)],
        [{"ids": [1, 2, 3]}, {"ids": [4, 5]}],
    ],
    ids=["shorter", "longer", "lists_in_dict"],
)
@known("K-790")
def test_samples_with_different_numbers_of_fields(lunar, batch):
    """zip() silently dropped the extra fields. torch.utils.data also raises an error."""
    with pytest.raises(ValueError):
        _collate(batch)


# Twelve keys, so a set has a chance of 1 in 12! to iterate over them in this order.
KEYS = [f"key_{i}" for i in (7, 2, 11, 5, 0, 9, 3, 10, 1, 8, 6, 4)]


@pytest.mark.parametrize(
    "function, options, required",
    [
        (_collate, {}, {}),
        (collate_pad_fields, {"keys": ("a",)}, {"a": [1]}),
        (collate_seq2seq_pad, {}, {"src": [1], "tgt": [2]}),
        (collate_video, {}, {"video": np.zeros((1, 1))}),
        (collate_tracking, {}, {"video": np.zeros((1, 1)), "boxes": np.zeros((1, 1, 4))}),
    ],
    ids=["default", "pad_fields", "seq2seq", "video", "tracking"],
)
@known("K-788")
def test_key_order_of_the_first_sample(lunar, function, options, required):
    """New keys of later samples follow in the order in which they appear."""
    first = {**dict.fromkeys(KEYS[:8], 0), **required}
    second = {**dict.fromkeys(reversed(KEYS), 0), **required}
    out = function([first, second], **options)
    actual = [key for key in out if key in KEYS]
    assert actual == KEYS[:8] + [key for key in reversed(KEYS) if key not in KEYS[:8]]


@pytest.mark.parametrize("function", [_collate, to_backend, _to_tensor_tree])
@known("K-748")
def test_named_tuples_keep_their_type(device, function):
    images, labels = IMAGES[:2], int64([4, 7])
    samples = [Pair(images[i], labels[i]) for i in range(2)]
    batch = function(samples if function is _collate else Pair(images, labels))
    where = "cpu" if function is _collate else device
    assert_tree(batch, Pair(images, labels), device=where, tensor=function is _to_tensor_tree)


@pytest.mark.parametrize("to_tensor", [False, True])
@known("K-748")
def test_loader_keeps_named_tuples(device, to_tensor):
    samples = [Pair(IMAGES[i], i) for i in range(3)]
    loader = DataLoader(samples, 3, shuffle=False, to_tensor=to_tensor)
    expected = Pair(IMAGES, int64([0, 1, 2]))
    assert_tree(next(iter(loader)), expected, device=device, tensor=to_tensor)
    loader = DataLoader(
        samples, 3, shuffle=False, to_tensor=to_tensor, normalize=True, mean=[1, 2], std=[2, 4]
    )
    batch = next(iter(loader))
    assert type(batch) is Pair
    scaled = (IMAGES - np.array([[1], [2]])) / np.array([[2], [4]])
    np.testing.assert_allclose(host(batch.image), scaled, rtol=1e-5, atol=1e-5)


def test_mapping_subclass_becomes_a_dict(lunar):
    batch = _collate([OrderedDict(n=1), OrderedDict(n=2)])
    assert_tree(batch, {"n": int64([1, 2])})


@pytest.mark.gpu
def test_gpu_samples_are_stacked_on_the_device(lunar, gpu):
    backend.use_gpu()
    samples = [(gpu.asarray(image), i) for i, image in enumerate(IMAGES)]
    images, labels = _collate(samples)
    assert_tree(images, IMAGES, device="gpu")
    assert_tree(labels, int64([0, 1, 2]))
    ragged = _collate([gpu.asarray(image) for image in RAGGED])
    assert_tree(ragged, RAGGED, device="gpu")


# ----------------------------------------------------------------------
# to_backend
# ----------------------------------------------------------------------
@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("dtype", [None, np.float32])
def test_to_backend(device, wrap, dtype):
    batch = {
        "image": IMAGES.astype(F16),
        "pair": (int64([1, 2]), [np.array(3, np.int32), "a", None]),
        "count": 3,
        "rate": 0.5,
        "scalar": F16(2),
    }
    expected = {
        "image": batch["image"],
        "pair": (batch["pair"][0], [batch["pair"][1][0], "a", None]),
        "count": int64(3),
        "rate": np.array(0.5),
        "scalar": np.array(2, F16),
    }
    if dtype is not None:
        expected = {
            "image": expected["image"].astype(dtype),
            "pair": (np.array([1, 2], dtype), [np.array(3, dtype), "a", None]),
            "count": np.array(3, dtype),
            "rate": np.array(0.5, dtype),
            "scalar": np.array(2, dtype),
        }
    before = copy.deepcopy(batch)
    actual = to_backend(batch, dtype=dtype, wrap_tensors=wrap)
    assert_tree(actual, expected, device=device, tensor=wrap)
    assert_tree(batch, before)
    # A tensor and an unknown object are returned as they are.
    for value in (Tensor([1.0]), {1}):
        assert to_backend(value, dtype=dtype, wrap_tensors=wrap) is value


def test_to_tensor_tree(device):
    batch = {"image": IMAGES, "pair": (IMAGES[0].astype(np.uint8), ["a", None, 3])}
    assert_tree(_to_tensor_tree(batch), batch, tensor=True, device=device)
    tensor = Tensor([1.0], requires_grad=True)
    assert _to_tensor_tree([tensor])[0] is tensor


# ----------------------------------------------------------------------
# collate_* functions: name -> function, options, samples, reference batch
# ----------------------------------------------------------------------
SEQS, OTHER = _random_sequences(1), _random_sequences(2)
BOXES = [_array((n, 4), np.float64, n) for n in (2, 0, 3)]
CLASSES = [[1, 2], [], [0, 1, 2]]
MASKS = _array((3, 4, 5), np.int64)
CLIPS = _array((2, 3, 1, 2, 2))
TRACKS = _array((2, 3, 4, 4))
VISIBLE = _array((2, 3, 4)) > 100


def _padded(sequences, pad_id=0):
    ids, mask = _pad(sequences, pad_id)
    return {"input_ids": ids, "lengths": _lengths(sequences), "attention_mask": mask}


def _targets(**extra):
    return [
        {
            "boxes": boxes.astype(np.float32),
            "labels": int64(labels),
            **{key: values[i] for key, values in extra.items()},
        }
        for i, (boxes, labels) in enumerate(zip(BOXES, CLASSES, strict=True))
    ]


def _detection(key, images, **extra):
    return [
        {key: images[i], "boxes": BOXES[i], "labels": CLASSES[i]}
        | {name: values[i] for name, values in extra.items()}
        for i in range(3)
    ]


COLLATE = {
    "xy_stack": (
        collate_xy_stack, {}, [(IMAGES[i], i) for i in range(3)], (IMAGES, int64([0, 1, 2]))
    ),
    "xy_lists": (collate_xy_stack, {}, [([1, 2], [0.5]), ([3, 4], [1.5])],
                 (int64([[1, 2], [3, 4]]), np.array([[0.5], [1.5]]))),
    "xy_different": (collate_xy_stack, {}, [(RAGGED[i], RAGGED[2 - i]) for i in range(3)],
                     (RAGGED, RAGGED[::-1])),
    "detection": (collate_detection, {}, _detection("image", IMAGES, id=[7, 8, 9]),
                  {"images": IMAGES, "targets": _targets(id=[7, 8, 9])}),
    "detection_different": (collate_detection, {}, _detection("images", RAGGED),
                            {"images": RAGGED, "targets": _targets()}),
    "segmentation": (collate_segmentation, {},
                     [{"image": IMAGES[i], "mask": MASKS[i]} for i in range(3)],
                     {"images": IMAGES, "masks": MASKS}),
    "segmentation_keys": (
        collate_segmentation, {"image_key": "x", "mask_key": "y"},
        [{"x": RAGGED[i], "y": RAGGED[2 - i]} for i in range(3)],
        {"images": RAGGED, "masks": RAGGED[::-1]},
    ),
    "pad_tokens": (collate_pad_tokens, {}, [{"input_ids": ids} for ids in SEQS], _padded(SEQS)),
    "pad_tokens_labels": (
        collate_pad_tokens, {"pad_id": 99, "ids_key": "ids", "label_key": "y"},
        [{"ids": np.array(ids, np.int32), "y": i} for i, ids in enumerate(SEQS)],
        {**_padded(SEQS, 99), "labels": int64(range(6))},
    ),
    "pad_tokens_one_hot": (
        collate_pad_tokens, {},
        [{"input_ids": ids, "label": np.eye(6, dtype=F16)[i]} for i, ids in enumerate(SEQS)],
        {**_padded(SEQS), "labels": np.eye(6, dtype=F16)},
    ),
    "pad_tokens_different_labels": (
        collate_pad_tokens, {},
        [{"input_ids": SEQS[i], "label": RAGGED[i]} for i in range(3)],
        {**_padded(SEQS[:3]), "labels": RAGGED},
    ),
    "pad_tokens_missing_label": (
        collate_pad_tokens, {},
        [{"input_ids": SEQS[0], "label": 1}, {"input_ids": SEQS[1]}],
        {**_padded(SEQS[:2]), "labels": [1, None]},
    ),
    "pad_tokens_ignored_label": (
        collate_pad_tokens, {"label_key": None}, [{"input_ids": [1, 2], "label": 1}],
        _padded([[1, 2]]),
    ),
    "pad_tokens_all_empty": (
        collate_pad_tokens, {}, [{"input_ids": []}, {"input_ids": []}], _padded([[], []])
    ),
    "clip": (collate_clip, {}, [{"image": IMAGES[i], "text": str(i)} for i in range(3)],
             {"images": IMAGES, "text": ["0", "1", "2"]}),
    "clip_pairs": (
        collate_clip, {"image_key": "x"},
        [{"x": RAGGED[i], "text_pos": str(i), "text_neg": "n"} for i in range(3)],
        {"images": RAGGED, "text_pos": ["0", "1", "2"], "text_neg": ["n"] * 3},
    ),
    # The lengths and the mask describe the first padded key.
    "pad_fields": (
        collate_pad_fields, {"pad_id": 5, "keys": ("a", "b")},
        [{"a": SEQS[i], "b": OTHER[i], "name": str(i)} for i in range(6)],
        {"a": _pad(SEQS, 5)[0], "attention_mask": _pad(SEQS)[1], "b": _pad(OTHER, 5)[0],
         "lengths": _lengths(SEQS), "name": list("012345")},
    ),
    "pad_fields_missing": (
        collate_pad_fields, {"keys": ("a", "b")},
        [{"a": [1], "b": [1, 2]}, {"a": None, "b": [3]}, {"b": [4], "id": 1}],
        {"a": [[1], None, None], "b": _pad([[1, 2], [3], [4]])[0],
         "attention_mask": _pad([[1, 2], [3], [4]])[1], "lengths": int64([2, 1, 1]),
         "id": [None, None, 1]},
    ),
    "pad_fields_without_mask": (
        collate_pad_fields, {"return_mask": False}, [{"input_ids": ids} for ids in SEQS],
        {"input_ids": _pad(SEQS)[0], "lengths": _lengths(SEQS)},
    ),
    "lm": (
        collate_lm_next_token, {},
        [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}, {"input_ids": [5, 6, 7], "labels": [6, 7, 8]}],
        {"input_ids": int64([[1, 2, 3], [5, 6, 7]]), "labels": int64([[2, 3, 4], [6, 7, 8]])},
    ),
    "lm_different": (
        collate_lm_next_token, {"ids_key": "x", "labels_key": "y"},
        [{"x": [1, 2], "y": [2, 3]}, {"x": [5], "y": [6]}],
        {"input_ids": [int64([1, 2]), int64([5])], "labels": [int64([2, 3]), int64([6])]},
    ),
    "seq2seq": (
        collate_seq2seq_pad, {"pad_id": 3, "src_key": "de", "tgt_key": "en"},
        [{"de": SEQS[i], "en": OTHER[i], "id": i} for i in range(6)],
        {"src_ids": _pad(SEQS, 3)[0], "src_lengths": _lengths(SEQS),
         "tgt_ids": _pad(OTHER, 3)[0], "tgt_lengths": _lengths(OTHER), "id": list(range(6))},
    ),
    "video": (
        collate_video, {"key": "clip"},
        [{"clip": CLIPS[i], "label": i, "name": str(i)} for i in range(2)],
        {"video": CLIPS, "label": int64([0, 1]), "name": ["0", "1"]},
    ),
    "video_arrays": (collate_video, {}, list(CLIPS), CLIPS),
    "video_different": (collate_video, {}, [CLIPS[0], CLIPS[1][:2]], [CLIPS[0], CLIPS[1][:2]]),
    "tracking": (
        collate_tracking, {},
        [{"video": CLIPS[i], "boxes": TRACKS[i], "visible": VISIBLE[i], "track_ids": [4, 5, 6, 7],
          "fps": 30} for i in range(2)],
        {"video": CLIPS, "boxes": TRACKS, "visible": VISIBLE, "track_ids": [4, 5, 6, 7],
         "fps": int64([30, 30])},
    ),
    "tracking_different": (
        collate_tracking, {},
        [{"video": CLIPS[i][: i + 1], "boxes": TRACKS[i][: i + 1]} for i in range(2)],
        {"video": [CLIPS[0][:1], CLIPS[1][:2]], "boxes": [TRACKS[0][:1], TRACKS[1][:2]],
         "track_ids": None},
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", COLLATE)
def test_collate_functions(device, name):
    function, options, batch, expected = COLLATE[name]
    before = copy.deepcopy(batch)
    # Two extra fields may come in any order until K-788 is fixed. The order has its own test.
    assert_tree(function(batch, **options), expected, ordered=False)
    assert_tree(batch, before)


def test_every_collate_function_has_a_case(lunar):
    public = {name for name in dataloader.__all__ if name.startswith("collate_")}
    assert public == {function.__name__ for function, *_ in COLLATE.values()}


@pytest.mark.parametrize(
    "function, expected",
    [
        (collate_detection, {"images": [], "targets": []}),
        (collate_segmentation, {"images": [], "masks": []}),
        (collate_pad_tokens, _padded([[1]])),
        (collate_clip, {"images": [], "text": []}),
        (collate_lm_next_token, {"input_ids": None, "labels": None}),
        (
            collate_seq2seq_pad,
            dict.fromkeys(["src_ids", "src_lengths", "tgt_ids", "tgt_lengths"]),
        ),
        (collate_tracking, {"video": [], "boxes": [], "track_ids": None}),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_empty_batch_has_the_same_keys(lunar, function, expected):
    batch = function([])
    assert list(batch) == list(expected)
    for value in batch.values():
        assert value is None or len(value) == 0
        assert not isinstance(value, np.ndarray) or value.dtype == np.int64


# Fields that a function returns as a list when the samples hold tensors.
TENSOR_FIELDS = {
    "xy_stack": (0, 1),
    "detection": ("images",),
    "segmentation": ("images", "masks"),
    "pad_tokens": ("input_ids",),
    "clip": ("images",),
    "pad_fields": ("a", "b"),
    "lm": ("input_ids", "labels"),
    "seq2seq": ("src_ids", "tgt_ids"),
    "video": ("video",),
    "video_arrays": (slice(None),),
    "tracking": ("video", "boxes", "visible"),
}
INPUTS = {
    "xy_stack": (0, 1),
    "detection": ("image",),
    "segmentation": ("image", "mask"),
    "pad_tokens": ("input_ids",),
    "clip": ("image",),
    "pad_fields": ("a", "b"),
    "lm": ("input_ids", "labels"),
    "seq2seq": ("de", "en"),
    "video": ("clip",),
    "tracking": ("video", "boxes", "visible"),
}


@pytest.mark.parametrize("name", TENSOR_FIELDS)
def test_tensors_stay_in_a_list(device, name):
    """The documented result for tensors: the same objects in a list, not one tensor (D-183)."""
    function, options, batch, _ = COLLATE[name]

    def tensor(value):
        value = np.asarray(value)
        return Tensor(value, dtype=value.dtype)

    if name == "video_arrays":
        samples = [tensor(value) for value in batch]
        columns = [samples]
    elif name == "xy_stack":
        samples = [(tensor(x), tensor(y)) for x, y in batch]
        columns = [list(column) for column in zip(*samples, strict=True)]
    else:
        samples = [
            {key: tensor(value) if key in INPUTS[name] else value for key, value in row.items()}
            for row in batch
        ]
        columns = [[row[key] for row in samples] for key in INPUTS[name]]
    out = function(samples, **options)
    for field, column in zip(TENSOR_FIELDS[name], columns, strict=True):
        assert type(out[field]) is list and len(out[field]) == len(column)
        assert all(a is b for a, b in zip(out[field], column, strict=True))


@known("K-809")
def test_detection_with_tensor_targets(lunar):
    """DictDataset(to_tensor=True) also converts the boxes and the labels."""
    rows = _detection("image", IMAGES)
    rows = [{key: np.asarray(value) for key, value in row.items()} for row in rows]
    dataset = DictDataset(rows, to_tensor=True)
    batch = collate_detection([dataset[i] for i in range(3)])
    for target, boxes in zip(batch["targets"], BOXES, strict=True):
        np.testing.assert_allclose(host(target["boxes"]), boxes, rtol=1e-6)


@known("K-806")
def test_pad_tokens_keeps_float_labels(lunar):
    """int() turned the regression targets 0.7 and 1.9 into 0 and 1."""
    batch = [{"input_ids": [1], "label": np.float32(0.7)}, {"input_ids": [2], "label": np.float32(1.9)}]
    assert_tree(collate_pad_tokens(batch)["labels"], np.array([0.7, 1.9], dtype=np.float32))


@known("K-807")
def test_pad_tokens_label_missing_in_the_first_sample(lunar):
    """The other order of samples gives [1, None], so shuffling changed the keys of a batch."""
    out = collate_pad_tokens([{"input_ids": [1]}, {"input_ids": [2], "label": 1}])
    assert out["labels"] == [None, 1]


@pytest.mark.parametrize("missing", [0, 1])
@known("K-807")
def test_tracking_visibility_missing_in_one_sample(lunar, missing):
    batch = [
        {"video": CLIPS[i], "boxes": TRACKS[i], "visible": VISIBLE[i], "track_ids": [0, 1, 2, 3]}
        for i in range(2)
    ]
    del batch[missing]["visible"]
    expected = [VISIBLE[0], VISIBLE[1]]
    expected[missing] = None
    assert_tree(collate_tracking(batch)["visible"], expected)


@pytest.mark.parametrize("source", ["text", "packed"])
def test_lm_batches_from_a_dataset(device, tmp_path, source):
    """The label of position t is the token at t + 1, also in batches from DataLoader."""

    class Ordinals:
        def encode(self, text):
            return [ord(char) for char in text]

    text = "the quick brown fox jumps"
    if source == "text":
        (tmp_path / "a.txt").write_text(text)
        dataset = TextFileDataset(
            str(tmp_path / "a.txt"), Ordinals(), line_mode=False, block_size=4, next_token=True
        )
    else:
        dataset = PackedSequenceDataset([Ordinals().encode(text)], 4)
    loader = DataLoader(
        dataset, 6, shuffle=False, to_tensor=False, collate_fn=collate_lm_next_token
    )
    # 25 characters give six blocks of four inputs and the target after each input.
    ids = int64([ord(char) for char in text])
    expected = {"input_ids": ids[:24].reshape(6, 4), "labels": ids[1:25].reshape(6, 4)}
    (batch,) = loader
    assert_tree(batch, expected, device=device)
