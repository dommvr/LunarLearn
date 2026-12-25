"""Datasets compared with samples written down by hand from the raw data.

CASES is one table for all public datasets. The tests run it with NumPy samples and with
tensors, on CPU in float64 and on GPU in float32. Samples stay in NumPy also on the GPU
backend, and only DataLoader moves a batch (D-173).
"""

import copy
import json
import re
import sys
from itertools import islice

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data import augmentation, dataloader
from lunarlearn.data.augmentation.base import ApplyToXY
from lunarlearn.data.dataloader import (
    ArrayDataset,
    AugmentedDataset,
    AugmentedIterableDataset,
    CacheDataset,
    ConcatDataset,
    CSVImageDataset,
    CSVTextDataset,
    Dataset,
    DatasetBundle,
    DictDataset,
    GeneratorDataset,
    ImageDataset,
    IterableDataset,
    JSONLTextDataset,
    LazyDataset,
    MixedDataset,
    PackedSequenceDataset,
    PairedDataset,
    SequenceDataset,
    SubsetDataset,
    TextFileDataset,
    TextFolderDataset,
    TextLabelDataset,
)
from tests.data.dataloader.checks import assert_tree, int64, known

TEXTS = ["zażółć", "ab", "x y"]
SEQUENCES = [[5, 6, 7, 8], [9], [3, 4]]


class CharTokenizer:
    """One token per character: its code point."""

    def encode(self, text):
        return [ord(char) for char in text]


def _codes(text):
    return [ord(char) for char in text]


def _tokens(ids, max_len=None, pad_id=0):
    """Reference sample of one token sequence, padded or cut to max_len."""
    if max_len is None:
        return {"input_ids": int64(ids), "length": int64(len(ids))}
    ids = list(ids)[:max_len]
    missing = max_len - len(ids)
    return {
        "input_ids": int64(ids + [pad_id] * missing),
        "attention_mask": int64([1] * len(ids) + [0] * missing),
        "length": int64(len(ids)),
    }


def _one_hot(label, classes, dtype=None):
    return np.array([i == label for i in range(classes)], dtype=dtype or backend.DTYPE)


def _write(path, text, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return str(path)


def _write_jsonl(path, rows):
    return _write(path, "\n".join(json.dumps(row) for row in rows) + "\n\n")


def _write_text_folder(root):
    """Two classes. The texts are listed in the order of class and file names."""
    _write(root / "pos" / "a.txt", TEXTS[2])
    _write(root / "neg" / "b.TXT", TEXTS[1])
    _write(root / "neg" / "a.txt", TEXTS[0])
    _write(root / "neg" / "notes.md", "ignored")
    _write(root / "readme.txt", "ignored")
    return str(root)


def _image(seed, size=(4, 4)):
    return np.random.RandomState(seed).randint(0, 256, size=(*size, 3), dtype=np.uint8)


def _write_image(path, pixels):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def _pixels(image, dtype=None):
    """(H, W, C) uint8 -> (C, H, W) in [0, 1]."""
    return (image.transpose(2, 0, 1) / 255).astype(dtype or backend.DTYPE)


# ----------------------------------------------------------------------
# One case per dataset: (tmp_path, to_tensor) -> dataset, reference samples, user data
# ----------------------------------------------------------------------
def _pairs(n=5, dtype=np.float16):
    x = np.random.RandomState(0).normal(size=(n, 2, 3)).astype(dtype)
    return x, int64([3, 1, 4, 1, 5][:n])


def _rows(x, y):
    return [(x[i], np.asarray(y[i])) for i in range(len(x))]


def _array(path, **options):
    x, y = _pairs()
    return ArrayDataset(x, y, **options), _rows(x, y), (x, y)


def _array_of_lists(path, **options):
    x, y = [[1.5, 2.0], [3.0, 4.0]], [7, 8]
    expected = _rows(np.array(x), int64(y))
    return ArrayDataset(x, y, **options), expected, (x, y)


def _generator(path, **options):
    x, y = _pairs()
    dataset = GeneratorDataset(lambda: zip(x, y, strict=True), length=5, **options)
    return dataset, _rows(x, y), (x, y)


def _dict_columns(path, **options):
    x, y = _pairs()
    data = {"target": y, "image": x, "name": list("abcde")}
    expected = [
        {"target": np.asarray(y[i]), "image": x[i], "name": "abcde"[i]} for i in range(5)
    ]
    return DictDataset(data, **options), expected, data


def _dict_rows(path, **options):
    x, _ = _pairs()
    rows = [{"image": x[i], "id": i, "name": str(i), "note": None} for i in range(5)]
    return DictDataset(rows, **options), copy.deepcopy(rows), rows


def _sequence(path, **options):
    expected = [_tokens(ids) for ids in SEQUENCES]
    return SequenceDataset(SEQUENCES, **options), expected, SEQUENCES


def _sequence_padded(path, **options):
    labels = [2, 0, 1]
    dataset = SequenceDataset(SEQUENCES, labels, max_len=3, pad_id=9, **options)
    expected = [
        {**_tokens(ids, 3, 9), "label": int64(label)}
        for ids, label in zip(SEQUENCES, labels, strict=True)
    ]
    return dataset, expected, (SEQUENCES, labels)


def _sequence_one_hot(path, **options):
    labels = int64([2, 0, 1])
    dataset = SequenceDataset(SEQUENCES, labels, one_hot=True, **options)
    expected = [
        {**_tokens(ids), "label": _one_hot(label, 3)}
        for ids, label in zip(SEQUENCES, labels, strict=True)
    ]
    return dataset, expected, (SEQUENCES, labels)


def _packed(path, **options):
    # The stream is 5 6 7 8 0 9 0 3 4 0. The incomplete last block is dropped.
    dataset = PackedSequenceDataset(SEQUENCES, 4, sep_id=0, next_token=False, **options)
    expected = [{"input_ids": int64([5, 6, 7, 8])}, {"input_ids": int64([0, 9, 0, 3])}]
    return dataset, expected, SEQUENCES


def _packed_next_token(path, **options):
    # Without separators the stream is 5 6 7 8 9 3 4.
    expected = [
        {"input_ids": int64([5, 6, 7]), "labels": int64([6, 7, 8])},
        {"input_ids": int64([7, 8, 9]), "labels": int64([8, 9, 3])},
    ]
    return PackedSequenceDataset(SEQUENCES, 3, stride=2, **options), expected, SEQUENCES


def _image_folder(path, **options):
    pytest.importorskip("PIL")
    images = [_image(seed) for seed in range(3)]
    for name, image in zip(["cat/a.png", "cat/b.PNG", "dog/a.png"], images, strict=True):
        _write_image(path / name, image)
    _write(path / "dog" / "notes.txt", "ignored")
    expected = [
        (_pixels(image), int64(label)) for image, label in zip(images, [0, 0, 1], strict=True)
    ]
    return ImageDataset(str(path), size=(4, 4), **options), expected, ()


def _csv_images(path, **options):
    pytest.importorskip("PIL")
    images = [_image(seed) for seed in range(2)]
    _write_image(path / "images" / "a.png", images[0])
    _write_image(path / "b.png", images[1])
    # A relative path starts at img_root, an absolute one stays as it is.
    csv_file = _write(path / "list.csv", f"path,label\na.png,2\n{path / 'b.png'},0\n")
    dataset = CSVImageDataset(
        csv_file, img_root=str(path / "images"), size=(4, 4), one_hot=True, **options
    )
    expected = [
        (_pixels(images[0]), _one_hot(2, 3)),
        (_pixels(images[1]), _one_hot(0, 3)),
    ]
    return dataset, expected, ()


def _text_folder(path, **options):
    dataset = TextFolderDataset(_write_text_folder(path), **options)
    expected = [
        {"text": text, "label": _one_hot(label, 2)}
        for text, label in zip(TEXTS, [0, 0, 1], strict=True)
    ]
    return dataset, expected, ()


def _text_folder_tokens(path, **options):
    dataset = TextFolderDataset(
        _write_text_folder(path), CharTokenizer(), max_len=3, pad_id=1, one_hot=False, **options
    )
    expected = [
        {**_tokens(_codes(text), 3, 1), "label": int64(label)}
        for text, label in zip(TEXTS, [0, 0, 1], strict=True)
    ]
    return dataset, expected, ()


def _csv_text(path, **options):
    csv_file = _write(path / "a.csv", 'body;kind\nzażółć;1\nab;0\n"x;y";3\n')
    dataset = CSVTextDataset(csv_file, "body", "kind", delimiter=";", one_hot=True, **options)
    expected = [
        {"text": text, "label": _one_hot(label, 4)}
        for text, label in [("zażółć", 1), ("ab", 0), ("x;y", 3)]
    ]
    return dataset, expected, ()


def _csv_text_files(path, **options):
    _write(path / "texts" / "a.txt", TEXTS[0])
    _write(path / "texts" / "b.txt", TEXTS[1])
    csv_file = _write(path / "a.csv", "path,label\na.txt,1\nb.txt,0\n")
    dataset = CSVTextDataset(
        csv_file,
        text_col="path",
        text_root=str(path / "texts"),
        tokenizer=CharTokenizer(),
        max_len=4,
        **options,
    )
    expected = [
        {**_tokens(_codes(TEXTS[0]), 4), "label": int64(1)},
        {**_tokens(_codes(TEXTS[1]), 4), "label": int64(0)},
    ]
    return dataset, expected, ()


def _csv_text_unlabelled(path, **options):
    csv_file = _write(path / "a.csv", "text\nzażółć\nab\n")
    dataset = CSVTextDataset(csv_file, label_col=None, tokenizer=CharTokenizer(), **options)
    return dataset, [_tokens(_codes(text)) for text in TEXTS[:2]], ()


def _jsonl(path, **options):
    rows = [{"text": "zażółć", "label": 1, "scores": [0.5, 1]}, {"question": "ab?", "id": 7}]
    return JSONLTextDataset(_write_jsonl(path / "a.jsonl", rows), **options), rows, ()


def _jsonl_tokens(path, **options):
    rows = [
        {"id": 7, "q": TEXTS[0], "y": 2, "context": "c"},
        {"id": 8, "q": TEXTS[1], "y": 0, "context": None},
        {"id": 9, "q": TEXTS[2], "context": "d"},
    ]
    dataset = JSONLTextDataset(
        _write_jsonl(path / "a.jsonl", rows),
        text_key="q",
        label_key="y",
        tokenizer=CharTokenizer(),
        max_len=4,
        one_hot=True,
        **options,
    )
    expected = []
    for row in rows:
        sample = {**_tokens(_codes(row["q"]), 4), "text": row["q"]}
        if "y" in row:
            sample["label"] = _one_hot(row["y"], 3)
        expected.append({**sample, "id": row["id"], "context": row["context"]})
    return dataset, expected, ()


def _text_lines(path, **options):
    # Lines are stripped and empty lines are skipped.
    file = _write(path / "a.txt", f"  {TEXTS[0]} \n\n \t\n{TEXTS[1]}\n{TEXTS[2]}")
    return TextFileDataset(file, **options), [{"text": text} for text in TEXTS], ()


def _text_line_tokens(path, **options):
    file = _write(path / "a.txt", "\n".join(TEXTS))
    dataset = TextFileDataset(file, CharTokenizer(), max_len=3, pad_id=2, **options)
    return dataset, [_tokens(_codes(text), 3, 2) for text in TEXTS], ()


def _text_windows(path, **options):
    file = _write(path / "a.txt", "abcdefgh")
    dataset = TextFileDataset(file, CharTokenizer(), line_mode=False, block_size=3, **options)
    return dataset, [{"input_ids": int64(_codes(text))} for text in ("abc", "def")], ()


def _text_windows_next_token(path, **options):
    file = _write(path / "a.txt", "abcdefg")
    dataset = TextFileDataset(
        file, CharTokenizer(), line_mode=False, block_size=3, stride=1, next_token=True, **options
    )
    expected = [
        {"input_ids": int64(_codes(x)), "labels": int64(_codes(y))}
        for x, y in [("abc", "bcd"), ("bcd", "cde"), ("cde", "def"), ("def", "efg")]
    ]
    return dataset, expected, ()


def _text_labels(path, to_tensor=False):
    labels = [2, 0, 1]
    expected = [
        {"text": text, "label": int64(label) if to_tensor else label}
        for text, label in zip(TEXTS, labels, strict=True)
    ]
    return TextLabelDataset(TEXTS, labels, to_tensor=to_tensor), expected, (TEXTS, labels)


def _double(sample):
    return sample[0] * 2, sample[1]


def _augmented(path, **options):
    x, y = _pairs()
    dataset = AugmentedDataset(ArrayDataset(x, y), _double, **options)
    return dataset, _rows(x * 2, y), (x, y)


def _augmented_iterable(path, **options):
    x, y = _pairs()
    base = GeneratorDataset(lambda: zip(x, y, strict=True), length=5)
    return AugmentedIterableDataset(base, _double, **options), _rows(x * 2, y), (x, y)


def _lazy(path, **options):
    x, y = _pairs()
    # Like a file name built from the index, this works for any integer.
    dataset = LazyDataset(lambda i: (x[i % 5], y[i % 5]), 5, **options)
    return dataset, _rows(x, y), (x, y)


def _concat(path, **options):
    x, y = _pairs()
    parts = [ArrayDataset(x[a:b], y[a:b]) for a, b in [(0, 2), (2, 2), (2, 5)]]
    return ConcatDataset(parts, **options), _rows(x, y), (x, y)


def _paired(path, **options):
    x, y = _pairs()
    images = [x[0], x[1][:1], x[2][:, :2]]
    expected = [(image, y[i : i + 2]) for i, image in enumerate(images)]
    labels = [y[i : i + 2] for i in range(3)]
    return PairedDataset(images, labels, **options), expected, (images, labels)


def _mixed(path, **options):
    # The zero probability leaves one possible sample.
    x, y = _pairs()
    parts = [ArrayDataset(x[:1], y[:1]), ArrayDataset(x[1:2], y[1:2])]
    return MixedDataset(parts, [0, 3], **options), _rows(x[[1, 1]], y[[1, 1]]), (x, y)


def _subset(path, **options):
    x, y = _pairs()
    order = [4, 0, 0, 2]
    dataset = SubsetDataset(ArrayDataset(x, y), np.array(order), **options)
    return dataset, _rows(x[order], y[order]), (x, y)


def _cache(path, **options):
    x, y = _pairs()
    return CacheDataset(ArrayDataset(x, y), **options), _rows(x, y), (x, y)


CASES = {
    "array": _array,
    "array_of_lists": _array_of_lists,
    "generator": _generator,
    "dict_columns": _dict_columns,
    "dict_rows": _dict_rows,
    "sequence": _sequence,
    "sequence_padded": _sequence_padded,
    "sequence_one_hot": _sequence_one_hot,
    "packed": _packed,
    "packed_next_token": _packed_next_token,
    "image_folder": _image_folder,
    "csv_images": _csv_images,
    "text_folder": _text_folder,
    "text_folder_tokens": _text_folder_tokens,
    "csv_text": _csv_text,
    "csv_text_files": _csv_text_files,
    "csv_text_unlabelled": _csv_text_unlabelled,
    "jsonl": _jsonl,
    "jsonl_tokens": _jsonl_tokens,
    "text_lines": _text_lines,
    "text_line_tokens": _text_line_tokens,
    "text_windows": _text_windows,
    "text_windows_next_token": _text_windows_next_token,
    "text_labels": _text_labels,
    "augmented": _augmented,
    "augmented_iterable": _augmented_iterable,
    "lazy": _lazy,
    "concat": _concat,
    "paired": _paired,
    "mixed": _mixed,
    "subset": _subset,
    "cache": _cache,
}

# (case, to_tensor) -> open problem
SAMPLE_ISSUES = {
    # A NumPy scalar, here the label, does not become a Tensor.
    ("generator", True): "K-794",
    ("augmented", True): "K-794",
    ("augmented_iterable", True): "K-794",
    ("subset", True): "K-794",
    ("cache", True): "K-794",
    # The option is ignored.
    ("text_labels", True): "K-795",
}


def _read(dataset, n):
    """Read an iterable dataset completely, a map-style one at the indices 0..n-1."""
    if isinstance(dataset, IterableDataset):
        return list(dataset)
    return [dataset[i] for i in range(n)]


@pytest.mark.parametrize(
    "name, to_tensor",
    [
        pytest.param(
            name,
            to_tensor,
            id=f"{name}-{'tensor' if to_tensor else 'numpy'}",
            marks=[known(SAMPLE_ISSUES[name, to_tensor])]
            if (name, to_tensor) in SAMPLE_ISSUES
            else [],
        )
        for name in CASES
        for to_tensor in (False, True)
    ],
)
def test_samples(device, tmp_path, name, to_tensor):
    dataset, expected, sources = CASES[name](tmp_path, to_tensor=to_tensor)
    before = copy.deepcopy(sources)
    assert len(dataset) == len(expected)
    # A tensor sample is on the active device, an array sample always on the host.
    options = {"device": device, "tensor": True} if to_tensor else {}
    # Images are divided in float32. Everything else is copied exactly.
    rtol = 2e-7 if "image" in name and "dict" not in name else 0
    for _ in range(2):
        actual = _read(dataset, len(expected))
        assert_tree(actual, expected, rtol=rtol, **options)
    assert_tree(sources, before)


def test_every_public_dataset_has_a_case(lunar):
    public = {
        value
        for value in (getattr(dataloader, name) for name in dataloader.__all__)
        if isinstance(value, type) and issubclass(value, (Dataset, IterableDataset))
    }
    # The builders name the classes, so the globals of their code show what they create.
    used = {
        globals()[name]
        for builder in CASES.values()
        for name in builder.__code__.co_names
        if isinstance(globals().get(name), type)
    }
    assert public - {Dataset, IterableDataset} <= used


ITERABLE = {"generator", "augmented_iterable"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=[known("K-792")] if name in ("lazy", "mixed") else [])
        for name in CASES
        if name not in ITERABLE
    ],
)
def test_iteration_ends(lunar, tmp_path, name):
    """`for sample in dataset` stops at the first IndexError, so the length must raise it."""
    dataset, expected, _ = CASES[name](tmp_path, to_tensor=False)
    assert len(list(islice(iter(dataset), len(expected) + 3))) == len(expected)


# ----------------------------------------------------------------------
# Base classes and in-memory datasets
# ----------------------------------------------------------------------
def test_base_classes(lunar):
    dataset = Dataset(to_tensor=True)
    assert dataset.to_tensor and not Dataset().to_tensor
    with pytest.raises(NotImplementedError):
        len(dataset)
    with pytest.raises(NotImplementedError):
        dataset[0]
    with pytest.raises(NotImplementedError):
        iter(IterableDataset())


def test_dataset_bundle(lunar):
    bundle = DatasetBundle([1], [2], feature_names=["a"])
    assert (bundle.X, bundle.y, bundle.feature_names) == ([1], [2], ["a"])
    assert bundle.target_names is None and bundle.description is None


def test_generator_without_length(lunar):
    with pytest.raises(TypeError, match="length"):
        len(GeneratorDataset(lambda: iter([1])))
    with pytest.raises(TypeError, match="length"):
        len(AugmentedIterableDataset(GeneratorDataset(lambda: iter([1]))))


LENGTHS = {
    "array": lambda a, b: ArrayDataset(np.zeros((a, 2)), np.zeros(b)),
    "array_labels_first": lambda a, b: ArrayDataset(np.zeros((b, 2)), np.zeros(a)),
    "dict": lambda a, b: DictDataset({"x": np.zeros(a), "y": np.zeros(b)}),
    "dict_third_column": lambda a, b: DictDataset(
        {"x": np.zeros(a), "y": [0] * a, "z": np.zeros(b)}
    ),
    "text_label": lambda a, b: TextLabelDataset(["a"] * a, [0] * b),
    "paired": lambda a, b: PairedDataset([0] * a, [0] * b),
    "sequence": lambda a, b: SequenceDataset([[1]] * a, [0] * b),
}


@pytest.mark.parametrize("name", LENGTHS)
@pytest.mark.parametrize("sizes", [(17, 23), (23, 17)], ids=str)
@known("K-745")
def test_different_lengths(lunar, name, sizes):
    with pytest.raises(ValueError) as error:
        LENGTHS[name](*sizes)
    assert {"17", "23"} <= set(re.findall(r"\d+", str(error.value)))


@pytest.mark.parametrize("name", LENGTHS)
def test_equal_lengths(lunar, name):
    assert len(LENGTHS[name](3, 3)) == 3


def test_dict_dataset_rejects_other_containers(lunar):
    with pytest.raises(TypeError, match="DictDataset"):
        DictDataset(np.zeros(3))


@pytest.mark.parametrize("to_tensor", [False, True])
def test_dict_dataset_numpy_scalars(lunar, to_tensor):
    """A NumPy scalar in a row is returned as an array without axes, or as a Tensor."""
    rows = [{"score": np.float32(0.5), "name": "a"}]
    sample = DictDataset(rows, to_tensor=to_tensor)[0]
    expected = {"score": np.array(0.5, dtype=np.float32), "name": "a"}
    assert_tree(sample, expected, tensor=to_tensor)
    assert not isinstance(sample["score"], np.generic)


@known("K-793")
def test_dict_dataset_keeps_the_rows_of_the_user(lunar):
    rows = [{"score": np.float32(0.5)}]
    DictDataset(rows)[0]
    assert type(rows[0]["score"]) is np.float32


# ----------------------------------------------------------------------
# Token sequences
# ----------------------------------------------------------------------
def test_sequence_dataset_one_hot_options(lunar):
    dataset = SequenceDataset(SEQUENCES, [2, 0, 1], one_hot=True, num_classes=5)
    np.testing.assert_array_equal(dataset[0]["label"], [0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="labels"):
        SequenceDataset(SEQUENCES, one_hot=True)


def _token_sources(path):
    """One text of 11 characters as every dataset that pads tokens to max_len."""
    text = "abcdefghijk"
    tokenizer = CharTokenizer()
    return {
        "sequence": lambda **kw: SequenceDataset([_codes(text)], **kw),
        "text_folder": lambda **kw: TextFolderDataset(
            str(path / "root"), tokenizer, one_hot=False, **kw
        ),
        "csv_text": lambda **kw: CSVTextDataset(
            _write(path / "a.csv", f"text\n{text}\n"), label_col=None, tokenizer=tokenizer, **kw
        ),
        "jsonl": lambda **kw: JSONLTextDataset(
            _write_jsonl(path / "a.jsonl", [{"text": text}]), tokenizer=tokenizer, **kw
        ),
        "text_lines": lambda **kw: TextFileDataset(_write(path / "a.txt", text), tokenizer, **kw),
    }


@pytest.mark.parametrize("name", ["sequence", "text_folder", "csv_text", "jsonl", "text_lines"])
@known("K-748")
def test_too_long_sequence_without_truncation(lunar, tmp_path, name):
    _write(tmp_path / "root" / "a" / "a.txt", "abcdefghijk")
    build = _token_sources(tmp_path)[name]
    with pytest.raises(ValueError) as error:
        build(max_len=7, truncate=False)[0]
    # NumPy reports only the two shapes, not the option to change.
    assert "max_len" in str(error.value)
    assert {"7", "11"} <= set(re.findall(r"\d+", str(error.value)))


@pytest.mark.parametrize("name", ["sequence", "text_folder", "csv_text", "jsonl", "text_lines"])
@pytest.mark.parametrize("max_len", [11, 13])
def test_padding_without_truncation(lunar, tmp_path, name, max_len):
    _write(tmp_path / "root" / "a" / "a.txt", "abcdefghijk")
    sample = _token_sources(tmp_path)[name](max_len=max_len, truncate=False)[0]
    for key, value in _tokens(_codes("abcdefghijk"), max_len).items():
        assert_tree(sample[key], value)


# (number of tokens, stride, next_token) -> starts of full windows, start of the window that
# drop_last=False adds. The block has 5 tokens and next_token needs one more for the target.
WINDOWS = {
    (23, 5, False): ([0, 5, 10, 15], 20),
    (23, 5, True): ([0, 5, 10, 15], 20),
    (23, 3, False): ([0, 3, 6, 9, 12, 15, 18], None),
    (23, 3, True): ([0, 3, 6, 9, 12, 15], 18),
    (23, 2, False): (list(range(0, 19, 2)), None),
    (23, 2, True): (list(range(0, 17, 2)), 18),
    (23, 1, False): (list(range(19)), None),
    (23, 1, True): (list(range(18)), None),
    (20, 5, False): ([0, 5, 10, 15], None),
    (21, 5, True): ([0, 5, 10, 15], None),
    (21, 5, False): ([0, 5, 10, 15], 20),
    (3, 5, False): ([], 0),
    (3, 5, True): ([], 0),
    (2, 5, True): ([], 0),
    (1, 5, False): ([], 0),
}


def _windows(name, path, tokens, block, **options):
    """Both datasets that cut one stream of tokens into windows."""
    if name == "packed":
        # Two sequences without a separator give the same stream as one text.
        return PackedSequenceDataset([tokens[:2], tokens[2:]], block, **options)
    text = "".join(chr(token) for token in tokens)
    file = _write(path / "a.txt", text)
    return TextFileDataset(file, CharTokenizer(), line_mode=False, block_size=block, **options)


@pytest.mark.parametrize(
    "name, case, drop_last",
    [
        pytest.param(
            name,
            case,
            drop_last,
            id=f"{name}-{case[0]}-{case[1]}-{'next' if case[2] else 'same'}"
            f"-{'drop' if drop_last else 'keep'}",
            marks=[known("K-747")]
            if name == "text" and not drop_last and full and tail is not None
            else [],
        )
        for name in ("text", "packed")
        for case, (full, tail) in WINDOWS.items()
        for drop_last in (True, False)
    ],
)
def test_windows(lunar, tmp_path, name, case, drop_last):
    n, stride, next_token = case
    starts, tail = WINDOWS[case]
    starts = list(starts)
    if not drop_last and tail is not None:
        # A text ends with a shorter window. Packed blocks have a fixed size, so the last
        # one is moved back to end with the stream, unless the whole stream is shorter.
        if name == "packed":
            tail = max(0, n - 5 - next_token)
        starts.append(tail)
    tokens = list(range(100, 100 + n))
    dataset = _windows(
        name, tmp_path, tokens, 5, stride=stride, next_token=next_token, drop_last=drop_last
    )
    assert len(dataset) == len(starts)
    for i, start in enumerate(starts):
        expected = {"input_ids": int64(tokens[start : start + 5])}
        if next_token:
            labels = tokens[start + 1 : start + 6]
            expected = {
                "input_ids": int64(tokens[start : start + len(labels)]),
                "labels": int64(labels),
            }
        assert_tree(dataset[i], expected)


@pytest.mark.parametrize("next_token", [False, True])
@pytest.mark.parametrize("name", [pytest.param("text", marks=known("K-747")), "packed"])
def test_windows_cover_the_whole_stream(lunar, tmp_path, name, next_token):
    """drop_last=False: every token is read, and every token but the first is a target."""
    for n in (2, 3, 7, 12, 13):
        tokens = list(range(100, 100 + n))
        for block in (1, 2, 5, 6):
            for stride in range(1, block + 1):
                dataset = _windows(
                    name,
                    tmp_path,
                    tokens,
                    block,
                    stride=stride,
                    next_token=next_token,
                    drop_last=False,
                )
                samples = [dataset[i] for i in range(len(dataset))]
                key, first = ("labels", 1) if next_token else ("input_ids", 0)
                seen = np.concatenate([sample[key] for sample in samples])
                assert set(seen.tolist()) == set(tokens[first:]), (n, block, stride)
                assert all(len(sample[key]) for sample in samples)
                if next_token:
                    for sample in samples:
                        np.testing.assert_array_equal(sample["labels"], sample["input_ids"] + 1)


@pytest.mark.parametrize(
    "name, n, next_token",
    [
        ("text", 0, False),
        ("text", 0, True),
        pytest.param("text", 1, True, marks=known("K-803")),
        pytest.param("packed", 0, False, marks=known("K-803")),
        pytest.param("packed", 0, True, marks=known("K-803")),
        pytest.param("packed", 1, True, marks=known("K-803")),
    ],
)
def test_no_window_without_tokens(lunar, tmp_path, name, n, next_token):
    """One token has no target, so it gives no window with next_token=True."""
    dataset = _windows(name, tmp_path, [100] * n, 5, next_token=next_token, drop_last=False)
    assert len(dataset) == 0


@pytest.mark.parametrize("name", ["text", "packed"])
@pytest.mark.parametrize(
    "options",
    [{"block": 0, "stride": 1}, {"block": -2, "stride": 1}, {"block": 5, "stride": -1},
     {"block": 5, "stride": 0}],
    ids=["block0", "block-2", "stride-1", "stride0"],
)
@known("K-803")
def test_invalid_window_sizes(lunar, tmp_path, name, options):
    options = dict(options)
    wrong = "stride" if options["stride"] <= 0 else "block_size"
    with pytest.raises(ValueError, match=wrong):
        _windows(name, tmp_path, list(range(100, 120)), options.pop("block"), **options)


def test_packed_dataset_without_sequences(lunar):
    assert len(PackedSequenceDataset([], 5)) == 0


def test_text_file_requires_options_for_windows(lunar, tmp_path):
    file = _write(tmp_path / "a.txt", "abc")
    with pytest.raises(ValueError, match="tokenizer"):
        TextFileDataset(file, line_mode=False, block_size=2)
    with pytest.raises(ValueError, match="block_size"):
        TextFileDataset(file, CharTokenizer(), line_mode=False)


def test_text_file_keeps_raw_lines(lunar, tmp_path):
    file = _write(tmp_path / "a.txt", " a \n\nb")
    dataset = TextFileDataset(file, strip_lines=False)
    assert [dataset[i]["text"] for i in range(len(dataset))] == [" a \n", "\n", "b"]


# ----------------------------------------------------------------------
# Text files
# ----------------------------------------------------------------------
def test_encoding(lunar, tmp_path):
    """The same text saved in another encoding gives the same samples."""
    encoding = "cp1250"
    text = TEXTS[0]
    _write(tmp_path / "root" / "a" / "a.txt", text, encoding)
    _write(tmp_path / "a.csv", f"text,label\n{text},0\n", encoding)
    _write(tmp_path / "files.csv", "text,label\na.txt,0\n", encoding)
    _write(tmp_path / "a.jsonl", json.dumps({"text": text}, ensure_ascii=False), encoding)
    _write(tmp_path / "a.txt", text, encoding)
    datasets = [
        TextFolderDataset(str(tmp_path / "root"), encoding=encoding),
        CSVTextDataset(str(tmp_path / "a.csv"), encoding=encoding),
        CSVTextDataset(
            str(tmp_path / "files.csv"), text_root=str(tmp_path / "root" / "a"), encoding=encoding
        ),
        JSONLTextDataset(str(tmp_path / "a.jsonl"), encoding=encoding),
        TextFileDataset(str(tmp_path / "a.txt"), encoding=encoding),
    ]
    assert [dataset[0]["text"] for dataset in datasets] == [text] * 5


@known("K-800")
def test_text_folder_order_does_not_depend_on_the_file_system(lunar, tmp_path, monkeypatch):
    """os.listdir returns the names in any order."""
    listdir = dataloader.datasets.os.listdir
    monkeypatch.setattr(
        dataloader.datasets.os, "listdir", lambda path: sorted(listdir(path), reverse=True)
    )
    dataset = TextFolderDataset(_write_text_folder(tmp_path), one_hot=False)
    samples = [dataset[i] for i in range(3)]
    assert [sample["text"] for sample in samples] == TEXTS
    assert [int(sample["label"]) for sample in samples] == [0, 0, 1]


def test_text_folder_options(lunar, tmp_path):
    root = _write_text_folder(tmp_path)
    dataset = TextFolderDataset(root, extensions=(".MD",), dtype=np.float16)
    assert dataset.class_names == ["neg", "pos"] and dataset.num_classes == 2
    assert len(dataset) == 1
    assert_tree(dataset[0], {"text": "ignored", "label": np.array([1, 0], dtype=np.float16)})


@pytest.mark.parametrize("text", [".", "news"])
@known("K-797")
def test_csv_text_equal_to_a_directory_name(lunar, tmp_path, monkeypatch, text):
    """Without text_root the column holds texts, also when a file has the same name."""
    (tmp_path / "news").mkdir()
    monkeypatch.chdir(tmp_path)
    dataset = CSVTextDataset(_write(tmp_path / "a.csv", f"text,label\n{text},1\n"))
    assert dataset[0]["text"] == text


@known("K-797")
def test_csv_text_missing_file(lunar, tmp_path):
    """The name of a missing file must not become the text of the sample."""
    csv_file = _write(tmp_path / "a.csv", "path,label\nmissing.txt,1\n")
    with pytest.raises(FileNotFoundError, match="missing"):
        CSVTextDataset(csv_file, text_col="path", text_root=str(tmp_path))[0]


@pytest.mark.parametrize("tokenizer", [None, CharTokenizer()], ids=["text", "tokens"])
@known("K-801")
def test_jsonl_one_hot_dtype(lunar, tmp_path, tokenizer):
    # With tokens the dtype is ignored, without them also one_hot.
    file = _write_jsonl(tmp_path / "a.jsonl", [{"text": "a", "label": 1}])
    dataset = JSONLTextDataset(
        file, tokenizer=tokenizer, one_hot=True, num_classes=3, dtype=np.float16
    )
    assert_tree(dataset[0]["label"], np.array([0, 1, 0], dtype=np.float16))


def test_csv_text_one_hot_dtype(lunar, tmp_path):
    csv_file = _write(tmp_path / "a.csv", "text,label\na,1\n")
    dataset = CSVTextDataset(csv_file, one_hot=True, num_classes=3, dtype=np.float16)
    assert_tree(dataset[0]["label"], np.array([0, 1, 0], dtype=np.float16))


ONE_HOT = {
    "sequence": lambda path, label: SequenceDataset(
        [[1]], [label], one_hot=True, num_classes=2
    ),
    "csv_text": lambda path, label: CSVTextDataset(
        _write(path / "a.csv", f"text,label\na,{label}\n"), one_hot=True, num_classes=2
    ),
    "jsonl": lambda path, label: JSONLTextDataset(
        _write_jsonl(path / "a.jsonl", [{"text": "a", "label": label}]),
        tokenizer=CharTokenizer(),
        one_hot=True,
        num_classes=2,
    ),
    "csv_images": lambda path, label: CSVImageDataset(
        _write(path / "a.csv", f"path,label\na.png,{label}\n"),
        img_root=str(path),
        one_hot=True,
        num_classes=2,
    ),
}


@pytest.mark.parametrize("label", [pytest.param(-1, marks=known("K-802")), 5])
@pytest.mark.parametrize("name", ONE_HOT)
def test_one_hot_label_out_of_range(lunar, tmp_path, name, label):
    """Index -1 selects the last row of the identity matrix, so -1 became the last class."""
    if name == "csv_images":
        pytest.importorskip("PIL")
        _write_image(tmp_path / "a.png", _image(0))
    with pytest.raises((ValueError, IndexError), match=str(label)):
        ONE_HOT[name](tmp_path, label)[0]


# ----------------------------------------------------------------------
# Missing files, columns and empty folders
# ----------------------------------------------------------------------
FROM_PATH = {
    "image_folder": ImageDataset,
    "csv_images": CSVImageDataset,
    "text_folder": TextFolderDataset,
    "csv_text": CSVTextDataset,
    "jsonl": JSONLTextDataset,
    "text_file": TextFileDataset,
}


@pytest.mark.parametrize("name", FROM_PATH)
def test_missing_path(lunar, tmp_path, name):
    with pytest.raises(FileNotFoundError, match="no_such_name"):
        FROM_PATH[name](str(tmp_path / "no_such_name"))


@pytest.mark.parametrize("content", ["nothing", "empty_class", "other_files"])
@pytest.mark.parametrize("name", ["image_folder", "text_folder"])
@known("K-799")
def test_folder_without_samples(lunar, tmp_path, name, content):
    root = tmp_path / "my_data"
    root.mkdir()
    if content != "nothing":
        (root / "class_a").mkdir()
    if content == "other_files":
        _write(root / "class_a" / "table.csv", "a,b\n")
    with pytest.raises((ValueError, FileNotFoundError), match="my_data"):
        FROM_PATH[name](str(root))


@pytest.mark.parametrize(
    "build, missing, present",
    [
        pytest.param(
            lambda path: CSVTextDataset(path, text_col="body", label_col="kind"),
            "body",
            "title",
            id="csv_text-text",
        ),
        pytest.param(
            lambda path: CSVTextDataset(path, text_col="title", label_col="category"),
            "category",
            "kind",
            id="csv_text-label",
        ),
        pytest.param(CSVImageDataset, "path", "title", id="csv_images"),
    ],
)
@known("K-798")
def test_missing_column(lunar, tmp_path, build, missing, present):
    """The error names the missing column and the columns of the file."""
    csv_file = _write(tmp_path / "a.csv", "title,kind\na,1\n")
    with pytest.raises(ValueError) as error:
        build(csv_file)[0]
    assert missing in str(error.value) and present in str(error.value)


@known("K-798")
def test_missing_jsonl_text(lunar, tmp_path):
    """With a tokenizer a row without the text would silently stay without tokens."""
    file = _write_jsonl(tmp_path / "a.jsonl", [{"body": "a", "label": 1}])
    with pytest.raises(ValueError, match="text"):
        JSONLTextDataset(file, tokenizer=CharTokenizer())[0]


# ----------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------
def _image_dataset(kind, path, image, **options):
    """One image of the class with index 1 out of two."""
    _write_image(path / "images" / "b" / "1.png", image)
    (path / "images" / "a").mkdir(exist_ok=True)
    if kind == "folder":
        return ImageDataset(str(path / "images"), **options)
    csv_file = _write(path / "a.csv", "path|label\nb/1.png|1\n")
    return CSVImageDataset(csv_file, str(path / "images"), delimiter="|", **options)


@pytest.mark.parametrize("kind", ["folder", "csv"])
def test_image_options(lunar, tmp_path, kind):
    pytest.importorskip("PIL")
    image = _image(0)
    seen = []

    def transform(x):
        seen.append((type(x), x.dtype, x.shape))
        return x[:, ::-1]

    dataset = _image_dataset(
        kind,
        tmp_path,
        image,
        size=(4, 4),
        transform=transform,
        target_transform=lambda label: label + 2,
        return_path=True,
        label_dtype=np.int32,
        x_dtype=np.float16,
    )
    x, y, path = dataset[0]
    assert seen == [(np.ndarray, np.float32, (3, 4, 4))]
    assert_tree(x, _pixels(image[::-1], np.float16))
    assert_tree(y, np.array(3, dtype=np.int32))
    assert path.replace("\\", "/").endswith("images/b/1.png")


@pytest.mark.parametrize("kind", ["folder", "csv"])
def test_image_one_hot_target_transform(lunar, tmp_path, kind):
    pytest.importorskip("PIL")
    dataset = _image_dataset(
        kind, tmp_path, _image(0), one_hot=True, target_transform=lambda y: 0.5 * y
    )
    assert_tree(dataset[0][1], np.array([0, 0.5]))
    if kind == "csv":
        dataset = _image_dataset(kind, tmp_path, _image(0), one_hot=True, num_classes=4)
        assert_tree(dataset[0][1], np.array([0.0, 1, 0, 0]))


@pytest.mark.parametrize("kind", ["folder", "csv"])
def test_image_resize_and_grayscale(lunar, tmp_path, kind):
    """A constant image keeps its value at any size. A grayscale file gives three channels."""
    pytest.importorskip("PIL")
    image = np.full((7, 5), 51, dtype=np.uint8)
    x, _ = _image_dataset(kind, tmp_path, image, size=(6, 6))[0]
    assert_tree(x, np.full((3, 6, 6), 0.2), rtol=1e-7)
    assert _image_dataset(kind, tmp_path, image)[0][0].shape == (3, 64, 64)


@pytest.mark.parametrize("kind", ["folder", "csv"])
@known("K-808")
def test_image_size_is_height_and_width(lunar, tmp_path, kind):
    """Like out_size and size in lunarlearn.data.augmentation. Pillow expects (W, H)."""
    pytest.importorskip("PIL")
    image = _image(0, (6, 4))
    x, _ = _image_dataset(kind, tmp_path, image, size=(6, 4))[0]
    assert_tree(x, _pixels(image), rtol=2e-7)


@pytest.mark.parametrize("kind", ["folder", "csv"])
def test_images_without_pillow(lunar, tmp_path, monkeypatch, kind):
    _write(tmp_path / "a" / "1.png", "")
    csv_file = _write(tmp_path / "a.csv", "path,label\na/1.png,0\n")
    monkeypatch.setitem(sys.modules, "PIL", None)
    dataset = (
        ImageDataset(str(tmp_path))
        if kind == "folder"
        else CSVImageDataset(csv_file, img_root=str(tmp_path))
    )
    assert len(dataset) == 1
    with pytest.raises(ImportError, match="pip install pillow"):
        dataset[0]


# ----------------------------------------------------------------------
# Wrappers
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "to_tensor, base, expected",
    [(None, False, False), (None, True, True), (True, True, True), (False, False, False)],
)
@pytest.mark.parametrize("wrapper", [AugmentedDataset, CacheDataset, "subset", "iterable"])
def test_wrapper_follows_the_base_dataset(lunar, wrapper, to_tensor, base, expected):
    x, y = _pairs()
    dataset = ArrayDataset(x, y, to_tensor=base)
    if wrapper == "subset":
        wrapped = SubsetDataset(dataset, [1, 0], to_tensor=to_tensor)
    elif wrapper == "iterable":
        stream = GeneratorDataset(lambda: zip(x[[1]], y[[1]], strict=True), to_tensor=base)
        wrapped = AugmentedIterableDataset(stream, to_tensor=to_tensor)
    else:
        wrapped = wrapper(dataset, to_tensor=to_tensor)
    assert wrapped.to_tensor is expected
    sample = next(iter(wrapped)) if wrapper == "iterable" else wrapped[0 if wrapper == "subset" else 1]
    assert_tree(sample[0], x[1], tensor=expected)


@pytest.mark.parametrize("iterable", [False, True])
@known("K-796")
def test_augmented_tensors_from_a_numpy_transform(lunar, iterable):
    """The base gives tensors, but the transform returns arrays."""
    x, y = _pairs()

    def transform(sample):
        return sample[0].data * 2, sample[1].data

    if iterable:
        base = GeneratorDataset(lambda: iter([(x[0], np.asarray(y[0]))]), to_tensor=True)
        sample = next(iter(AugmentedIterableDataset(base, transform)))
    else:
        sample = AugmentedDataset(ArrayDataset(x, y, to_tensor=True), transform)[0]
    assert_tree(sample, (x[0] * 2, np.asarray(y[0])), tensor=True)


@known("K-748")
def test_apply_to_xy_is_public(lunar):
    assert augmentation.ApplyToXY is ApplyToXY
    assert "ApplyToXY" in augmentation.__all__


def test_apply_to_xy_in_augmented_dataset(device):
    x, y = _pairs()
    base = ArrayDataset(x, y)
    images = AugmentedDataset(base, ApplyToXY(lambda image: image[:, ::-1]))
    assert_tree(images[1], (x[1][:, ::-1], np.asarray(y[1])))
    both = AugmentedDataset(base, ApplyToXY(xy_transform=lambda a, b: (a + 1, b * 3)))
    assert_tree(both[1], (x[1] + 1, np.asarray(y[1] * 3)))
    assert_tree(ApplyToXY(abs)((-1, 2, "path")), (1, 2, "path"))
    for sample in ({"x": 1, "y": 2}, (1,)):
        with pytest.raises(TypeError, match="ApplyToXY"):
            ApplyToXY(abs)(sample)


def test_lazy_dataset_loads_only_the_requested_sample(lunar):
    calls = []

    def load(i):
        calls.append(i)
        return i, -i

    dataset = LazyDataset(load, 10)
    assert len(dataset) == 10 and calls == []
    assert dataset[7] == (7, -7) and calls == [7]


def test_paired_dataset_of_any_objects(lunar):
    dataset = PairedDataset(["a", "b"], [[1], [2, 3]])
    assert dataset[1] == ("b", [2, 3])


SAMPLES = {
    "dict": [{"image": 1, "boxes": 2}, {"image": 3, "boxes": 4}],
    "triple": [(1, 2, 3), (4, 5, 6)],
    "array": [np.zeros((2, 3)), np.ones((2, 3))],
    "text": ["ab", "cd"],
}


@pytest.mark.parametrize("structure", SAMPLES)
@pytest.mark.parametrize("wrapper", ["lazy", "concat", "mixed"])
@known("K-791")
def test_wrappers_keep_any_sample(lunar, wrapper, structure):
    """A dict with two keys was unpacked into the names of its keys."""
    samples = SAMPLES[structure]
    dataset = {
        "lazy": lambda: LazyDataset(samples.__getitem__, 2),
        "concat": lambda: ConcatDataset([samples[:1], samples[1:]]),
        "mixed": lambda: MixedDataset([samples[:1], samples[1:]], [0, 1]),
    }[wrapper]()
    assert_tree(dataset[1], samples[1])


def test_concat_dataset_boundaries(lunar):
    parts = [[(i, i)] * n for i, n in enumerate([2, 0, 1, 3])]
    dataset = ConcatDataset(parts)
    assert len(dataset) == 6
    assert [dataset[i][0] for i in range(6)] == [0, 0, 2, 3, 3, 3]
    with pytest.raises(IndexError):
        dataset[6]


@known("K-792")
def test_concat_dataset_negative_index(lunar):
    dataset = ConcatDataset([[(0, 0), (1, 1)], [(2, 2), (3, 3), (4, 4)]])
    assert [dataset[-i][0] for i in range(1, 6)] == [4, 3, 2, 1, 0]
    with pytest.raises(IndexError):
        dataset[-6]


@known("K-792")
def test_concat_dataset_without_datasets(lunar):
    with pytest.raises(ValueError, match="datasets"):
        ConcatDataset([])


def test_nested_subsets(lunar):
    x, y = _pairs()
    inner = SubsetDataset(ArrayDataset(x, y), [4, 2, 0])
    dataset = SubsetDataset(inner, iter([2, -1, 0]))
    assert_tree([dataset[i] for i in range(3)], _rows(x[[0, 0, 4]], y[[0, 0, 4]]))
    with pytest.raises(IndexError):
        dataset[3]


# ----------------------------------------------------------------------
# MixedDataset
# ----------------------------------------------------------------------
def _mixed_parts(sizes=(2, 4, 3, 5)):
    """Samples (d, i) of sample i in dataset d."""
    return [[(d, i) for i in range(n)] for d, n in enumerate(sizes)]


@known("K-746")
def test_mixed_dataset_follows_set_seed(device):
    dataset = MixedDataset(_mixed_parts())

    def draw(seed):
        backend.set_seed(seed)
        return [dataset[0] for _ in range(50)]

    first = draw(3)
    assert draw(3) == first
    assert draw(4) != first
    # The host generator draws, so the sequence is the same on both devices.
    backend.use_cpu()
    assert draw(3) == first


@pytest.mark.parametrize(
    "probs, expected",
    [
        (None, [0.25, 0.25, 0.25, 0.25]),
        # Weights are divided by their sum. A zero weight is never drawn.
        ([5, 2, 0, 3], [0.5, 0.2, 0, 0.3]),
        ([0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0]),
    ],
    ids=["uniform", "weights", "zero_ends"],
)
def test_mixed_dataset_frequencies(lunar, probs, expected):
    sizes = (2, 4, 3, 5)
    dataset = MixedDataset(_mixed_parts(sizes), probs)
    assert len(dataset) == sum(sizes)
    n = 4000
    draws = [dataset[i % 14] for i in range(n)]
    for d, size in enumerate(sizes):
        # Inside one dataset all samples are equally likely.
        p = expected[d] / size
        for i in range(size):
            # Binomial distribution: 5 standard deviations of the number of draws.
            assert abs(draws.count((d, i)) - n * p) <= 5 * np.sqrt(n * p * (1 - p))


@pytest.mark.parametrize(
    "probs", [[1], [1, 1, 1], [2, -1], [0, 0], [np.nan, 1], []], ids=str
)
@known("K-746")
def test_mixed_dataset_rejects_probabilities(lunar, probs):
    with pytest.raises(ValueError, match="sampling_probs"):
        MixedDataset(_mixed_parts((2, 3)), probs)


def test_mixed_dataset_keeps_probabilities_of_the_user(lunar):
    probs = [3, 1]
    MixedDataset(_mixed_parts((2, 3)), probs)[0]
    assert probs == [3, 1]


# ----------------------------------------------------------------------
# CacheDataset
# ----------------------------------------------------------------------
class CountedReads(Dataset):
    def __init__(self, samples):
        super().__init__()
        self.samples, self.reads = samples, []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        self.reads.append(index)
        return self.samples[index]


def test_cache_drops_the_least_recently_used_sample(lunar):
    base = CountedReads(list("abc"))
    dataset = CacheDataset(base, max_size=2)
    assert len(dataset) == 3
    # Reading 0 again makes 1 the oldest sample, so 2 replaces 1.
    assert [dataset[i] for i in (0, 1, 0, 2, 0, 1)] == list("abacab")
    assert base.reads == [0, 1, 2, 1]


def test_cache_without_a_limit(lunar):
    base = CountedReads(list(range(50)))
    dataset = CacheDataset(base, max_size=None)
    for _ in range(2):
        assert [dataset[np.int64(i)] for i in range(50)] == list(range(50))
    assert base.reads == list(range(50))


def test_cache_requires_a_map_style_dataset(lunar):
    with pytest.raises(TypeError, match="map-style"):
        CacheDataset(GeneratorDataset(lambda: iter([1])))


def _overwrite(sample):
    """Change every array of a sample in place, like a transform that works on its input."""
    if isinstance(sample, Tensor):
        sample.data[...] = -1
    elif isinstance(sample, np.ndarray):
        sample[...] = -1
    elif isinstance(sample, dict):
        for value in sample.values():
            _overwrite(value)
        sample["new"] = 0
    elif isinstance(sample, (tuple, list)):
        for value in sample:
            _overwrite(value)


X = np.arange(6.0).reshape(2, 3)
CACHED = {
    "array": lambda x: x,
    "tuple": lambda x: (x, 1),
    "list": lambda x: [x, x],
    "dict": lambda x: {"image": x, "name": "a"},
    "nested": lambda x: {"views": [(x, 1)], "meta": {"mask": x}},
    "tensor": lambda x: (Tensor(x), 1),
}


@pytest.mark.parametrize("structure", CACHED)
@known("K-748")
def test_cache_copy_protects_the_arrays(lunar, structure):
    data = X.copy()
    dataset = CacheDataset([CACHED[structure](data)], copy=True)
    # Both the sample that fills the cache and a cached one are independent copies.
    for _ in range(3):
        sample = dataset[0]
        tensor = structure == "tensor"
        assert_tree(sample, CACHED["tuple" if tensor else structure](X), tensor=tensor)
        _overwrite(sample)
    np.testing.assert_array_equal(data, X)


def test_cache_without_copy_returns_the_same_object(lunar):
    dataset = CacheDataset(CountedReads([(X, 1)]))
    assert dataset[0] is dataset[0]


@known("K-748")
def test_cache_documents_shared_samples(lunar):
    """copy=False returns the cached arrays, so changing them changes later reads."""
    assert "copy=False" in CacheDataset.__doc__
