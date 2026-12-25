"""Batch contents, normalization and device transfers on small in-memory datasets."""

import numpy as np
import pytest
import torch

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.collate import collate_xy_stack
from lunarlearn.data.dataloader.datasets import (
    ArrayDataset,
    DictDataset,
    GeneratorDataset,
    IterableDataset,
    SubsetDataset,
)
from lunarlearn.data.dataloader.utils import compute_channel_mean_std
from lunarlearn.nn.loss import CrossEntropy
from tests.data.dataloader.checks import assert_tree, host, known


def _pairs(n=11):
    ids = np.arange(n, dtype=np.int64)
    return np.column_stack((ids, ids**2)).astype(np.float32), 3 * ids + 2


@pytest.mark.parametrize("n", [0, 1, 4, 11])
def test_batches_match_torch(lunar, n):
    x, y = _pairs(n)
    dataset = ArrayDataset(x, y)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, to_tensor=False)
    reference = torch.utils.data.DataLoader(
        list(zip(x, y, strict=True)), batch_size=4, shuffle=False
    )
    assert len(loader) == len(reference)
    for (a, b), (u, v) in zip(loader, reference, strict=True):
        np.testing.assert_array_equal(a, u.numpy(), strict=True)
        np.testing.assert_array_equal(b, v.numpy(), strict=True)


def test_shuffle_epochs(lunar):
    x, y = _pairs()
    loader = DataLoader(ArrayDataset(x, y), batch_size=4, shuffle=True)

    def epoch():
        a, b = zip(*loader, strict=True)
        rows = np.concatenate([t.data for t in a])
        labels = np.concatenate([t.data for t in b])
        ids = rows[:, 0].astype(int)
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(y)))
        np.testing.assert_array_equal(rows, x[ids])
        np.testing.assert_array_equal(labels, y[ids])
        return ids

    backend.set_seed(31)
    first, second = epoch(), epoch()
    assert not np.array_equal(first, np.arange(len(y)))
    assert not np.array_equal(first, second)
    backend.set_seed(31)
    np.testing.assert_array_equal(epoch(), first)
    np.testing.assert_array_equal(epoch(), second)


@pytest.mark.parametrize("field", [0, 1], ids=["images", "labels"])
def test_tensor_dtype(lunar, field):
    x, y = _pairs(4)
    data = (x.reshape(4, 1, 1, 2), y)
    batch = next(iter(DataLoader(ArrayDataset(*data), shuffle=False)))
    assert isinstance(batch[field], Tensor)
    np.testing.assert_array_equal(batch[field].data, data[field], strict=True)


def test_array_dataset_tensor_types(lunar):
    x, y = _pairs()
    a, b = ArrayDataset(x, y, to_tensor=True)[2]
    np.testing.assert_array_equal(a.data, x[2], strict=True)
    np.testing.assert_array_equal(b.data, np.asarray(y[2]), strict=True)


def test_cross_entropy_batch(lunar):
    x = np.array([[1, 2, -1], [3, 0, 2]], dtype=np.float32)
    y = np.array([1, 0], dtype=np.int64)
    logits, labels = next(iter(DataLoader(ArrayDataset(x, y), shuffle=False)))
    expected = torch.nn.functional.cross_entropy(
        torch.from_numpy(x), torch.from_numpy(y)
    )
    assert CrossEntropy(eps=0)(logits, labels).item() == pytest.approx(expected.item())


@pytest.mark.parametrize("size", [0, -2])
def test_invalid_batch_size(lunar, size):
    with pytest.raises(ValueError, match="batch_size"):
        DataLoader(ArrayDataset(*_pairs()), batch_size=size)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("n", [2, 8, 11])
def test_drop_last(lunar, n, stream):
    x, y = _pairs(n)
    dataset = (
        GeneratorDataset(lambda: zip(x, y, strict=True), length=n)
        if stream
        else ArrayDataset(x, y)
    )
    loader = DataLoader(
        dataset, batch_size=4, shuffle=False, drop_last=True, to_tensor=False
    )
    assert len(loader) == n // 4
    batches = list(loader)
    assert len(batches) == len(loader)
    for i, (a, b) in enumerate(batches):
        np.testing.assert_array_equal(a, x[4 * i : 4 * i + 4])
        np.testing.assert_array_equal(b, y[4 * i : 4 * i + 4])


def test_unsized_stream(lunar):
    x, y = _pairs(5)
    loader = DataLoader(GeneratorDataset(lambda: zip(x, y, strict=True)), batch_size=3)
    with pytest.raises(TypeError):
        len(loader)
    batches = list(loader)
    assert [a.data.shape for a, _ in batches] == [(3, 2), (2, 2)]
    np.testing.assert_array_equal(np.concatenate([a.data for a, _ in batches]), x)
    np.testing.assert_array_equal(np.concatenate([b.data for _, b in batches]), y)


def test_custom_collate(lunar):
    def collate(samples):
        return {"sizes": np.array([len(row) for row in samples]), "names": samples}

    batches = list(
        DataLoader(["aa", "b", "ccc"], batch_size=2, shuffle=False, collate_fn=collate)
    )
    assert [b["names"] for b in batches] == [["aa", "b"], ["ccc"]]
    np.testing.assert_array_equal(batches[0]["sizes"].data, [2, 1])
    np.testing.assert_array_equal(batches[1]["sizes"].data, [3])


def test_dict_normalize_key(lunar):
    x, y = _pairs(3)
    dataset = DictDataset({"target": y, "features": x})
    loader = DataLoader(
        dataset,
        shuffle=False,
        normalize=True,
        normalize_key="features",
        mean=[1, 2],
        std=[2, 4],
        eps=0.5,
        to_tensor=False,
    )
    batch = next(iter(loader))
    np.testing.assert_allclose(batch["features"], (x - [1, 2]) / [2.5, 4.5])
    np.testing.assert_array_equal(batch["target"], y, strict=True)


def test_nested_collate(lunar):
    rows = [{"pair": (np.arange(i), i), "name": str(i)} for i in (2, 3)]
    batch = next(iter(DataLoader(rows, shuffle=False, to_tensor=False)))
    assert batch["name"] == ["2", "3"]
    arrays, ids = batch["pair"]
    assert isinstance(arrays, list)
    for array, n in zip(arrays, [2, 3], strict=True):
        np.testing.assert_array_equal(array, np.arange(n))
    np.testing.assert_array_equal(ids, [2, 3])


def test_dict_metadata(lunar):
    rows = [{"name": "a", "note": None}, {"name": "b", "note": None}]
    batch = next(iter(DataLoader(DictDataset(rows), shuffle=False)))
    assert batch == {"name": ["a", "b"], "note": [None, None]}


@pytest.mark.parametrize(
    "shape,channel,source",
    [
        pytest.param(
            shape,
            channel,
            source,
            id=f"{layout}-{source}",
        )
        for layout, shape, channel, issue in [
            ("nchw", (5, 2, 3, 4), 1, None),
            ("table", (5, 2), 1, "K-335"),
            ("nhwc", (5, 3, 4, 2), 3, "K-277"),
            ("negative", (5, 3, 4, 2), -1, "K-277"),
        ]
        for source in ("provided", "dataset", "stats_from")
    ],
)
def test_normalization(lunar, shape, channel, source):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    y = np.arange(len(x), dtype=np.int64)
    options = {}
    if source == "provided":
        mean, std = np.array([2, 5]), np.array([3, 7])
        options.update(mean=mean, std=std)
    else:
        ref = x
        if source == "stats_from":
            ref = x[:3] * 2 + 5
            options["stats_from"] = ArrayDataset(ref, y[:3])
        axes = tuple(i for i in range(x.ndim) if i != channel % x.ndim)
        mean, std = ref.mean(axis=axes), ref.std(axis=axes)
    broadcast = [1] * x.ndim
    broadcast[channel] = 2
    expected = (x - mean.reshape(broadcast)) / std.reshape(broadcast)
    loader = DataLoader(
        ArrayDataset(x, y),
        batch_size=2,
        normalize=True,
        shuffle=False,
        channel_dim=channel,
        to_tensor=False,
        **options,
    )
    a, b = zip(*loader, strict=True)
    np.testing.assert_allclose(np.concatenate(a), expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.concatenate(b), y, strict=True)


def test_sample_statistics(lunar):
    images = np.arange(60).reshape(5, 2, 3, 2)
    rows = [{"label": i, "pixels": x} for i, x in enumerate(images)]
    mean, std = compute_channel_mean_std(
        rows, channel_dim=-1, max_samples=3, get_x=lambda row: row["pixels"], eps=0.25
    )
    np.testing.assert_allclose(mean, images[:3].mean(axis=(0, 1, 2)))
    np.testing.assert_allclose(std, np.sqrt(images[:3].var(axis=(0, 1, 2)) + 0.25))


@pytest.mark.gpu
def test_gpu_default_device(lunar, gpu):
    backend.use_gpu()
    x, y = _pairs()
    a, b = next(iter(DataLoader(ArrayDataset(x, y), shuffle=False)))
    for tensor, expected in ((a, x), (b, y)):
        assert isinstance(tensor, Tensor) and tensor.device == "gpu"
        assert isinstance(tensor.data, gpu.ndarray)
        np.testing.assert_array_equal(gpu.asnumpy(tensor.data), expected)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "options",
    [
        pytest.param(
            {}, id="default"
        ),
        pytest.param(
            {"to_tensor": False},
            id="arrays",
        ),
        pytest.param(
            {"normalize": True, "to_tensor": False},
            id="normalized",
        ),
        pytest.param(
            {"normalize": True},
            id="normalized-tensor",
        ),
    ],
)
def test_gpu_batches(lunar, gpu, options):
    x, y = _pairs(5)
    dataset = ArrayDataset(x.reshape(5, 2, 1, 1), y)
    if options.get("normalize"):
        options = dict(options, mean=[1, 2], std=[2, 4])
    cpu = list(
        DataLoader(
            dataset,
            batch_size=3,
            shuffle=False,
            to_tensor=False,
            **{k: v for k, v in options.items() if k != "to_tensor"},
        )
    )
    backend.use_gpu()
    loader = DataLoader(dataset, batch_size=3, shuffle=False, **options)
    for batch, reference in zip(loader, cpu, strict=True):
        for value, expected in zip(batch, reference, strict=True):
            if options.get("to_tensor", True):
                assert isinstance(value, Tensor) and value.device == "gpu"
                value = value.data
            assert isinstance(value, gpu.ndarray)
            np.testing.assert_allclose(gpu.asnumpy(value), expected, strict=True)


@pytest.mark.gpu
def test_gpu_index_transfers(lunar, gpu, monkeypatch):
    backend.use_gpu()
    permutation = gpu.random.permutation
    transfers = []

    class Indices(gpu.ndarray):
        # CuPy also calls get() for int(index) on a zero-dimensional view.
        def get(self, *args, **kwargs):
            transfers.append(self.shape)
            return super().get(*args, **kwargs)

    class CheckedDataset(ArrayDataset):
        def __getitem__(self, index):
            assert isinstance(index, int)
            return super().__getitem__(index)

    backend.set_seed(23)
    expected = gpu.asnumpy(permutation(11))
    backend.set_seed(23)
    monkeypatch.setattr(
        gpu.random, "permutation", lambda n: permutation(n).view(type=Indices)
    )
    loader = DataLoader(CheckedDataset(*_pairs()), batch_size=4, shuffle=True)
    ids = np.concatenate([gpu.asnumpy(a.data)[:, 0] for a, _ in loader])
    np.testing.assert_array_equal(ids, expected)
    assert transfers == [(11,)]


# ----------------------------------------------------------------------
# Batches compared with slices of the arrays
# ----------------------------------------------------------------------
class Stream(IterableDataset):
    """Samples of a map-style dataset read one after another, without a length."""

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def __iter__(self):
        return (self.dataset[i] for i in range(len(self.dataset)))


def _slices(n, size, drop_last=False):
    """Slice of the samples of every batch."""
    batches = [slice(start, min(start + size, n)) for start in range(0, n, size)]
    return [batch for batch in batches if not drop_last or batch.stop - batch.start == size]


def _batches(loader):
    batches = list(loader)
    if not loader.is_iterable:
        assert len(loader) == len(batches)
    return batches


N = 23
TYPES = [np.uint8, np.int64, np.float16, np.float32, np.float64]


def _images(dtype=np.float32, shape=(N, 2, 3, 2)):
    return np.random.RandomState(0).uniform(0, 200, size=shape).astype(dtype)


def _labels(kind, dtype=np.int64):
    labels = np.random.RandomState(1).randint(0, 4, size=N)
    return (labels if kind == "scalar" else np.eye(4)[labels]).astype(dtype)


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("stream", [False, True], ids=["map", "stream"])
@pytest.mark.parametrize("size", [1, 7, N, N + 5])
def test_batch_sizes(device, size, stream, drop_last):
    x, y = _images(), _labels("scalar")
    dataset = ArrayDataset(x, y)
    loader = DataLoader(
        Stream(dataset) if stream else dataset, size, shuffle=False, drop_last=drop_last
    )
    expected = [(x[batch], y[batch]) for batch in _slices(N, size, drop_last)]
    for _ in range(2):
        assert_tree(_batches(loader), expected, device=device, tensor=True)


# The next two tests protect a faster way to take a whole batch from an ArrayDataset. Every
# batch must equal the one stacked from single samples, with the same dtypes.
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("labels", ["scalar", "one_hot"])
@pytest.mark.parametrize("subset", [False, True], ids=["array", "subset"])
@pytest.mark.parametrize("shape", [(N,), (N, 5), (N, 2, 3, 2)], ids=["scalar", "table", "image"])
def test_array_batches(device, dtype, labels, subset, shape):
    # uint8 images stay uint8 without normalize (D-173).
    x, y = _images(dtype, shape), _labels(labels, dtype)
    before = x.copy(), y.copy()
    dataset, order = ArrayDataset(x, y), np.arange(N)
    if subset:
        # Repeated and negative indices, in any order.
        order = np.array([4, -1, 0, 4, 22, 7, 13, -23, 9])
        dataset = SubsetDataset(dataset, order)
    for to_tensor in (False, True):
        loader = DataLoader(dataset, 4, shuffle=False, to_tensor=to_tensor)
        expected = [(x[order[batch]], y[order[batch]]) for batch in _slices(len(order), 4)]
        assert_tree(_batches(loader), expected, device=device, tensor=to_tensor)
    assert_tree((x, y), before)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("labels", ["scalar", "one_hot"])
@pytest.mark.parametrize("subset", [False, True], ids=["array", "subset"])
@known("K-787")
def test_tensor_sample_batches(device, dtype, labels, subset):
    x, y = _images(dtype), _labels(labels, dtype)
    dataset, order = ArrayDataset(x, y, to_tensor=True), np.arange(N)
    if subset:
        order = order[::-2]
        dataset = SubsetDataset(dataset, order)
    expected = [(x[order[batch]], y[order[batch]]) for batch in _slices(len(order), 7)]
    # The samples are tensors already, so to_tensor=False changes nothing.
    for to_tensor in (False, True):
        loader = DataLoader(dataset, 7, shuffle=False, to_tensor=to_tensor)
        assert_tree(_batches(loader), expected, device=device, tensor=True)


def test_batches_do_not_share_memory_with_the_data(device):
    x, y = _images(), _labels("scalar")
    before = x.copy(), y.copy()
    for size in (N, 1):
        for to_tensor in (False, True):
            for images, labels in DataLoader(ArrayDataset(x, y), size, to_tensor=to_tensor):
                for batch in (images, labels):
                    batch = batch.data if to_tensor else batch
                    batch[...] = 0
    assert_tree((x, y), before)


@pytest.mark.parametrize("subset", [False, True], ids=["array", "subset"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_subclass_getitem_is_called_for_every_sample(lunar, shuffle, subset):
    calls = []

    class Scaled(ArrayDataset):
        def __getitem__(self, index):
            calls.append(index)
            x, y = super().__getitem__(index)
            return x * 2, y + 1

    x, y = _images(), np.arange(N)
    dataset = Scaled(x, y)
    if subset:
        dataset = SubsetDataset(dataset, range(N))
    batches = _batches(DataLoader(dataset, 7, shuffle=shuffle, to_tensor=False))
    assert sorted(calls) == list(range(N))
    order = np.concatenate([labels for _, labels in batches]) - 1
    np.testing.assert_array_equal(order, calls)
    np.testing.assert_array_equal(np.concatenate([images for images, _ in batches]), x[order] * 2)


def test_subset_subclass_getitem_is_called(lunar):
    class Named(SubsetDataset):
        def __getitem__(self, index):
            return (*super().__getitem__(index), f"sample {index}")

    x, y = _images(), _labels("scalar")
    (batch,) = DataLoader(
        Named(ArrayDataset(x, y), [5, 2]), shuffle=False, to_tensor=False
    )
    assert_tree(batch, (x[[5, 2]], y[[5, 2]], ["sample 0", "sample 1"]))


def test_getitem_replaced_on_the_class(lunar, monkeypatch):
    """A method replaced after the class was created counts as well."""

    class Labels(ArrayDataset):
        pass

    x, y = _images(), _labels("scalar")
    dataset = Labels(x, y)
    loader = DataLoader(dataset, N, shuffle=False, to_tensor=False)
    assert_tree(_batches(loader), [(x, y)])
    monkeypatch.setattr(Labels, "__getitem__", lambda self, index: self.Y[index])
    assert_tree(_batches(loader), [y])


# ----------------------------------------------------------------------
# Shuffling
# ----------------------------------------------------------------------
@pytest.mark.parametrize("size", [1, 7, N, N + 5])
@pytest.mark.parametrize("drop_last", [False, True])
def test_shuffled_epochs(device, size, drop_last):
    x, y = _images(), np.arange(N)
    loader = DataLoader(ArrayDataset(x, y), size, drop_last=drop_last)

    def epoch():
        batches = _batches(loader)
        if not batches:
            return []
        order = np.concatenate([host(labels) for _, labels in batches])
        np.testing.assert_array_equal(np.concatenate([host(a) for a, _ in batches]), x[order])
        assert len(set(order.tolist())) == len(order)
        return order.tolist()

    backend.set_seed(5)
    first, second = epoch(), epoch()
    assert len(first) == (N // size * size if drop_last else N)
    assert not first or (first != second and first != sorted(first))
    backend.set_seed(5)
    assert (epoch(), epoch()) == (first, second)
    # The order comes from the generator of the active backend. M1-M3 depend on it (D-173).
    backend.set_seed(5)
    assert host(backend.xp.random.permutation(N)).tolist()[: len(first)] == first


# ----------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------
MEAN, STD, EPS = [2.0, 50.0], [4.0, 0.5], 0.25


def _normalized(x, channel_dim):
    """(x - mean) / (std + eps) along the channel axis of one array."""
    shape = [1] * x.ndim
    shape[channel_dim] = 2
    mean, std = np.reshape(MEAN, shape), np.reshape(STD, shape)
    return ((x.astype(np.float64) - mean) / (std + EPS)).astype(backend.DTYPE)


def _varied_images(sizes, channel_dim):
    """Images (2, H, W), or (H, W, 2) for channel_dim=-1. Two has to be the channel axis."""
    rng = np.random.RandomState(3)
    shapes = [(2, h, w) if channel_dim == 1 else (h, w, 2) for h, w in sizes]
    return [rng.uniform(0, 100, size=shape).astype(np.float16) for shape in shapes]


# Two images per batch and two pixels per side: a wrong axis would not raise an error.
SIZES = {"equal": [(2, 2)] * 4, "different": [(2, 2), (2, 3), (3, 2), (2, 4)]}


def _structure(name, images, labels):
    """A batch as a list of samples and as a function of the collated fields."""
    if name == "image":
        return list(images), lambda x, y: x
    if name == "dict":
        rows = [{"label": b, "image": a} for a, b in zip(images, labels, strict=True)]
        return rows, lambda x, y: {"label": y, "image": x}
    kind = {"pair": tuple, "list": list}[name]
    return [kind(row) for row in zip(images, labels, strict=True)], lambda x, y: kind((x, y))


def _tensor_issue(name, tensor, sizes, normalize):
    """K-787: tensors are not stacked and a list of images is not normalized."""
    if tensor:
        return sizes == "equal" or normalize or name != "image"
    return sizes == "different" and normalize


@pytest.mark.parametrize("channel_dim", [1, -1])
@pytest.mark.parametrize("stream", [False, True], ids=["map", "stream"])
@pytest.mark.parametrize(
    "name, tensor, sizes, normalize",
    [
        pytest.param(
            name,
            tensor,
            sizes,
            normalize,
            id=f"{name}-{'tensor' if tensor else 'numpy'}-{sizes}"
            f"-{'normalized' if normalize else 'raw'}",
            marks=[known("K-787")] if _tensor_issue(name, tensor, sizes, normalize) else [],
        )
        for name in ("pair", "list", "dict", "image")
        for tensor in (False, True)
        for sizes in SIZES
        for normalize in (False, True)
    ],
)
def test_sample_structures(device, name, tensor, sizes, normalize, channel_dim, stream):
    images = _varied_images(SIZES[sizes], channel_dim)
    labels = [np.array(i, dtype=np.int32) for i in (3, 1, 2, 0)]
    rows, collated = _structure(name, images, labels)
    if tensor:
        convert = {id(a): Tensor(a, dtype=a.dtype) for a in (*images, *labels)}
        rows, _ = _structure(name, [convert[id(a)] for a in images], [convert[id(a)] for a in labels])
    options = {}
    if normalize:
        options = {"normalize": True, "mean": MEAN, "std": STD, "eps": EPS}
        options |= {"channel_dim": channel_dim, "normalize_key": "image" if name == "dict" else None}
    dataset = GeneratorDataset(lambda: iter(rows)) if stream else rows
    loader = DataLoader(dataset, 2, shuffle=False, **options)

    expected = []
    for batch in _slices(4, 2):
        x = images[batch]
        if normalize:
            # Every image alone, so the reference does not depend on the shape of the batch.
            x = [_normalized(image, 0 if channel_dim == 1 else -1) for image in x]
        x = np.stack(x) if sizes == "equal" else x
        expected.append(collated(x, np.stack(labels[batch])))
    rtol = 1e-12 if device == "cpu" else 1e-5
    before = [image.copy() for image in images]
    # The order of dict keys has its own test (K-788).
    assert_tree(_batches(loader), expected, device=device, tensor=True, rtol=rtol, ordered=False)
    assert_tree(images, before)


@pytest.mark.parametrize("sizes", SIZES)
@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize("fields", [tuple, list])
def test_normalization_after_custom_collate(device, sizes, tensor, fields, request):
    """The first field is the input, also if the function returns the fields in a list."""
    if tensor or sizes == "different":
        request.applymarker(known("K-787"))
    images = _varied_images(SIZES[sizes], 1)
    labels = np.eye(4, 2, dtype=np.float32)
    rows = [
        (Tensor(a, dtype=a.dtype), b) if tensor else (a, b)
        for a, b in zip(images, labels, strict=True)
    ]
    loader = DataLoader(
        rows,
        4,
        shuffle=False,
        collate_fn=lambda batch: fields(collate_xy_stack(batch)),
        normalize=True,
        mean=MEAN,
        std=STD,
        eps=EPS,
    )
    (batch,) = loader
    assert type(batch) is fields
    for a, b in zip(batch[0], images, strict=True):
        assert isinstance(a, Tensor) or sizes == "equal"
        np.testing.assert_allclose(host(a), _normalized(b, 0), rtol=1e-5)
    for a, b in zip(batch[1], labels, strict=True):
        np.testing.assert_array_equal(host(a), b)


@pytest.mark.parametrize("structure", ["image", "pair"])
@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@known("K-787")
def test_statistics_of_images_with_different_sizes(device, structure, tensor):
    """Without mean and std the normalized pixels of an epoch have mean 0 and deviation 1."""
    images = _varied_images([(3, 5), (6, 2), (4, 4), (7, 3)], 1)
    rows = [Tensor(a, dtype=a.dtype) if tensor else a for a in images]
    if structure == "pair":
        rows = [(a, 0) for a in rows]
    batches = _batches(DataLoader(rows, 3, normalize=True))
    if structure == "pair":
        batches = [images for images, _ in batches]
    pixels = np.concatenate(
        [np.reshape(host(a), (2, -1)) for batch in batches for a in batch], axis=1
    )
    np.testing.assert_allclose(pixels.mean(axis=1), 0, atol=1e-5)
    np.testing.assert_allclose(pixels.std(axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("length", [None, 3])
@known("K-748")
def test_stream_without_statistics(lunar, length):
    """A stream can be read once and cannot be indexed, so the statistics must be given."""
    dataset = GeneratorDataset(lambda: iter(_images()), length=length)
    with pytest.raises(ValueError, match="mean") as error:
        DataLoader(dataset, normalize=True)
    assert "std" in str(error.value)


def test_stream_with_statistics_of_another_dataset(device):
    x = _images(np.float32)
    y = np.arange(N)
    loader = DataLoader(
        Stream(ArrayDataset(x, y)), N, normalize=True, stats_from=ArrayDataset(x, y)
    )
    ((images, _),) = loader
    images = host(images)
    np.testing.assert_allclose(images.mean(axis=(0, 2, 3)), 0, atol=1e-5)
    np.testing.assert_allclose(images.std(axis=(0, 2, 3)), 1, atol=1e-5)


@pytest.mark.parametrize("key", [None, "pixels"], ids=["no_key", "wrong_key"])
@known("K-804")
def test_dict_batch_without_the_normalized_field(lunar, key):
    """normalize=True left such a batch unchanged without any message."""
    dataset = DictDataset({"label": np.arange(4), "image": _images()[:4]})
    with pytest.raises((ValueError, KeyError), match="normalize_key"):
        list(DataLoader(dataset, normalize=True, normalize_key=key, mean=MEAN, std=STD))


@known("K-804")
def test_dict_statistics_come_from_the_normalized_field(lunar):
    """The first field was used instead."""
    x = _images(np.float64)
    dataset = DictDataset({"mask": 1000 * x + 7, "image": x})
    (batch,) = DataLoader(dataset, N, normalize=True, normalize_key="image")
    np.testing.assert_allclose(host(batch["image"]).mean(axis=(0, 2, 3)), 0, atol=1e-9)
    np.testing.assert_allclose(host(batch["image"]).std(axis=(0, 2, 3)), 1, atol=1e-9)


@pytest.mark.parametrize("given", [False, pytest.param(True, marks=known("K-805"))])
def test_batch_axis_is_not_a_channel_axis(lunar, given):
    """Two samples and two channels: the batch axis would be normalized without an error."""
    options = {"mean": MEAN, "std": STD} if given else {}
    with pytest.raises(ValueError, match="channel_dim"):
        DataLoader(
            ArrayDataset(_images()[:2], [0, 1]), normalize=True, channel_dim=0, **options
        )


def test_statistics_changed_between_epochs(device):
    """mean and std are read in every epoch, also when an array is changed in place."""
    x, y = _images(np.float64), np.arange(N)
    loader = DataLoader(
        ArrayDataset(x, y), 7, shuffle=False, normalize=True, mean=[0, 0], std=[1, 1], eps=0
    )

    def check(mean, std):
        images = np.concatenate([host(images) for images, _ in loader])
        expected = (x - np.reshape(mean, (2, 1, 1))) / np.reshape(std, (2, 1, 1))
        np.testing.assert_allclose(images, expected, rtol=1e-5, atol=1e-4)

    check([0, 0], [1, 1])
    loader.mean = np.array([3.0, 4.0])
    check([3, 4], [1, 1])
    loader.std = [2, 5]
    check([3, 4], [2, 5])
    loader.mean[0] = 50
    check([50, 4], [2, 5])


@pytest.mark.gpu
@pytest.mark.parametrize("shuffle", [False, True])
def test_gpu_switched_between_epochs(lunar, gpu, shuffle):
    """One loader, with statistics computed on CPU, follows the active device and dtype."""
    x, y = _images(np.float64), np.arange(N)
    loader = DataLoader(ArrayDataset(x, y), 7, shuffle=shuffle, normalize=True)
    mean, std = x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3))
    expected = (x - mean[:, None, None]) / std[:, None, None]
    for device, dtype in [("cpu", "float64"), ("gpu", "float32"), ("cpu", "float32"),
                          ("gpu", "float64"), ("cpu", "float64")]:  # fmt: skip
        if device == "gpu":
            backend.use_gpu()
        else:
            backend.use_cpu()
        backend.set_dtype(dtype)
        count = 0
        for images, labels in loader:
            assert images.device == labels.device == device
            assert images.dtype == dtype and labels.dtype == y.dtype
            rows = host(labels)
            np.testing.assert_allclose(host(images), expected[rows], rtol=1e-4, atol=1e-5)
            count += len(rows)
        assert count == N


def test_error_inside_a_sample(lunar):
    """An error inside a sample reaches the user."""

    class Broken(ArrayDataset):
        def __getitem__(self, index):
            raise RuntimeError(f"cannot read sample {index}")

    with pytest.raises(RuntimeError, match="cannot read sample 0"):
        next(iter(DataLoader(Broken(_images(), np.arange(N)), shuffle=False)))
