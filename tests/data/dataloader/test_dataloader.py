"""Batch contents, normalization and device transfers on small in-memory datasets."""

import numpy as np
import pytest
import torch

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import (
    ArrayDataset,
    DictDataset,
    GeneratorDataset,
)
from lunarlearn.data.dataloader.utils import compute_channel_mean_std
from lunarlearn.nn.loss import CrossEntropy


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
@pytest.mark.xfail(strict=True, reason="K-274")
def test_tensor_dtype(lunar, field):
    x, y = _pairs(4)
    data = (x.reshape(4, 1, 1, 2), y)
    batch = next(iter(DataLoader(ArrayDataset(*data), shuffle=False)))
    assert isinstance(batch[field], Tensor)
    np.testing.assert_array_equal(batch[field].data, data[field], strict=True)


@pytest.mark.xfail(strict=True, reason="K-337")
def test_array_dataset_tensor_types(lunar):
    x, y = _pairs()
    a, b = ArrayDataset(x, y, to_tensor=True)[2]
    np.testing.assert_array_equal(a.data, x[2], strict=True)
    np.testing.assert_array_equal(b.data, np.asarray(y[2]), strict=True)


@pytest.mark.xfail(strict=True, reason="K-274")
def test_cross_entropy_batch(lunar):
    x = np.array([[1, 2, -1], [3, 0, 2]], dtype=np.float32)
    y = np.array([1, 0], dtype=np.int64)
    logits, labels = next(iter(DataLoader(ArrayDataset(x, y), shuffle=False)))
    expected = torch.nn.functional.cross_entropy(
        torch.from_numpy(x), torch.from_numpy(y)
    )
    assert CrossEntropy(eps=0)(logits, labels).item() == pytest.approx(expected.item())


@pytest.mark.parametrize("size", [0, -2])
@pytest.mark.xfail(strict=True, reason="K-277")
def test_invalid_batch_size(lunar, size):
    with pytest.raises(ValueError, match="batch_size"):
        DataLoader(ArrayDataset(*_pairs()), batch_size=size)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("n", [2, 8, 11])
@pytest.mark.xfail(strict=True, reason="K-277")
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


@pytest.mark.xfail(strict=True, reason="K-336")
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
            marks=pytest.mark.xfail(strict=True, reason=issue)
            if issue and source != "provided"
            else (),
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
            {}, id="default", marks=pytest.mark.xfail(strict=True, reason="K-274")
        ),
        pytest.param(
            {"to_tensor": False},
            id="arrays",
            marks=pytest.mark.xfail(strict=True, reason="K-223"),
        ),
        pytest.param(
            {"normalize": True, "to_tensor": False},
            id="normalized",
            marks=pytest.mark.xfail(strict=True, reason="K-223"),
        ),
        pytest.param(
            {"normalize": True},
            id="normalized-tensor",
            marks=pytest.mark.xfail(strict=True, reason="K-223"),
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
@pytest.mark.xfail(strict=True, reason="K-278")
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
