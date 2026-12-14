"""Offline IDX fixtures and one opt-in download of the original MNIST files."""

import gzip
import hashlib
import io
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.datasets import ArrayDataset, DatasetBundle
from lunarlearn.data.datasets import datasets, utils
from lunarlearn.data.datasets.datasets import load_mnist


def _idx(labels):
    pixels = np.zeros((len(labels), 28, 28), dtype=np.uint8)
    pixels[:, 0, 1] = labels * 23
    pixels[:, 3, 5] = 255
    images = struct.pack(">4I", 2051, len(labels), 28, 28) + pixels.tobytes()
    targets = struct.pack(">2I", 2049, len(labels)) + labels.tobytes()
    return pixels, gzip.compress(images), gzip.compress(targets)


@pytest.fixture
def mini(tmp_path, monkeypatch):
    folder = tmp_path / "mnist"
    folder.mkdir()
    arrays = {}
    for split, prefix, digits in [
        ("train", "train", [7, 0, 3, 9, 2]),
        ("test", "t10k", [4, 1]),
    ]:
        labels = np.array(digits, dtype=np.uint8)
        pixels, images, targets = _idx(labels)
        (folder / f"{prefix}-images-idx3-ubyte.gz").write_bytes(images)
        (folder / f"{prefix}-labels-idx1-ubyte.gz").write_bytes(targets)
        arrays[split] = pixels[:, None], labels
    arrays["all"] = tuple(
        np.concatenate(parts) for parts in zip(*arrays.values(), strict=True)
    )

    # Substitute the small archives at the download boundary. Test real MD5 separately.
    def local_file(mirrors, filename, fpath, *, expected_md5):
        assert Path(fpath) == folder / filename and Path(fpath).is_file()
        return fpath

    monkeypatch.setattr(datasets, "_download_from_mirrors", local_file)
    return arrays


@pytest.mark.parametrize("kind", ["images", "labels"])
def test_idx(tmp_path, kind):
    labels = np.array([3, 8], dtype=np.uint8)
    pixels, images, targets = _idx(labels)
    if kind == "images":
        parser, payload, expected = utils._parse_idx_gz_images, images, pixels
    else:
        parser, payload, expected = utils._parse_idx_gz_labels, targets, labels
    path = tmp_path / "data.gz"
    path.write_bytes(payload)
    np.testing.assert_array_equal(parser(path), expected, strict=True)
    path.write_bytes(gzip.compress(bytes(4) + gzip.decompress(payload)[4:]))
    with pytest.raises(ValueError, match="magic"):
        parser(path)


@pytest.mark.parametrize("subset", ["train", "test", "all"])
@pytest.mark.parametrize("normalize", [False, True])
def test_mnist_arrays(lunar, tmp_path, mini, subset, normalize):
    x, y = load_mnist(
        data_home=tmp_path, subset=subset, normalize=normalize, dtype=np.float32
    )
    pixels, labels = mini[subset]
    expected = pixels.astype(np.float32)
    if normalize:
        expected /= 255
        assert (x.min(), x.max()) == (0, 1)
    np.testing.assert_array_equal(x, expected, strict=True)
    np.testing.assert_array_equal(y, labels.astype(np.int64), strict=True)


def test_bundle(lunar, tmp_path, mini):
    bundle = load_mnist(data_home=tmp_path, return_X_y=False)
    assert isinstance(bundle, DatasetBundle)
    assert bundle.target_names == list("0123456789")
    pixels, labels = mini["train"]
    np.testing.assert_allclose(bundle.X, pixels / 255)
    np.testing.assert_array_equal(bundle.y, labels.astype(np.int64), strict=True)


def test_invalid_subset(tmp_path):
    with pytest.raises(ValueError, match="subset"):
        load_mnist(data_home=tmp_path, subset="validation")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="K-276")],
        ),
    ],
)
@pytest.mark.parametrize(
    "as_dataset,shuffle",
    [
        (False, True),
        pytest.param(True, False, marks=pytest.mark.xfail(strict=True, reason="K-276")),
        pytest.param(True, True, marks=pytest.mark.xfail(strict=True, reason="K-276")),
    ],
)
def test_mnist_order(lunar, tmp_path, mini, device, as_dataset, shuffle):
    if device == "gpu":
        backend.use_gpu()
    pixels, labels = mini["all"]
    for seed in (17, 42, 17):
        result = load_mnist(
            data_home=tmp_path,
            subset="all",
            as_dataset=as_dataset,
            shuffle=shuffle,
            random_state=seed,
            dtype=np.float32,
        )
        order = (
            np.random.RandomState(seed).permutation(len(labels))
            if shuffle
            else np.arange(len(labels))
        )
        if as_dataset:
            assert isinstance(result, ArrayDataset) and len(result) == len(labels)
            rows, targets = zip(*(result[i] for i in range(len(result))), strict=True)
            x, y = np.stack(rows), np.asarray(targets)
        else:
            x, y = result
        assert isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
        np.testing.assert_allclose(
            x, pixels[order].astype(np.float32) / 255, strict=True
        )
        np.testing.assert_array_equal(y, labels[order].astype(np.int64), strict=True)


@pytest.mark.xfail(strict=True, raises=TypeError, reason="K-275")
def test_download_cache(tmp_path, monkeypatch):
    labels = np.array([4, 7], dtype=np.uint8)
    pixels, images, targets = _idx(labels)
    archives = {
        "train-images-idx3-ubyte.gz": images,
        "train-labels-idx1-ubyte.gz": targets,
    }
    official = {
        "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    }
    calls = []

    def urlopen(url, timeout=None):
        name = url.rsplit("/", 1)[-1]
        calls.append(name)
        return io.BytesIO(archives[name])

    # Translate only verified miniature files to the published digests at the loader boundary.
    def cached_digest(path):
        name = Path(path).name
        digest = utils._md5(path)
        return (
            official[name]
            if digest == hashlib.md5(archives[name]).hexdigest()
            else digest
        )

    def download(mirrors, filename, fpath, *, expected_md5):
        assert expected_md5 == official[filename]
        digest = hashlib.md5(archives[filename]).hexdigest()
        return utils._download_from_mirrors(
            mirrors, filename, fpath, expected_md5=digest
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(datasets, "_md5", cached_digest)
    monkeypatch.setattr(datasets, "_download_from_mirrors", download)
    for _ in range(2):
        x, y = load_mnist(data_home=tmp_path)
        np.testing.assert_allclose(x, pixels[:, None] / 255)
        np.testing.assert_array_equal(y, labels)
        assert sorted(calls) == sorted(archives)
    (tmp_path / "mnist" / "train-labels-idx1-ubyte.gz").write_bytes(b"broken")
    load_mnist(data_home=tmp_path)
    assert len(calls) == 3 and calls[-1] == "train-labels-idx1-ubyte.gz"


@pytest.mark.xfail(strict=True, raises=TypeError, reason="K-275")
def test_reject_bad_md5(tmp_path, monkeypatch):
    calls = []
    _, valid_idx, _ = _idx(np.array([1], dtype=np.uint8))

    def urlopen(url, timeout=None):
        calls.append(url)
        return io.BytesIO(valid_idx)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError):
        load_mnist(data_home=tmp_path)
    assert calls and all(url.endswith("/train-images-idx3-ubyte.gz") for url in calls)
    assert not (tmp_path / "mnist" / "train-images-idx3-ubyte.gz").exists()


@pytest.mark.network
@pytest.mark.xfail(strict=True, raises=TypeError, reason="K-275")
def test_real_mnist(tmp_path):
    for subset, n in [("train", 60000), ("test", 10000)]:
        x, y = load_mnist(data_home=tmp_path, subset=subset, dtype=np.float32)
        assert x.shape == (n, 1, 28, 28)
        assert y.shape == (n,) and y.dtype == np.int64
