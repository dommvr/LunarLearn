"""Cache integrity, failover and recovery without external services."""

import hashlib
import io
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pytest
from sklearn.datasets._twenty_newsgroups import ARCHIVE

from lunarlearn.data.datasets import datasets, utils

URL = "https://first.invalid"
MIRRORS = [URL, "https://second.invalid"]
MD5 = hashlib.md5(b"complete").hexdigest()


@pytest.fixture(autouse=True)
def calls(monkeypatch):
    seen = []

    def serve(url, timeout):
        seen.append((url, timeout))
        return io.BytesIO(b"complete")

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    return seen


def test_cache(tmp_path, calls, monkeypatch):
    monkeypatch.setenv("MYML_DATA", str(tmp_path))
    path = Path(utils.get_data_home()) / "cache"
    path.touch()
    utils._download(URL, path, timeout=7)
    assert path.read_bytes() == b"complete"
    utils._download(URL, path, expected_md5=MD5)
    assert calls == [(URL, 7)]
    path.write_bytes(b"corrupt")
    utils._download(URL, path, expected_md5=MD5)
    assert path.read_bytes() == b"complete" and len(calls) == 2
    utils._download(URL, path, overwrite=True)
    assert len(calls) == 3


@pytest.mark.parametrize("status", [200, 202])
def test_empty_response(tmp_path, monkeypatch, status):
    response = io.BytesIO()
    response.status = status
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(RuntimeError):
        utils._download(URL, tmp_path / "empty")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("interrupted", [True, False])
def test_atomic_replace(tmp_path, monkeypatch, interrupted):
    path = tmp_path / "cache"
    path.write_bytes(b"previous")

    class Partial(io.BytesIO):
        def read(self, size=-1):
            if self.tell() and interrupted:
                raise OSError("connection lost")
            return super().read(size)

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Partial(b"part"))
    with pytest.raises(OSError if interrupted else RuntimeError):
        utils._download(URL, path, expected_md5=MD5)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "failure",
    [
        "offline",
        "checksum",
        pytest.param("empty"),
        pytest.param("all"),
    ],
)
def test_mirrors(tmp_path, monkeypatch, calls, failure):
    def serve(url, timeout):
        calls.append(url)
        if failure == "all" or (len(calls) == 1 and failure == "offline"):
            raise OSError("offline")
        if len(calls) == 1:
            return io.BytesIO(b"" if failure == "empty" else b"wrong")
        return io.BytesIO(b"complete")

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    path = tmp_path / "file"
    if failure == "all":
        with pytest.raises(RuntimeError) as error:
            utils._download_from_mirrors(MIRRORS, "file", path)
        assert all(base in str(error.value) for base in MIRRORS)
        assert not path.exists()
    else:
        digest = None if failure == "empty" else MD5
        utils._download_from_mirrors(MIRRORS, "file", path, expected_md5=digest)
        assert path.read_bytes() == b"complete"
    assert calls == [base + "/file" for base in MIRRORS]


@pytest.mark.parametrize(
    "number,digest",
    [
        (10, "c58f30108f718f92721af3b95e74349a"),
        (100, "eb9058c3a382ffc7106e4002c42a8d85"),
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_cifar_md5(tmp_path, monkeypatch, calls, number, digest, cached):
    name = f"cifar{number}"
    path = tmp_path / name / f"cifar-{number}-python.tar.gz"
    if cached:
        path.parent.mkdir()
        path.write_bytes(b"broken")
    monkeypatch.setattr(
        datasets, "_extract_tgz", lambda *args: pytest.fail("unverified archive")
    )
    with pytest.raises(RuntimeError) as error:
        datasets.load(name, data_home=tmp_path)
    assert calls and digest in str(error.value)
    if cached:
        assert path.read_bytes() == b"broken"
    else:
        assert not path.exists()


@pytest.mark.xfail(strict=True, reason="K-887")
def test_20newsgroups_source(tmp_path, monkeypatch):
    # Both digests belong to one file, 20news-bydate.tar.gz with 14,464,277 bytes,
    # downloaded in full on 2026-12-26. scikit-learn publishes the SHA-256 (ARCHIVE in
    # sklearn/datasets/_twenty_newsgroups.py), so the MD5 is right as long as it does.
    sha256 = "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610"
    md5 = "d6e9e45cb8cb77ec5276dfa6dfc14318"
    assert ARCHIVE.checksum == sha256
    seen = []

    def offline(url, path, *, expected_md5=None, **kwargs):
        seen.append((url, expected_md5))
        raise OSError("offline")

    monkeypatch.setattr(utils, "_download", offline)
    monkeypatch.setattr(datasets, "_download", offline)
    with pytest.raises((OSError, RuntimeError)):
        datasets.load_20newsgroups(data_home=tmp_path)
    home = "https://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
    assert seen == [(ARCHIVE.url, md5), (home, md5)]


@pytest.mark.parametrize("kind", ["tar", "zip"])
def test_interrupted_extraction(tmp_path, monkeypatch, kind):
    archive = tmp_path / "archive"
    destination = tmp_path / "raw"
    if kind == "tar":
        extract, cls = utils._extract_tgz, tarfile.TarFile
        with tarfile.open(archive, "w:gz") as stream:
            for name in ("first", "last"):
                stream.addfile(tarfile.TarInfo(name))
    else:
        extract, cls = utils._extract_zip, zipfile.ZipFile
        with zipfile.ZipFile(archive, "w") as stream:
            for name in ("first", "last"):
                stream.writestr(name, b"")

    def interrupt(self, path, *args, **kwargs):
        self.extract("first", path)
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(cls, "extractall", interrupt)
        with pytest.raises(OSError, match="disk full"):
            extract(archive, destination)
    assert not destination.exists() or not list(destination.iterdir())
    extract(archive, destination)
    assert (destination / "last").exists()


def test_california_empty_cache(tmp_path, calls):
    path = tmp_path / "california_housing" / "cal_housing.tgz"
    path.parent.mkdir()
    path.touch()
    with pytest.raises((RuntimeError, tarfile.ReadError)):
        datasets.load_california_housing(data_home=tmp_path)
    assert calls
