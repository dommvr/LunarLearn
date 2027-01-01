"""Opt-in smoke tests for the URLs selected by the loaders."""

import hashlib
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from sklearn import datasets as reference
from sklearn.datasets._twenty_newsgroups import ARCHIVE

from lunarlearn.data.datasets import datasets

pytestmark = pytest.mark.network


@pytest.mark.parametrize(
    "name,n,width,classes",
    [
        ("iris", 150, 4, 3),
        ("wine", 178, 13, 3),
        ("breast_cancer_wisconsin", 569, 30, 2),
        ("digits", 1797, 64, 10),
        pytest.param(
            "titanic", 1309, 10, 2
        ),
        pytest.param(
            "california_housing",
            20640,
            8,
            None,
        ),
        pytest.param(
            "diabetes",
            442,
            10,
            None,
        ),
        pytest.param(
            "olivetti_faces",
            400,
            4096,
            40,
        ),
        ("sms_spam", 5574, None, 2),
    ],
)
def test_real_data(tmp_path, name, n, width, classes):
    options = {"split": "test"} if name == "digits" else {}
    if name == "olivetti_faces":
        options["flatten"] = True
    x, y = datasets.load(name, data_home=tmp_path, **options)
    assert y.shape == (n,)
    if classes:
        np.testing.assert_array_equal(np.unique(y), np.arange(classes))
    if name == "sms_spam":
        assert len(x) == n and x[0].startswith("Go until jurong")
        return
    assert x.shape == (n, width)
    if name == "titanic":
        assert np.isnan(x).any()
        return
    if name in ("california_housing", "olivetti_faces"):
        ref = getattr(reference, "fetch_" + name)(data_home=str(tmp_path / "reference"))
    else:
        key = "breast_cancer" if name == "breast_cancer_wisconsin" else name
        ref = getattr(reference, "load_" + key)()
    rows = [0, n // 2, n - 1]
    # UCI WDBC uses M as positive, sklearn uses benign.
    target = 1 - ref.target if name == "breast_cancer_wisconsin" else ref.target
    np.testing.assert_allclose(x[rows], ref.data[rows], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(y[rows], target[rows], rtol=1e-6)


@pytest.mark.parametrize(
    "name,index",
    [
        ("cifar10", 0),
        ("cifar100", 0),
        ("svhn", 0),
        ("svhn", 1),
        ("svhn", 2),
        ("stl10", 0),
        ("imdb_reviews", 0),
        ("voc2007_detection", 0),
        ("voc2007_detection", 1),
        ("oxford_iiit_pet", 0),
        ("oxford_iiit_pet", 1),
        ("goodbooks_10k", 0),
        ("tiny_stories", 0),
    ],
)
def test_large_file_header(tmp_path, monkeypatch, name, index):
    # Stop before parsing. No large archive ever reaches the cache.
    urls = []

    class Selected(BaseException):
        pass

    def capture(url, path, **kwargs):
        urls.append(url)
        if len(urls) > index:
            raise Selected
        Path(path).touch()

    monkeypatch.setattr(datasets, "_download", capture)
    monkeypatch.setattr(datasets, "_extract_tgz", lambda *args: None)
    if name == "svhn":
        options = {
            "subset": ["train", "test", "train"][index],
            "include_extra": index == 2,
        }
        if index == 2:
            import scipy.io

            monkeypatch.setattr(
                scipy.io,
                "loadmat",
                lambda path: {"X": np.zeros((32, 32, 3, 1)), "y": np.array([1])},
            )
        index = int(index == 2)
    else:
        options = {"subset": "test"} if name == "voc2007_detection" else {}
    with pytest.raises(Selected):
        datasets.load(name, data_home=tmp_path, **options)
    with urllib.request.urlopen(urls[-1], timeout=30) as response:
        assert response.status in (200, 206)
        assert response.headers.get_content_type() != "text/html"
        assert response.read(1024)


def test_tiny_stories_valid(tmp_path):
    # 22.5 MB with the MD5 check of the loader. Counts and ends from str.split on
    # the full file on the pod (F8.14). The first story starts mid-sentence.
    stories = datasets.load_tiny_stories(split="valid", data_home=tmp_path, return_text=True)
    assert len(stories) == 27630
    assert stories[0].startswith("u don't have to be scared of the loud dog")
    assert stories[1000].startswith("Mama and Papa said that it was time for bed.")
    assert stories[-1].endswith("Cally and her friends saved the oasis and were very happy.")
    assert datasets.load_tiny_stories(
        split="valid", data_home=tmp_path, return_text=True, max_stories=1001
    ) == stories[:1001]


def test_20newsgroups(tmp_path, monkeypatch):
    train = datasets.load_20newsgroups(data_home=tmp_path)
    path = tmp_path / "20newsgroups" / "20news-bydate.tar.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE.checksum

    # The second call and the other subset must be served from the cache.
    def offline(*args, **kwargs):
        pytest.fail(f"unexpected network access: {args}")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    again = datasets.load_20newsgroups(data_home=tmp_path)
    assert again[0] == train[0]
    np.testing.assert_array_equal(again[1], train[1])
    test = datasets.load_20newsgroups(data_home=tmp_path, subset="test")

    # The archive itself is the oracle: 20news-bydate-<subset>/<class>/<number>.
    expected = {"train": Counter(), "test": Counter()}
    with tarfile.open(path) as archive:
        files = [member for member in archive if member.isfile()]
        names = sorted({member.name.split("/")[1] for member in files})
        for member in files:
            folder, topic, _ = member.name.split("/")
            text = archive.extractfile(member).read().decode("latin-1")
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            expected[folder.rsplit("-", 1)[1]][names.index(topic), text] += 1
    for (texts, y), subset, n in [(train, "train", 11314), (test, "test", 7532)]:
        assert len(texts) == n and y.shape == (n,) and y.dtype == np.int64
        np.testing.assert_array_equal(np.unique(y), np.arange(20))
        assert Counter(zip(y.tolist(), texts, strict=True)) == expected[subset]
        ds = datasets.load_20newsgroups(
            data_home=tmp_path, subset=subset, as_dataset=True
        )
        assert ds.class_names == names
