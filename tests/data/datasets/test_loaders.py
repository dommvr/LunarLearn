"""Offline file-format oracles shared by array, bundle and map-style loaders."""

import gzip
import io
import os
import pickle
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat
from sklearn import datasets as reference

from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.datasets import (
    ArrayDataset,
    CSVImageDataset,
    DatasetBundle,
    ImageDataset,
    TextLabelDataset,
)
from lunarlearn.data.datasets import datasets

DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
DIGITS = list("0123456789")
STL = "airplane bird car cat deer dog horse monkey ship truck".split()
VOC = (
    "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog "
    "horse motorbike person pottedplant sheep sofa train tvmonitor"
).split()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(f"unexpected network access: {args}")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    # Miniatures cannot have the published digests. Download integrity is
    # tested with real checksums in test_download and test_mnist.
    def local(url, path, **kwargs):
        assert Path(path).stat().st_size

    monkeypatch.setattr(datasets, "_download", local)
    monkeypatch.setattr(
        datasets, "_download_from_mirrors", lambda urls, fn, path, **kw: local(fn, path)
    )


@pytest.fixture(params=DEVICES)
def dtype(lunar, request):
    if request.param == "gpu":
        backend.use_gpu()
        backend.set_dtype("float32")
        return np.float32
    return np.float64


def _write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def _archive(root, name, files):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as archive:
            for key, value in files.items():
                archive.writestr(key, value)
    else:
        with tarfile.open(path, "w" if name.endswith(".tar") else "w:gz") as archive:
            for key, value in files.items():
                data = value.encode() if isinstance(value, str) else value
                member = tarfile.TarInfo(key)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))


def _csv(values):
    return ",".join(map(str, values))


def _iris(root):
    _write(
        root,
        "iris/iris.data",
        "1,2,3,4,setosa\n\n5,6,7,8,virginica\n9,10,11,12,setosa\n",
    )
    return np.arange(1, 13).reshape(3, 4), [0, 1, 0], ["setosa", "virginica"]


def _wine(root):
    x = np.arange(26).reshape(2, 13)
    _write(root, "wine/wine.data", f"3,{_csv(x[0])}\n1,{_csv(x[1])}\n")
    return x, [2, 0], None


def _cancer(root):
    x = np.arange(60).reshape(2, 30)
    _write(root, "wdbc/wdbc.data", f"53,M,{_csv(x[0])}\n14,B,{_csv(x[1])}\n")
    return x, [1, 0], ["benign", "malignant"]


def _digits(root):
    x = np.arange(128).reshape(2, 64) % 17
    _write(root, "optdigits/optdigits.tra", _csv(x[0]) + ",8")
    _write(root, "optdigits/optdigits.tes", _csv(x[1]) + ",2")
    return x, [8, 2], None


def _titanic(root):
    _write(
        root,
        "titanic/titanic.csv",
        """@relation titanic
@attribute pclass numeric
@attribute survived {0,1}
@attribute name string
@attribute sex {female,male}
@attribute age numeric
@attribute sibsp numeric
@attribute parch numeric
@attribute fare numeric
@attribute embarked {C,Q,S}
@data
2,1,'Smith, Jane',female,?,1,2,15.5,S
3,0,'Brown, John',male,28,0,1,?,C
1,1,'Bell, Jo',female,40,0,0,10,?
""",
    )
    return (
        [
            [2, 1, 0, np.nan, 1, 2, 15.5, 0, 1],
            [3, 0, 1, 28, 0, 1, np.nan, 1, 0],
            [1, 1, 0, 40, 0, 0, 10, 0, 0],
        ],
        [1, 0, 1],
        ["died", "survived"],
    )


def _adult(root):
    fields = "Private,100,HS,9,Single,Sales,Own,White,Male,0,2,40,US"
    _write(root, "adult/adult.data", f"24,{fields},<=50K\n?,{fields},>50K")
    _write(root, "adult/adult.test", f"| header\n39,{fields},>50K.")
    return [[age, 100, 9, 0, 2, 40] + [1] * 8 for age in (24, 39)], [0, 1], None


def _california(root):
    _archive(
        root,
        "california_housing/cal_housing.tgz",
        {
            "CaliforniaHousing/cal_housing.data": "-122,38,10,40,6,12,2,4.5,150000\n-121,37,8,60,8,20,4,3,250000\n"
        },
    )
    # sklearn order: income, age, rooms and bedrooms per household,
    # population, occupancy, latitude, longitude. Prices in $100,000.
    return (
        [[4.5, 10, 20, 3, 12, 6, 38, -122], [3, 8, 15, 2, 20, 5, 37, -121]],
        [1.5, 2.5],
        None,
    )


def _diabetes(root):
    raw = reference.load_diabetes(scaled=False)
    for name, array in [("data_raw", raw.data), ("target", raw.target)]:
        path = root / "diabetes" / f"diabetes_{name}.csv.gz"
        path.parent.mkdir(exist_ok=True)
        np.savetxt(path, array, delimiter="  ", fmt="%.12g")
    scaled = reference.load_diabetes()
    return scaled.data, scaled.target, None


def _ames(root):
    _write(
        root,
        "ames_housing/AmesHousing.csv",
        "Lot,Style,SalePrice\n5,B,150\n?,A,200\n,,300\n7,A,250",
    )
    return (
        [[5, 0, 1, 0], [np.nan, 1, 0, 0], [np.nan, 0, 0, 1], [7, 1, 0, 0]],
        [150, 200, 300, 250],
        None,
    )


def _news(root):
    _archive(
        root,
        "20newsgroups/20news-bydate.tar.gz",
        {
            f"20news-bydate-{split}/{topic}/100": f"{split} {topic} café".encode(
                "latin1"
            )
            for split in ("train", "test")
            for topic in ("sci", "alt")
        },
    )
    return ["train alt café", "train sci café"], [0, 1], None


def _sms(root):
    _archive(
        root,
        "sms_spam/sms_spam_collection.zip",
        {"SMSSpamCollection": "ham\thello\tthere\nspam\twin!\n"},
    )
    return ["hello\tthere", "win!"], [0, 1], ["ham", "spam"]


def _imdb(root):
    texts = ["train neg", "train pos", "test neg", "test pos"]
    _archive(
        root,
        "imdb_reviews/aclImdb_v1.tar.gz",
        {"aclImdb/" + text.replace(" ", "/") + "/1_4.txt": text for text in texts},
    )
    return texts, [0, 1, 0, 1], ["neg", "pos"]


def _ag(root):
    _write(root, "ag_news/train.csv", '4,"New, today","tech"')
    _write(root, "ag_news/test.csv", '1,"World","report"')
    return (
        ["New, today tech", "World report"],
        [3, 0],
        ["World", "Sports", "Business", "Sci/Tech"],
    )


def _tiny(root):
    _write(root, "tiny_shakespeare/input.txt", "bacaba")
    return [[1, 0, 2], [2, 0, 1]], [[0, 2, 0], [0, 1, 0]], None


# TinyStoriesV2 puts <|endoftext|> on its own line and does not end with it.
STORIES_TRAIN = "ab\n<|endoftext|>\nba\n"
STORIES_VALID = "ba\nab\n<|endoftext|>\n"


def _stories(root):
    _write(root, "tiny_stories/TinyStoriesV2-GPT4-train.txt", STORIES_TRAIN)
    _write(root, "tiny_stories/TinyStoriesV2-GPT4-valid.txt", STORIES_VALID)
    # Character IDs: 0 ends a story, a = 1, b = 2. IDs 1 2 0 2 1 0 in windows
    # of 3 with stride 2.
    return [[1, 2, 0], [0, 2, 1]], [[2, 0, 2], [2, 1, 0]], None


def _movies(root):
    _archive(
        root,
        "movielens_100k/ml-100k.zip",
        {"ml-100k/u.data": "3\t7\t4\t123\n1\t2\t5\t124"},
    )
    _archive(
        root,
        "movielens_1m/ml-1m.zip",
        {"ml-1m/ratings.dat": "3::7::4::123\n1::2::5::124"},
    )
    return [[2, 6], [0, 1]], [4, 5], None


def _books(root):
    _write(root, "goodbooks_10k/ratings.csv", "user_id,book_id,rating\n2,9,4\n6,4,3")
    return [[1, 8], [5, 3]], [4, 3], None


def _pixels(n, size):
    x = np.zeros((n, 3, size, size), np.uint8)
    x[:, 0, 3, 7] = np.arange(1, n + 1)
    x[:, 1, 4, 0] = 128
    x[:, 2, 1, 2] = 255
    return x


def _idx(root, name):
    pixels = _pixels(2, 28)[:, :1]
    for i, prefix in enumerate(("train", "t10k")):
        image = struct.pack(">4I", 2051, 1, 28, 28) + pixels[i].tobytes()
        label = struct.pack(">2IB", 2049, 1, 8 - i)
        _write(root, f"{name}/{prefix}-images-idx3-ubyte.gz", gzip.compress(image))
        _write(root, f"{name}/{prefix}-labels-idx1-ubyte.gz", gzip.compress(label))
    return pixels / 255, [8, 7], DIGITS if name == "mnist" else None


def _cifar10(root):
    x = _pixels(6, 32)
    names = "airplane automobile bird cat deer dog frog horse ship truck".split()
    files = {
        "batches.meta": pickle.dumps({b"label_names": [n.encode() for n in names]})
    }
    labels = [8, 2, 0, 3, 7, 9]
    for i, label in enumerate(labels):
        key = f"data_batch_{i + 1}" if i < 5 else "test_batch"
        files[key] = pickle.dumps({b"data": x[i].reshape(1, -1), b"labels": [label]})
    _archive(
        root,
        "cifar10/cifar-10-python.tar.gz",
        {"cifar-10-batches-py/" + k: v for k, v in files.items()},
    )
    return x / 255, labels, names


def _cifar100(root):
    x = _pixels(2, 32)
    files = {
        "meta": pickle.dumps(
            {
                b"fine_label_names": [b"apple", b"fish"],
                b"coarse_label_names": [b"animal", b"fruit"],
            }
        )
    }
    for i, split in enumerate(("train", "test")):
        files[split] = pickle.dumps(
            {
                b"data": x[i].reshape(1, -1),
                b"fine_labels": [i],
                b"coarse_labels": [1 - i],
            }
        )
    _archive(
        root,
        "cifar100/cifar-100-python.tar.gz",
        {"cifar-100-python/" + k: v for k, v in files.items()},
    )
    return x / 255, [0, 1], ["apple", "fish"]


def _svhn(root):
    x = _pixels(3, 32)
    (root / "svhn").mkdir()
    for i, split in enumerate(("train", "extra", "test")):
        savemat(
            root / "svhn" / f"{split}_32x32.mat",
            {
                "X": x[i].transpose(1, 2, 0)[..., None],
                "y": np.array([[10 - i]], np.uint8),
            },
        )
    return x / 255, [0, 9, 8], DIGITS


def _stl(root):
    x = _pixels(3, 96)
    files = {}
    for i, split in enumerate(("train", "unlabeled", "test")):
        files[f"stl10_binary/{split}_X.bin"] = b"".join(
            c.tobytes(order="F") for c in x[i]
        )
        if i != 1:
            files[f"stl10_binary/{split}_y.bin"] = bytes([i + 1])
    _archive(root, "stl10/stl10_binary.tar.gz", files)
    return x / 255, [0, -1, 2], STL


def _faces(root):
    (root / "olivetti_faces").mkdir()
    x = np.full((20, 1, 64, 64), 10, np.uint8)
    x[:, 0, 2, 7] = np.arange(11, 31)
    savemat(
        root / "olivetti_faces/olivettifaces.mat",
        {"faces": np.stack([face.ravel(order="F") for face in x], axis=1)},
    )
    return (x - 10) / 20, np.arange(20) // 10, None


def _image(fmt):
    buffer = io.BytesIO()
    Image.new("RGB" if fmt == "JPEG" else "L", (9, 6), 2).save(buffer, fmt)
    return buffer.getvalue()


def _pets(root):
    folder = root / "oxford-iiit-pet"
    ids = ["Abyssinian_1", "beagle_1", "Persian_2"]
    _archive(folder, "images.tar.gz", {f"images/{i}.jpg": _image("JPEG") for i in ids})
    _archive(
        folder,
        "annotations.tar.gz",
        {
            "annotations/trainval.txt": "Abyssinian_1 1 1 1\nbeagle_1 4 2 2",
            "annotations/test.txt": "Persian_2 24 1 8",
            **{f"annotations/trimaps/{i}.png": _image("PNG") for i in ids},
        },
    )
    return [str(folder / "images" / f"{i}.jpg") for i in ids[:2]], [0, 3], None


def _voc(root):
    folder = root / "voc2007"
    base = "VOCdevkit/VOC2007/"
    obj = (
        "<object><name>dog</name><bndbox><xmin>1</xmin><ymin>2</ymin>"
        "<xmax>8</xmax><ymax>5</ymax></bndbox></object>"
    )
    for split, ids in [("trainval", ["000001", "000002"]), ("test", ["000003"])]:
        files = {f"ImageSets/Main/{split}.txt": "\n".join(ids)}
        if split == "trainval":
            files.update(
                {"ImageSets/Main/train.txt": ids[0], "ImageSets/Main/val.txt": ids[1]}
            )
        for i in ids:
            files[f"JPEGImages/{i}.jpg"] = _image("JPEG")
            body = "" if i == "000002" else obj
            files[f"Annotations/{i}.xml"] = f"<annotation>{body}</annotation>"
        _archive(
            folder,
            f"VOC{split}_06-Nov-2007.tar",
            {base + k: v for k, v in files.items()},
        )
    paths = [
        str(folder / base / "JPEGImages" / f"{i}.jpg") for i in ("000001", "000002")
    ]
    targets = [
        dict(
            image_id="000001",
            boxes=np.array([[1, 2, 8, 5]], np.float32),
            labels=np.array([11], np.int64),
        ),
        dict(
            image_id="000002",
            boxes=np.empty((0, 4), np.float32),
            labels=np.empty(0, np.int64),
        ),
    ]
    return paths, targets, VOC


# Factory, identifying description, loader options. Each factory supplies
# the unshuffled rows and the vocabulary in label order.
CASES = {
    "iris": (_iris, "Iris", {}),
    "wine": (_wine, "Wine", {}),
    "breast_cancer_wisconsin": (_cancer, "WDBC", {}),
    "digits": (_digits, "digits", {"split": "all"}),
    "adult": (_adult, "Adult", {"split": "all"}),
    "titanic": (_titanic, "Titanic", {}),
    "california_housing": (_california, "California", {}),
    "diabetes": (_diabetes, "Diabetes", {}),
    "ames_housing": (_ames, "Ames", {}),
    "20newsgroups": (_news, "Newsgroups", {}),
    "sms_spam": (_sms, "SMS", {}),
    "imdb_reviews": (_imdb, "IMDb", {"subset": "all"}),
    "mnist": (lambda root: _idx(root, "mnist"), "MNIST", {"subset": "all"}),
    "fashion_mnist": (
        lambda root: _idx(root, "fashion_mnist"),
        "Fashion",
        {"subset": "all"},
    ),
    "olivetti_faces": (_faces, "Olivetti", {}),
    "movielens": (_movies, "MovieLens", {}),
    "goodbooks_10k": (_books, "GoodBook", {}),
    "cifar10": (_cifar10, "CIFAR-10", {"subset": "all"}),
    "cifar100": (_cifar100, "CIFAR-100", {"subset": "all"}),
    "svhn": (_svhn, "SVHN", {"subset": "all", "include_extra": True}),
    "stl10": (_stl, "STL-10", {"subset": "all", "include_unlabeled": True}),
    "ag_news": (_ag, "AG News", {"subset": "all"}),
    "tiny_shakespeare": (_tiny, "Shakespeare", {"block_size": 3, "stride": 2}),
    "tiny_stories": (_stories, "TinyStories", {"block_size": 3, "stride": 2}),
    "oxford_iiit_pet": (_pets, "Pet", {}),
    "voc2007_detection": (_voc, "VOC", {"download": False}),
}


# MD5 of every file, computed from a full download from the loader's address and not
# copied from the loader (F6.8N, F6.9 and F7.0a, 2026-12-26). Large files without a full
# download are marked in datasets.py, and their digests come from torchvision 0.20.1.
# The certificate of files.grouplens.org is rejected (K-886), so ml-100k comes from the
# Catalyst MovieLens loader and ml-1m has no independent source: the test only protects
# that digest from edits.
DIGESTS = {
    "iris": {"iris.data": "42615765a885ddf54427f12c34a0a070"},
    "wine": {"wine.data": "3e584720e6718d28509f86f05b7885a1"},
    "breast_cancer_wisconsin": {"wdbc.data": "c6dd5a2909808f3a901cf00cfd8dfff0"},
    "digits": {
        "optdigits.tra": "268ce7771f3f15afbc54402478b1d454",
        "optdigits.tes": "a0339c30a8a5312a1b6f9e5c719dcce5",
    },
    "adult": {
        "adult.data": "5d7c39d7b8804f071cdd1f2a7c460872",
        "adult.test": "35238206dfdf7f1fe215bbb874adecdc",
    },
    "titanic": {"titanic.csv": "60ac7205eee0ba5045c90b3bba95b1c4"},
    "california_housing": {"cal_housing.tgz": "130d0eececf165046ec4dc621d121d80"},
    "diabetes": {
        "diabetes_data_raw.csv.gz": "a8e967d45d7162dc51982bde4b33d507",
        "diabetes_target.csv.gz": "1a035fe70b2f8622146613365e30700c",
    },
    # One digest for each of the two CSV exports.
    "ames_housing": {
        "AmesHousing.csv": (
            "21967d0075f7252944169a69461dbda6",
            "070c9abbcd7c023e758de93545492765",
        )
    },
    "20newsgroups": {"20news-bydate.tar.gz": "d6e9e45cb8cb77ec5276dfa6dfc14318"},
    "sms_spam": {"sms_spam_collection.zip": "ab53f9571d479ee677e7b283a06a661a"},
    "imdb_reviews": {"aclImdb_v1.tar.gz": "7c2ac02c03563afcf9b574c7e56c153a"},
    "mnist": {
        "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
        "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
    },
    "fashion_mnist": {
        "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
        "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
        "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
    },
    "olivetti_faces": {"olivettifaces.mat": "aa1ffbd84a31962b418e672437ea28d3"},
    "movielens": {
        "ml-100k.zip": "0e33842e24a9c977be4e0107933c0723",
        "ml-1m.zip": "c4d9eecfca2ab87c1945afe126590906",
    },
    "goodbooks_10k": {"ratings.csv": "3000836fc622c9c6d3ba021ce5a28835"},
    "cifar10": {"cifar-10-python.tar.gz": "c58f30108f718f92721af3b95e74349a"},
    "cifar100": {"cifar-100-python.tar.gz": "eb9058c3a382ffc7106e4002c42a8d85"},
    "svhn": {
        "train_32x32.mat": "e26dedcc434d2e4c54c9b2d4a06d8373",
        "extra_32x32.mat": "a93ce644f1a588dc4d68dda5feec44a7",
        "test_32x32.mat": "eb5a983be6a315427106f1b164d9cef3",
    },
    "stl10": {"stl10_binary.tar.gz": "91f7769df0f17e558f3565bffb0c7dfb"},
    "ag_news": {
        "train.csv": "b1a00f826fdfbd249f79597b59e1dc12",
        "test.csv": "d52ea96a97a2d943681189a97654912d",
    },
    "tiny_shakespeare": {"input.txt": "6fb458f1232090904fb40fe944165e91"},
    # F8.14: both files downloaded in full on the pod (2027-01-01). SHA-256 of the
    # training file equals its LFS oid on Hugging Face.
    "tiny_stories": {
        "TinyStoriesV2-GPT4-train.txt": "f14749c06624ab6311c8e50ca80f4043",
        "TinyStoriesV2-GPT4-valid.txt": "8caebaf671ccbaaafe769409ef7f63c7",
    },
    "oxford_iiit_pet": {
        "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
        "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
    },
    "voc2007_detection": {
        "VOCtrainval_06-Nov-2007.tar": "c52e279531787c972589f7e41ab4ae64",
        "VOCtest_06-Nov-2007.tar": "b6e924de25625d8de591ea690078ad9f",
    },
}
# Files above 50 MB, which the network tests never download in full.
LARGE = [
    ("imdb_reviews", "aclImdb_v1.tar.gz"),
    ("goodbooks_10k", "ratings.csv"),
    ("tiny_stories", "TinyStoriesV2-GPT4-train.txt"),
    ("cifar10", "cifar-10-python.tar.gz"),
    ("cifar100", "cifar-100-python.tar.gz"),
    ("svhn", "train_32x32.mat"),
    ("svhn", "extra_32x32.mat"),
    ("svhn", "test_32x32.mat"),
    ("stl10", "stl10_binary.tar.gz"),
    ("oxford_iiit_pet", "images.tar.gz"),
    ("voc2007_detection", "VOCtrainval_06-Nov-2007.tar"),
    ("voc2007_detection", "VOCtest_06-Nov-2007.tar"),
]


@pytest.mark.parametrize("name", list(CASES))
def test_digests(tmp_path, monkeypatch, name):
    seen = {}

    def record(path, expected_md5=None, **kwargs):
        seen[Path(path).name] = expected_md5

    monkeypatch.setattr(datasets, "_download", lambda url, path, **kw: record(path, **kw))
    monkeypatch.setattr(
        datasets, "_download_from_mirrors", lambda urls, fn, path, **kw: record(path, **kw)
    )
    factory, _, options = CASES[name]
    factory(tmp_path)
    # Choose options that request every file of the dataset.
    calls = {
        "movielens": [{"version": "100k"}, {"version": "1m"}],
        "voc2007_detection": [{"subset": "test"}],
        "tiny_stories": [dict(options, split="train"), dict(options, split="valid")],
    }.get(name, [options])
    for kwargs in calls:
        datasets.load(name, data_home=tmp_path, **kwargs)
    for digests in seen.values():
        for digest in digests if isinstance(digests, tuple) else (digests,):
            assert re.fullmatch("[0-9a-f]{32}", digest or "")
    assert seen == DIGESTS[name]


@pytest.mark.parametrize("name,file", LARGE)
def test_large_file_note(name, file):
    # AGENTS.md section 6: the code says whether a full download confirmed the digest,
    # at the end of its line or in a comment directly above.
    lines = Path(datasets.__file__).read_text(encoding="utf-8").splitlines()
    (row,) = [i for i, line in enumerate(lines) if DIGESTS[name][file] in line]
    above = lines[row - 1].strip()
    note = lines[row].partition("#")[2] + (above if above.startswith("#") else "")
    assert re.search(r"MD5 (not )?checked on a full download", note)


def test_registry():
    assert sorted(CASES) == datasets.list_datasets() == sorted(datasets._DATASETS)
    with pytest.raises(KeyError):
        datasets.load("unknown")


def _prepare(name, root, monkeypatch, dtype):
    factory, description, options = CASES[name]
    x, y, names = factory(root)

    if name == "voc2007_detection":
        # Exercise path/XML parsing independently of uncompressed tar support.
        for path in (root / "voc2007").glob("*.tar"):
            with tarfile.open(path) as archive:
                archive.extractall(path.parent, filter="data")
    if not isinstance(x[0], str):
        integer = name in ("movielens", "goodbooks_10k", "tiny_shakespeare", "tiny_stories")
        x = np.asarray(x, np.int64 if integer else dtype)
    if name != "voc2007_detection":
        regression = name in (
            "california_housing",
            "diabetes",
            "ames_housing",
            "movielens",
            "goodbooks_10k",
        )
        y = np.asarray(y, dtype if regression else np.int64)
    return x, y, names


def _equal(actual, expected):
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, rtol=1e-6, atol=1e-7, strict=True
            )
        else:
            np.testing.assert_array_equal(actual, expected, strict=True)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _equal(actual[key], expected[key])
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        for a, b in zip(actual, expected, strict=True):
            _equal(a, b)
    else:
        assert actual == expected


def _check_samples(name, ds, x, y):
    assert len(ds) == len(y)
    if name == "voc2007_detection":
        assert isinstance(ds, datasets.VOC2007DetectionDataset)
        for i, path in enumerate(x):
            _equal(ds[i], dict(y[i], image_path=path))
    elif name == "oxford_iiit_pet":
        assert isinstance(ds, datasets.OxfordIIITPetDataset)
        for i, path in enumerate(x):
            _equal(
                ds[i],
                dict(image_path=path, image_id=Path(path).stem, label=np.asarray(y[i])),
            )
    elif isinstance(x, list):
        assert isinstance(ds, (TextLabelDataset, datasets.TwentyNewsgroupsDataset))
        for i, text in enumerate(x):
            assert ds[i] == {"text": text, "label": int(y[i])}
    else:
        assert isinstance(ds, ArrayDataset)
        rows, labels = zip(*(ds[i] for i in range(len(ds))), strict=True)
        _equal(np.stack(rows), x)
        _equal(np.stack(labels), y)


def _take(data, order):
    if isinstance(data, list):
        return [data[i] for i in order]
    return data[order]


# After K-760, California needs the ninth column (K-878), Diabetes
# needs unit-norm scaling (K-879) and faces need image orientation (K-880).
def _case(name, as_dataset=None):
    args = (name,) if as_dataset is None else (name, as_dataset)
    return pytest.param(*args)


@pytest.mark.parametrize("name", [_case(name) for name in CASES])
def test_loader(tmp_path, monkeypatch, dtype, name):
    x, y, names = _prepare(name, tmp_path, monkeypatch, dtype)
    _, desc, options = CASES[name]
    kwargs = dict(options, data_home=tmp_path)
    a, b = datasets.load(" " + name.upper() + " ", return_X_y=True, **kwargs)
    _equal(a, x)
    _equal(b, y)
    bundle = datasets.load(name, return_X_y=False, **kwargs)
    assert isinstance(bundle, DatasetBundle)
    assert desc.lower() in bundle.description.lower()
    if names is not None:
        assert bundle.target_names == names
    if name == "iris":
        assert bundle.feature_names == [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
        ]
    _equal(bundle.X, x)
    _equal(bundle.y, y)
    _check_samples(name, datasets.load(name, as_dataset=True, **kwargs), x, y)
    if options.get("subset", options.get("split")) == "all":
        cut = {"imdb_reviews": 2, "cifar10": 5, "svhn": 2, "stl10": 2}.get(name, 1)
        key = "split" if "split" in options else "subset"
        for split, rows in [("train", slice(None, cut)), ("test", slice(cut, None))]:
            a, b = datasets.load(name, **{**kwargs, key: split})
            _equal(a, x[rows])
            _equal(b, y[rows])
        with pytest.raises(ValueError):
            datasets.load(name, **{**kwargs, key: "invalid"})


@pytest.mark.parametrize(
    "name,as_dataset", [_case(name, flag) for name in CASES for flag in (False, True)]
)
def test_order(tmp_path, monkeypatch, dtype, name, as_dataset):
    x, y, _ = _prepare(name, tmp_path, monkeypatch, dtype)
    for seed in (42, 17, 42):
        state = np.random.get_state()
        result = datasets.load(
            name,
            data_home=tmp_path,
            shuffle=True,
            random_state=seed,
            as_dataset=as_dataset,
            **CASES[name][2],
        )
        np.testing.assert_equal(np.random.get_state(), state)
        order = np.random.RandomState(seed).permutation(len(y))
        a, b = _take(x, order), _take(y, order)
        if as_dataset:
            _check_samples(name, result, a, b)
        else:
            _equal(result[0], a)
            _equal(result[1], b)


def test_column_options(tmp_path, dtype):
    x, _, _ = _cancer(tmp_path)
    a, _ = datasets.load_breast_cancer_wisconsin(
        data_home=tmp_path, drop_id=False, dtype=np.float32
    )
    _equal(a, np.column_stack(([53, 14], x)).astype(np.float32))
    _adult(tmp_path)
    a, b = datasets.load_adult(data_home=tmp_path, drop_missing=False, one_hot=False)
    _equal(a, np.array([[24, 100, 9, 0, 2, 40], [np.nan, 100, 9, 0, 2, 40]], dtype))
    _equal(b, np.array([0, 1], np.int64))
    _ames(tmp_path)
    a, b = datasets.load_ames_housing(
        data_home=tmp_path, one_hot=False, drop_missing=True, target_col="Lot"
    )
    _equal(a, np.array([[150], [250]], dtype))
    _equal(b, np.array([5, 7], dtype))


def test_titanic_options(tmp_path, monkeypatch, dtype):
    _prepare("titanic", tmp_path, monkeypatch, dtype)
    load = datasets.load_titanic
    x, _ = load(data_home=tmp_path, encode="ordinal")
    _equal(
        x,
        np.array(
            [
                [2, 0, np.nan, 1, 2, 15.5, 1],
                [3, 1, 28, 0, 1, np.nan, 0],
                [1, 0, 40, 0, 0, 10, np.nan],
            ],
            dtype,
        ),
    )
    x, y = load(data_home=tmp_path, encode="none")
    assert x[1][:5] == [3, "male", 28, 0, 1] and np.isnan(x[1][5]) and x[1][6] == "C"
    _equal(y, np.array([1, 0, 1], np.int64))
    with pytest.raises(ValueError):
        load(data_home=tmp_path, encode="none", as_dataset=True)
    # K-884 after K-760. Seed 17 exchanges the last two passengers.
    state = np.random.get_state()
    x, y = load(data_home=tmp_path, encode="none", shuffle=True, random_state=17)
    np.testing.assert_equal(np.random.get_state(), state)
    assert [row[0] for row in x] == [2, 1, 3]
    _equal(y, np.array([1, 1, 0], np.int64))


def test_diabetes_raw(tmp_path, dtype):
    _diabetes(tmp_path)
    x, y = datasets.load_diabetes(data_home=tmp_path, scaled=False)
    raw = reference.load_diabetes(scaled=False)
    _equal(x, raw.data.astype(dtype))
    _equal(y, raw.target.astype(dtype))


def test_faces_sklearn(tmp_path, monkeypatch, dtype):
    from sklearn.datasets import _olivetti_faces

    # sklearn reshapes exactly 400 columns. Supply a local MAT at its fetch boundary.
    raw = np.full((4096, 400), 11, np.uint8)
    raw[65, :] = 211
    raw[3, :] = np.arange(400) % 100 + 12
    path = tmp_path / "olivetti_faces/olivettifaces.mat"
    path.parent.mkdir()
    savemat(path, {"faces": raw})

    def local(*args, **kwargs):
        return shutil.copyfile(path, tmp_path / "copy.mat")

    monkeypatch.setattr(_olivetti_faces, "_fetch_remote", local)
    ref = reference.fetch_olivetti_faces(data_home=str(tmp_path))
    x, y = datasets.load_olivetti_faces(data_home=tmp_path, flatten=True)
    _equal(x, ref.data.astype(dtype))
    _equal(y, ref.target.astype(np.int64))
    x, _ = datasets.load_olivetti_faces(data_home=tmp_path, normalize=False)
    _equal(x, raw.T.reshape(400, 1, 64, 64).swapaxes(-2, -1).astype(dtype))


def test_ratings(tmp_path, dtype):
    x, y, _ = _movies(tmp_path)
    a, b = datasets.load_movielens(data_home=tmp_path, version="1m")
    _equal(a, np.array(x, np.int64))
    _equal(b, np.array(y, dtype))
    _books(tmp_path)
    a, b = datasets.load_goodbooks_10k(data_home=tmp_path, max_rows=1)
    _equal(a, np.array([[1, 8]], np.int64))
    _equal(b, np.array([4], dtype))


def test_text_options(tmp_path, dtype):
    _news(tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(map(ord, text)))
    ds = datasets.load_20newsgroups(
        data_home=tmp_path, subset="test", as_dataset=True, tokenizer=tokenizer
    )
    assert ds.class_names == ["alt", "sci"]
    assert ds[1] == {"input_ids": list(map(ord, "test sci café")), "label": 1}
    for loader in (datasets.load_tiny_shakespeare, datasets.load_ag_news):
        with pytest.raises(FileNotFoundError):
            loader(data_home=tmp_path, download=False)
    _tiny(tmp_path)
    load = datasets.load_tiny_shakespeare
    assert load(data_home=tmp_path, return_text=True, download=False) == "bacaba"
    x, y = load(data_home=tmp_path, tokenizer=tokenizer, block_size=5, dtype=np.int32)
    _equal(x, np.array([list(map(ord, "bacab"))], np.int32))
    _equal(y, np.array([list(map(ord, "acaba"))], np.int32))
    with pytest.raises(ValueError):
        load(data_home=tmp_path, block_size=1)
    with pytest.raises(RuntimeError):
        load(data_home=tmp_path, block_size=6)


def test_tiny_stories_text(tmp_path):
    load = datasets.load_tiny_stories
    with pytest.raises(FileNotFoundError):
        load(data_home=tmp_path, download=False)
    # Separators inside a line and empty stories, with text after the last separator.
    text = "  One day.\nThe end.\n<|endoftext|>\n\n<|endoftext|>Two<|endoftext|>\nThree\n"
    _write(tmp_path, "tiny_stories/TinyStoriesV2-GPT4-train.txt", text)
    _write(tmp_path, "tiny_stories/TinyStoriesV2-GPT4-valid.txt", "Four\n<|endoftext|>")
    stories = ["One day.\nThe end.", "Two", "Three"]
    assert load(data_home=tmp_path, return_text=True) == stories
    assert load(data_home=tmp_path, return_text=True, split="valid") == ["Four"]
    for k in (1, 2, 3, 10):
        assert load(data_home=tmp_path, return_text=True, max_stories=k) == stories[:k]
    for bad in ({"split": "test"}, {"max_stories": 0}, {"block_size": 1}):
        with pytest.raises(ValueError):
            load(data_home=tmp_path, **bad)
    with pytest.raises(RuntimeError):
        load(data_home=tmp_path, max_stories=1, block_size=40)


def test_tiny_stories_max_stories_stops_reading(tmp_path):
    # Bytes after the requested stories are never decoded, so a 2.2 GB file
    # is not read in full for a small subset.
    # The file is decoded as strict UTF-8, so reading the last byte is an error.
    data = b"ab\n<|endoftext|>\n" + b"x" * (1 << 23) + b"\xff"
    _write(tmp_path, "tiny_stories/TinyStoriesV2-GPT4-train.txt", data)
    load = datasets.load_tiny_stories
    assert load(data_home=tmp_path, return_text=True, max_stories=1) == ["ab"]
    with pytest.raises(UnicodeDecodeError):
        load(data_home=tmp_path, return_text=True, max_stories=2)


def test_tiny_stories_tokenizer(tmp_path):
    from lunarlearn.tokenizer import BPETokenizer, get_regex

    _write(tmp_path, "tiny_stories/TinyStoriesV2-GPT4-train.txt", "Tom ran.\n<|endoftext|>\nSue sat.")
    _write(tmp_path, "tiny_stories/TinyStoriesV2-GPT4-valid.txt", "x")
    tokenizer = BPETokenizer(vocab_size=270, regex_pattern=get_regex("gpt2"), lowercase=False)
    tokenizer.train("Tom ran. Sue sat.", mode="heap")
    # Each story ends with <eos>, so a model learns where a story stops.
    ids = tokenizer.encode("Tom ran.", add_eos=True) + tokenizer.encode("Sue sat.", add_eos=True)
    x, y = datasets.load_tiny_stories(
        data_home=tmp_path, tokenizer=tokenizer, block_size=4, stride=3, dtype=np.int32
    )
    starts = range(0, len(ids) - 4, 3)
    _equal(x, np.array([ids[i:i + 4] for i in starts], np.int32))
    _equal(y, np.array([ids[i + 1:i + 5] for i in starts], np.int32))
    assert tokenizer.special_tokens["<eos>"] in x


@pytest.mark.parametrize("legacy", [False, True], ids=["archive", "directory"])
@pytest.mark.parametrize("name", ["20newsgroups", "imdb_reviews"])
def test_text_file_order(tmp_path, monkeypatch, name, legacy):
    news = name == "20newsgroups"
    root = tmp_path / name
    cache = root / ("raw" if news else "aclImdb")
    archive = "20news-bydate.tar.gz" if news else "aclImdb_v1.tar.gz"
    classes = ("alt", "sci") if news else ("neg", "pos")
    files = {}
    for split in ("test", "train"):
        for topic in reversed(classes):
            for number in ("2", "10"):
                folder = f"20news-bydate-{split}" if news else split
                path = f"{folder}/{topic}/{number}" + ("" if news else ".txt")
                text = f"{split} {topic} {number}\r\ncafé\r"
                data = text.encode("latin-1" if news else "utf-8")
                if legacy:
                    _write(cache, path, data)
                files[path if news else "aclImdb/" + path] = b"stale" if legacy else data
    if not news:
        files["aclImdb/train/unsup/1.txt"] = b"unlabelled"
        files["aclImdb/test/neg/notes.csv"] = b"metadata"
    _archive(root, archive, files)
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda *a: sorted(listdir(*a), reverse=True))

    for subset in (("train", "test") if news else ("train", "test", "all")):
        splits = ("train", "test") if subset == "all" else (subset,)
        expected = [
            f"{split} {topic} {number}\ncafé\n"
            for split in splits
            for topic in classes
            for number in ("10", "2")
        ]
        texts, labels = datasets.load(name, data_home=tmp_path, subset=subset)
        assert texts == expected
        _equal(labels, np.array([0, 0, 1, 1] * len(splits), np.int64))
        if news:
            if legacy:
                ds = datasets.TwentyNewsgroupsDataset(cache, subset)
            else:
                ds = datasets.load_20newsgroups(
                    data_home=tmp_path, subset=subset, as_dataset=True
                )
            assert ds.class_names == list(classes)
            assert [ds[i] for i in range(len(ds))] == [
                {"text": text, "label": i // 2} for i, text in enumerate(expected)
            ]
    assert cache.exists() == legacy


def test_newsgroups_label_order(tmp_path, monkeypatch):
    # ext4 lists directories in hash order and NTFS by name. Reverse the listing, so
    # that the alphabetical order of labels does not come from the file system.
    _news(tmp_path)
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda *a: sorted(listdir(*a), reverse=True))
    for subset in ("train", "test"):
        texts, y = datasets.load_20newsgroups(data_home=tmp_path, subset=subset)
        assert texts == [f"{subset} alt café", f"{subset} sci café"]
        _equal(y, np.array([0, 1], np.int64))


@pytest.mark.parametrize(
    "name", ["fashion_mnist", "cifar10", "cifar100", "stl10", "svhn"]
)
def test_raw_pixels(name, tmp_path, dtype, monkeypatch):
    x, y, _ = _prepare(name, tmp_path, monkeypatch, dtype)
    bundle = datasets.load(
        name,
        data_home=tmp_path,
        normalize=False,
        return_X_y=False,
        **({"label_mode": "coarse"} if name == "cifar100" else {}),
    )
    count = 5 if name == "cifar10" else 1
    _equal(bundle.X, np.rint(x[:count] * 255))
    if name == "cifar100":
        assert bundle.target_names == ["animal", "fruit"]
        _equal(bundle.y, np.array([1], np.int64))
    else:
        _equal(bundle.y, y[:count])


def test_pets_tasks(tmp_path, dtype):
    _pets(tmp_path)
    load = datasets.load_oxford_iiit_pet
    for task in ("both", "segmentation"):
        args = dict(data_home=tmp_path, subset="test", task=task, include_binary=True)
        paths, targets = load(**args)
        sample = load(**args, download=False, as_dataset=True)[0]
        assert sample["image_id"] == "Persian_2"
        assert paths == [sample["image_path"]]
        with Image.open(paths[0]) as image:
            assert image.format == "JPEG" and image.size == (9, 6)
        mask = sample["mask_path"]
        assert Path(mask).name == "Persian_2.png"
        with Image.open(mask) as image:
            assert image.format == "PNG" and image.getpixel((1, 1)) == 2
        if task == "both":
            assert targets == [
                dict(label=23, bin_label=0, image_id="Persian_2", mask_path=mask)
            ]
            _equal(sample["bin_label"], np.array(0, np.int64))
            _equal(sample["label"], np.array(23, np.int64))
        else:
            assert targets == [mask] and "label" not in sample


def test_voc_tar(tmp_path, dtype):
    _voc(tmp_path)
    paths, targets = datasets.load_voc2007_detection(data_home=tmp_path, subset="train")
    assert targets[0]["image_id"] == "000001"
    with Image.open(paths[0]) as image:
        assert image.format == "JPEG"


def test_voc_splits(tmp_path, dtype, monkeypatch):
    _prepare("voc2007_detection", tmp_path, monkeypatch, dtype)
    for subset, i in [("train", 1), ("val", 2), ("test", 3)]:
        ds = datasets.load_voc2007_detection(
            data_home=tmp_path, subset=subset, as_dataset=True, download=False
        )
        assert len(ds) == 1 and ds[0]["image_id"] == f"{i:06d}"


def test_voc_second_archive(tmp_path):
    _voc(tmp_path)
    folder = tmp_path / "voc2007"
    with tarfile.open(folder / "VOCtrainval_06-Nov-2007.tar") as archive:
        archive.extractall(folder, filter="data")
    _, targets = datasets.load_voc2007_detection(data_home=tmp_path, subset="test")
    assert targets[0]["image_id"] == "000003"


@pytest.mark.slow
def test_optional_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('scipy','PIL','nltk'):
    sys.modules[name] = None
import lunarlearn.data
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("name", ["svhn", "olivetti_faces", "folder", "csv"])
def test_missing_dependency(name, tmp_path, monkeypatch):
    if name in ("svhn", "olivetti_faces"):
        _faces(tmp_path)
        package = "scipy"
    else:
        package = "PIL"
        _write(tmp_path, "cat/1.jpg", _image("JPEG"))
        csv = _write(tmp_path, "labels.csv", "path,label\ncat/1.jpg,0")
        ds = (
            ImageDataset(tmp_path)
            if name == "folder"
            else CSVImageDataset(csv, img_root=tmp_path)
        )
    for key in list(sys.modules):
        if key == package or key.startswith(package + "."):
            monkeypatch.setitem(sys.modules, key, None)
    with pytest.raises(ImportError, match=r'pip install "lunarlearn\[data\]"'):
        if package == "PIL":
            ds[0]
        else:
            datasets.load(name, data_home=tmp_path)
