"""Exercise the optional WordNet interface without a corpus or network access."""

import sys
import urllib.request
from types import ModuleType, SimpleNamespace

import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation.utils import WordNetSynonyms


@pytest.fixture(autouse=True)
def wordnet(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected download")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    nltk = ModuleType("nltk")
    nltk.download = offline
    nltk.corpus = ModuleType("nltk.corpus")
    nltk.corpus.wordnet = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "nltk", nltk)
    monkeypatch.setitem(sys.modules, "nltk.corpus", nltk.corpus)
    return nltk.corpus.wordnet


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, ["fast", "swift", "rapid"]),
        ({"max_synonyms": 2}, ["fast", "swift"]),
        ({"keep_single_word": False}, ["fast", "very fast", "swift", "rapid"]),
    ],
)
def test_synonyms(lunar, wordnet, device, options, expected):
    if device == "gpu":
        backend.use_gpu()
        backend.set_dtype("float32")
    calls = []

    def group(*names):
        return SimpleNamespace(
            lemmas=lambda: [SimpleNamespace(name=lambda n=n: n) for n in names]
        )

    def lookup(word):
        calls.append(word)
        if word == "quick":
            return [
                group("Quick", "fast", "very_fast"),
                group("FAST", "Swift", "rapid"),
            ]
        return []

    wordnet.synsets = lookup
    provider = WordNetSynonyms(**options)
    for _ in range(2):
        assert provider.get("quick") == expected
        assert provider.get("unknown") == []
    assert calls == ["quick", "unknown"]


@pytest.mark.xfail(strict=True, reason="K-059")
def test_missing_nltk(monkeypatch):
    monkeypatch.setitem(sys.modules, "nltk.corpus", None)
    monkeypatch.setitem(sys.modules, "nltk", None)
    with pytest.raises(ImportError, match=r'pip install "lunarlearn\[data\]"'):
        WordNetSynonyms()


@pytest.mark.xfail(strict=True, reason="K-059")
def test_missing_corpus(wordnet):
    def missing(word):
        raise LookupError("missing corpus")

    wordnet.synsets = missing
    with pytest.raises(
        (LookupError, RuntimeError, ImportError),
        match=r"""nltk(?:\.download\(['"]wordnet['"]\)|\.downloader wordnet)""",
    ):
        WordNetSynonyms().get("quick")
