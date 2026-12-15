"""Check which whitespace survives pretokenization and decoding."""

import pytest

from lunarlearn.tokenizer import BPETokenizer, UnigramTokenizer, build_regex
from lunarlearn.tokenizer.utils import PRESETS


PRESERVING = {
    **PRESETS,
    "custom": build_regex(),
    "separate_newlines": build_regex(unicode=False, split_newlines=True),
}
BPE_TYPES = ("bytes", "characters")
EDGES = (" ala", "ala ", " ala ", "\tala\n", "  ", " \t\n")
INTERIOR = ("", "ala  kot", "ala\tkot", "ala\nkot")


def _round_trip(kind, pattern, text):
    # Train on the exact input so unknown pieces cannot hide whitespace loss.
    if kind == "unigram":
        tokenizer = UnigramTokenizer(regex_pattern=pattern)
        tokenizer.train([text])
    else:
        tokenizer = BPETokenizer(type=kind, regex_pattern=pattern, vocab_size=270)
        tokenizer.train(text)
    return tokenizer.decode(tokenizer.encode(text))


@pytest.mark.xfail(strict=True, reason="K-046")
@pytest.mark.parametrize("preset", PRESERVING)
@pytest.mark.parametrize("text", EDGES)
def test_unigram_boundary_whitespace(preset, text):
    assert _round_trip("unigram", PRESERVING[preset], text) == text


@pytest.mark.parametrize("preset", PRESERVING)
@pytest.mark.parametrize("text", INTERIOR)
def test_unigram_interior_and_empty(preset, text):
    assert _round_trip("unigram", PRESERVING[preset], text) == text


@pytest.mark.parametrize("kind", BPE_TYPES)
@pytest.mark.parametrize("preset", [None, *PRESERVING])
@pytest.mark.parametrize("text", EDGES + INTERIOR)
def test_bpe_preserves_whitespace(kind, preset, text):
    assert _round_trip(kind, PRESERVING.get(preset), text) == text


@pytest.mark.parametrize("text", EDGES + INTERIOR)
def test_default_unigram_collapses_whitespace(text):
    assert _round_trip("unigram", None, text) == " ".join(text.split())


@pytest.mark.parametrize("kind", ("unigram", *BPE_TYPES))
@pytest.mark.parametrize("text", EDGES + INTERIOR)
def test_words_without_whitespace(kind, text):
    pattern = build_regex(keep_whitespace=False, leading_space=False)
    assert _round_trip(kind, pattern, text) == "".join(text.split())
