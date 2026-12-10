"""Verify Unigram segmentation and probabilities on small corpora."""

import math

import pytest

from lunarlearn.tokenizer import UnigramTokenizer, get_regex


@pytest.fixture
def trained_unigram():
    # The pretokenizer emits an entire line as one match, preserving its spaces.
    tokenizer = UnigramTokenizer(
        vocab_size=24, max_len=4, regex_pattern=("re", r".+"), lowercase=False
    )
    tokenizer.train(["ala"] * 8 + ["kot"])
    return tokenizer


def test_forward_backward_matches_all_segmentations():
    tokenizer = UnigramTokenizer(
        vocab_size=8, max_len=2, regex_pattern=("re", r".+"), add_special_tokens=False
    )
    tokenizer.train(["ab"], max_iters=0)

    # The substrings of ▁ab of length at most 2 are ▁, a, b, ▁a, ab.
    # Uniform initialization gives each probability 1/5. For ab there are two paths:
    # P(ab) + P(a)P(b) = 1/5 + 1/25 = 6/25.
    # Their posterior probabilities are (1/5)/(6/25) = 5/6 and (1/25)/(6/25) = 1/6.
    counts, logprob = tokenizer.forward_backward("ab")

    assert tokenizer.forward_logprob("ab") == pytest.approx(math.log(6 / 25))
    assert logprob == pytest.approx(math.log(6 / 25))
    assert counts == pytest.approx({"ab": 5 / 6, "a": 1 / 6, "b": 1 / 6})


def test_frequent_word_is_one_piece(trained_unigram):
    ids = trained_unigram.encode("ala")

    # One piece covers the leading space marker and all three letters.
    assert [trained_unigram.id2sym[token_id] for token_id in ids] == ["▁ala"]
    assert trained_unigram.decode(ids) == "ala"


def test_batch_round_trip_preserves_text(trained_unigram):
    texts = ["ala", "ala kot", "kot ala", ""]

    assert trained_unigram.decode_batch(trained_unigram.encode_batch(texts)) == texts


def test_special_tokens_wrap_and_can_be_stripped(trained_unigram):
    ids = trained_unigram.encode("ala", add_bos=True, add_eos=True)
    assert ids == [
        trained_unigram.sym2id["<bos>"],
        *trained_unigram.encode("ala"),
        trained_unigram.sym2id["<eos>"],
    ]

    padded = [trained_unigram.sym2id["<pad>"], *ids]
    assert trained_unigram.decode(padded) == "ala"
    assert trained_unigram.decode(padded, strip_specials=False) == "<pad><bos> ala<eos>"


def test_special_tokens_can_be_disabled():
    tokenizer = UnigramTokenizer(add_special_tokens=False, regex_pattern=("re", r".+"))
    tokenizer.train(["ala"])

    assert {"<pad>", "<unk>", "<bos>", "<eos>"}.isdisjoint(tokenizer.sym2id)
    assert tokenizer.encode("ala", add_bos=True, add_eos=True) == tokenizer.encode(
        "ala"
    )


def test_unseen_character_maps_to_one_unknown_token(trained_unigram):
    ordinary = trained_unigram.encode("ala")

    assert trained_unigram.encode("ala☃") == [
        *ordinary,
        trained_unigram.sym2id["<unk>"],
    ]


@pytest.mark.xfail(strict=True, reason="K-043")
def test_known_suffix_keeps_its_segmentation_after_unknown_character(trained_unigram):
    # The snowman has no vocabulary piece. Both surrounding ▁ala pieces are known.
    ids = trained_unigram.encode("ala☃ ala")

    assert [trained_unigram.id2sym[token_id] for token_id in ids] == [
        "▁ala",
        "<unk>",
        "▁ala",
    ]


@pytest.mark.xfail(strict=True, reason="K-022")
def test_default_normalization_collapses_whitespace():
    tokenizer = UnigramTokenizer()
    tokenizer.train(["ala kot"])

    assert tokenizer.decode(tokenizer.encode("  ALA\t  kot  ")) == "ala kot"


@pytest.mark.xfail(strict=True, reason="K-022")
def test_training_corpus_can_be_a_string():
    tokenizer = UnigramTokenizer(regex_pattern=("re", r".+"))
    tokenizer.train("ala. kot!\nala?")

    assert tokenizer.decode(tokenizer.encode("ala kot")) == "ala kot"


@pytest.mark.xfail(strict=True, reason="K-044")
def test_regex_pretokenization_preserves_existing_spaces_and_punctuation():
    tokenizer = UnigramTokenizer(regex_pattern=get_regex("wordpunct"), lowercase=False)
    text = "ala, kot"
    tokenizer.train([text])

    # The regex matches ala, comma, one space and kot. Concatenation reproduces the input.
    assert tokenizer.decode(tokenizer.encode(text)) == text


@pytest.mark.xfail(strict=True, reason="K-022")
def test_save_and_load_preserve_regex_and_segmentation(trained_unigram, tmp_path):
    path = tmp_path / "unigram.json"
    trained_unigram.save(path)

    restored = UnigramTokenizer()
    restored.load(path)

    assert restored.encode("ala kot") == trained_unigram.encode("ala kot")
    assert restored.decode(restored.encode("ala kot")) == "ala kot"
