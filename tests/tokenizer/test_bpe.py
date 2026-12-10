"""Verify BPE training and the public encoding and decoding API."""

import pytest

from lunarlearn.tokenizer import BPETokenizer, get_regex


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("naive", marks=pytest.mark.xfail(strict=True, reason="K-037")),
        pytest.param("heap", marks=pytest.mark.xfail(strict=True, reason="K-038")),
    ],
)
def test_training_merges_most_frequent_pairs_in_order(mode):
    tokenizer = BPETokenizer(type="characters", vocab_size=4, add_special_tokens=False)
    tokenizer.train("ababab", mode=mode)

    # a b a b a b: (a, b) occurs 3 times and (b, a) occurs twice.
    # ab ab ab: (ab, ab) occurs twice, yielding abab ab in one left-to-right pass.
    # Two alphabet symbols and two merges fill the vocabulary.
    merges = [
        (tokenizer.id2sym[left], tokenizer.id2sym[right], tokenizer.id2sym[merged])
        for (left, right), merged in tokenizer.merges.items()
    ]
    assert merges == [("a", "b", "ab"), ("ab", "ab", "abab")]


@pytest.mark.xfail(strict=True, reason="K-039")
def test_encode_applies_learned_merges():
    tokenizer = BPETokenizer(type="characters", vocab_size=3, add_special_tokens=False)
    tokenizer.train("ababab", mode="heap")

    # The only learned pair is (a, b). In a b a b, both disjoint pairs merge.
    (ab_id,) = tokenizer.merges.values()
    assert tokenizer.encode("abab") == [ab_id, ab_id]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Ala,  kot!\n",
        pytest.param(
            "\x00\x01\x02\x03", marks=pytest.mark.xfail(strict=True, reason="K-040")
        ),
    ],
)
def test_bytes_round_trip_preserves_input(text):
    tokenizer = BPETokenizer(vocab_size=260, lowercase=False)
    tokenizer.train("x", mode="heap")

    assert tokenizer.decode(tokenizer.encode(text)) == text


@pytest.mark.xfail(strict=True, reason="K-040")
def test_character_round_trip_preserves_input():
    tokenizer = BPETokenizer(
        type="characters", vocab_size=9, lowercase=False, freq_threshold=2
    )
    tokenizer.train("A b!", mode="heap")

    # Adjacent pairs occur once, so the four input characters remain separate.
    assert tokenizer.decode(tokenizer.encode("A b!")) == "A b!"


def test_byte_alphabet_covers_unseen_unicode():
    tokenizer = BPETokenizer(vocab_size=260, lowercase=False)
    tokenizer.train("x", mode="heap")

    # The two UTF-8 bytes for é are C3 A9, even in a model trained only on ASCII.
    ids = tokenizer.encode("é")
    assert [tokenizer.id2sym[token_id] for token_id in ids] == [b"\xc3", b"\xa9"]
    assert tokenizer.decode(ids) == "é"


@pytest.mark.xfail(strict=True, reason="K-041")
def test_character_mode_uses_unknown_token_for_unseen_character():
    tokenizer = BPETokenizer(type="characters", vocab_size=5)
    tokenizer.train("a")

    assert tokenizer.encode("é") == [tokenizer.special_tokens["<unk>"]]


def test_batch_special_tokens_wrap_each_sequence_and_decode_strips_them():
    tokenizer = BPETokenizer(vocab_size=260, lowercase=False)
    tokenizer.train("A", mode="heap")
    pad, unk, bos, eos = (
        tokenizer.special_tokens[token]
        for token in ("<pad>", "<unk>", "<bos>", "<eos>")
    )
    plain = tokenizer.encode("A")

    assert len({pad, unk, bos, eos, *plain}) == 5
    assert tokenizer.encode_batch(["A", ""], add_bos=True, add_eos=True) == [
        [bos, *plain, eos],
        [bos, eos],
    ]
    assert tokenizer.decode_batch([[pad, bos, *plain, eos], [bos, eos]]) == ["A", ""]


@pytest.mark.xfail(strict=True, reason="K-042")
def test_special_tokens_can_be_disabled():
    tokenizer = BPETokenizer(vocab_size=256, add_special_tokens=False)
    tokenizer.train("a")

    assert tokenizer.encode("a", add_bos=True, add_eos=True) == tokenizer.encode("a")


def test_training_is_deterministic_with_tied_frequencies():
    def train():
        tokenizer = BPETokenizer(
            type="characters", vocab_size=5, add_special_tokens=False
        )
        # Both pairs occur twice: b a b a b. Either tie-break is acceptable if stable.
        tokenizer.train("babab", mode="heap")
        return tokenizer

    first, second = train(), train()

    assert first.merges
    assert list(first.merges.items()) == list(second.merges.items())
    assert first.id2sym == second.id2sym
    assert first.encode("baba") == second.encode("baba")


def test_regex_and_lowercase_normalize_the_input():
    tokenizer = BPETokenizer(vocab_size=260, regex_pattern=get_regex("wordpunct"))
    tokenizer.train("x")

    assert tokenizer.decode(tokenizer.encode("ALA,  KOT!")) == "ala,  kot!"


@pytest.mark.xfail(strict=True, reason="K-022")
def test_save_and_load_preserve_pretokenization(tmp_path):
    tokenizer = BPETokenizer(vocab_size=260, regex_pattern=("re", r"[A-Za-z]+"))
    tokenizer.train("x")
    path = tmp_path / "bpe.json"
    tokenizer.save(path)

    restored = BPETokenizer()
    restored.load(path)

    # The configured regex keeps words and drops punctuation before encoding.
    assert restored.decode(restored.encode("A!B")) == "ab"
