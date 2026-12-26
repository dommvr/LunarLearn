"""Verify that Unigram treats the text of a special token as ordinary text."""

from fractions import Fraction

import pytest

from lunarlearn.tokenizer import UnigramTokenizer
from tests.tokenizer.test_unigram_em import _enumerate, _log


K780 = pytest.mark.xfail(strict=True, reason="K-780")
SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")


def _train(corpus, max_iters=8, **options):
    tokenizer = UnigramTokenizer(vocab_size=200, **options)
    tokenizer.train(corpus, max_iters=max_iters)
    return tokenizer


def _reloaded(tokenizer, path):
    tokenizer.save(path)
    restored = UnigramTokenizer()
    restored.load(path)
    return restored


def _special_ids(tokenizer):
    return {tokenizer.sym2id[token] for token in SPECIALS}


# =============================================================================
# Round trip
# =============================================================================
@K780
@pytest.mark.parametrize("loaded", [False, True], ids=["trained", "loaded"])
def test_rare_characters_of_a_special_token(loaded, tmp_path):
    """The characters "<" and ">" are so rare that the token <eos> was more probable."""
    tokenizer = _train(["abcd xyz qrst"] * 5 + ["<poems>"])
    if loaded:
        tokenizer = _reloaded(tokenizer, tmp_path / "model.json")

    ids = tokenizer.encode("ab<eos>cd")

    assert tokenizer.decode(ids) == "ab<eos>cd"
    assert not _special_ids(tokenizer) & set(ids)


@pytest.mark.parametrize("loaded", [False, True], ids=["trained", "loaded"])
@pytest.mark.parametrize(
    "token, specials",
    [
        # Without special tokens only add_bos and add_eos are wrong: they add an ordinary piece.
        pytest.param(token, specials, marks=K780 if specials or token in ("<bos>", "<eos>") else ())
        for token in SPECIALS
        for specials in (True, False)
    ],
)
def test_special_tokens_in_the_corpus_and_in_the_text(token, specials, loaded, tmp_path):
    corpus = [f"ab{token}cd", f"{token}{token} ab", token] * 4
    tokenizer = _train(corpus, add_special_tokens=specials)
    if loaded:
        tokenizer = _reloaded(tokenizer, tmp_path / "model.json")

    for text in (*corpus[:3], f"cd{token}", f"{token}ab {token}"):
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text
        wrapped = tokenizer.encode(text, add_bos=True, add_eos=True)
        if specials:
            assert not _special_ids(tokenizer) & set(ids)
            assert wrapped == [tokenizer.sym2id["<bos>"], *ids, tokenizer.sym2id["<eos>"]]
            assert tokenizer.decode(wrapped) == text
        else:
            assert wrapped == ids


@K780
def test_old_file_with_a_frequent_special_token(tmp_path):
    """Older training could give <eos> a high probability, but the file format is the same."""
    tokenizer = UnigramTokenizer(max_len=5)
    pieces = ["▁", "a", "<", "e", "o", "s", ">", *SPECIALS]
    tokenizer.id2sym = pieces
    tokenizer.probs = {**dict.fromkeys(pieces, 0.01), "<eos>": 0.9}
    restored = _reloaded(tokenizer, tmp_path / "old.json")

    assert restored.id2sym == pieces
    assert restored.encode("a<eos>", add_eos=True) == [0, 1, 2, 3, 4, 5, 6, 10]


# =============================================================================
# The three places that look up pieces
# =============================================================================
@pytest.mark.parametrize("specials", [pytest.param(True, marks=K780), False])
def test_initial_vocabulary_counts_special_tokens_only_as_text(specials):
    tokenizer = _train(["a<eos>"] * 3, max_iters=0, add_special_tokens=specials)
    probs = tokenizer.probs

    # The start is uniform over the substrings of the corpus.
    assert probs["<eos"] == probs["eos>"] == probs["a"]
    if specials:
        # <pad> is not in the corpus, so all four have the same tiny probability.
        assert len({probs[token] for token in SPECIALS}) == 1
        assert probs["<eos>"] < 1e-6 * probs["a"]
        assert tokenizer.id2sym[-4:] == list(SPECIALS)
    else:
        assert probs["<eos>"] == probs["a"]
        assert not {"<pad>", "<unk>", "<bos>"} & set(probs)


PROBS = {
    "a": Fraction(1, 10),
    "<": Fraction(1, 20),
    "e": Fraction(1, 20),
    "o": Fraction(1, 10),
    "s": Fraction(1, 20),
    ">": Fraction(1, 20),
    "<eos": Fraction(1, 10),
    "a<": Fraction(1, 10),
    "<eos>": Fraction(2, 5),
}


def _with_probabilities(specials):
    tokenizer = UnigramTokenizer(max_len=5, add_special_tokens=specials)
    tokenizer.probs = {piece: float(p) for piece, p in PROBS.items()}
    tokenizer.id2sym = list(PROBS)
    tokenizer.sym2id = {piece: i for i, piece in enumerate(PROBS)}
    return tokenizer


@pytest.mark.parametrize("specials", [pytest.param(True, marks=K780), False])
@pytest.mark.parametrize("sentence", ["<eos>", "a<eos>a", "<eos><eos>"])
def test_expected_counts_of_a_sentence_with_a_special_token(sentence, specials):
    pieces = {piece: p for piece, p in PROBS.items() if not (specials and piece == "<eos>")}
    total, expected = _enumerate(sentence, pieces)
    tokenizer = _with_probabilities(specials)

    counts, logprob = tokenizer.forward_backward(sentence)

    assert logprob == pytest.approx(_log(total), rel=1e-12)
    assert ("<eos>" in expected) is not specials
    assert dict(counts) == pytest.approx({w: float(c) for w, c in expected.items()}, rel=1e-12)


@pytest.mark.parametrize("specials", [pytest.param(True, marks=K780), False])
def test_encode_uses_a_special_token_only_as_ordinary_text(specials):
    tokenizer = _with_probabilities(specials)
    # The pattern-free normalization puts "▁" first. It is one more certain piece.
    tokenizer.id2sym.append("▁")
    tokenizer.sym2id["▁"] = len(PROBS)
    tokenizer.probs["▁"] = 1.0

    pieces = [tokenizer.id2sym[i] for i in tokenizer.encode("a<eos>")]

    # a + <eos> has 0.1 * 0.4, and without <eos> the best is a + <eos + > with 0.1 * 0.1 * 0.05.
    assert pieces == (["▁", "a", "<eos", ">"] if specials else ["▁", "a", "<eos>"])
