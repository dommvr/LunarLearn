"""Verify the EM training of the Unigram tokenizer against exact enumeration."""

import math
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import lunarlearn.tokenizer
from lunarlearn.tokenizer import UnigramTokenizer, get_regex


K737 = pytest.mark.xfail(strict=True, reason="K-737")
K738 = pytest.mark.xfail(strict=True, reason="K-738")
K779 = pytest.mark.xfail(strict=True, reason="K-779")


def _tokenizer(probs):
    tokenizer = UnigramTokenizer(
        max_len=max(map(len, probs)), add_special_tokens=False
    )
    tokenizer.probs = {piece: float(p) for piece, p in probs.items()}
    return tokenizer


def _segmentations(sentence, vocabulary):
    if not sentence:
        yield []
    for end in range(1, len(sentence) + 1):
        if sentence[:end] in vocabulary:
            for rest in _segmentations(sentence[end:], vocabulary):
                yield [sentence[:end], *rest]


def _enumerate(sentence, probs):
    """Return P(s) and the posterior expected counts, both as exact fractions."""
    total, counts = Fraction(0), {}
    for pieces in _segmentations(sentence, probs):
        p = math.prod((probs[piece] for piece in pieces), start=Fraction(1))
        total += p
        for piece in pieces:
            counts[piece] = counts.get(piece, 0) + p
    return total, {piece: c / total for piece, c in counts.items()}


def _exact_probability(sentence, probs):
    """Sum over all segmentations of a long sentence, without rounding."""
    longest = max(map(len, probs))
    ways = [Fraction(1)]
    for end in range(1, len(sentence) + 1):
        ways.append(
            sum(
                (
                    ways[start] * probs.get(sentence[start:end], 0)
                    for start in range(max(0, end - longest), end)
                ),
                Fraction(0),
            )
        )
    return ways[-1]


def _log(fraction):
    # The logarithms of the two integers are finite even if the ratio underflows.
    return math.log(fraction.numerator) - math.log(fraction.denominator)


VOCABULARIES = {
    "characters": {"a": Fraction(1, 2), "b": Fraction(1, 3), "c": Fraction(1, 6)},
    "overlapping": {
        "a": Fraction(1, 10),
        "b": Fraction(1, 5),
        "c": Fraction(1, 20),
        "ab": Fraction(1, 4),
        "ba": Fraction(1, 10),
        "abc": Fraction(1, 5),
        "cab": Fraction(1, 10),
    },
    # A rare piece next to frequent ones: the terms of one sum differ by 1e9.
    "skewed": {
        "a": Fraction(1, 10**9),
        "b": Fraction(1, 2),
        "c": Fraction(1, 4),
        "ab": Fraction(1, 10**4),
        "bca": Fraction(1, 5),
    },
    # Without single characters some positions cannot be reached.
    "sparse": {
        "ab": Fraction(1, 2),
        "abc": Fraction(1, 8),
        "ca": Fraction(1, 8),
        "cab": Fraction(1, 4),
    },
}
SENTENCES = ("ab", "abcab", "abcabcab", "abababcab", "abcababcabab")


@K737
@pytest.mark.parametrize("name", VOCABULARIES)
@pytest.mark.parametrize("sentence", SENTENCES)
def test_expected_counts_match_enumeration(name, sentence):
    probs = VOCABULARIES[name]
    total, expected = _enumerate(sentence, probs)
    tokenizer = _tokenizer(probs)

    counts, logprob = tokenizer.forward_backward(sentence)

    assert logprob == pytest.approx(_log(total), rel=1e-12)
    assert tokenizer.forward_logprob(sentence) == pytest.approx(_log(total), rel=1e-12)
    positive = {piece: c for piece, c in counts.items() if c > 0}
    assert positive == pytest.approx(
        {piece: float(c) for piece, c in expected.items()}, rel=1e-12
    )


@K737
@pytest.mark.parametrize("sentence", ["b", "abx", "xab", "abxab"])
def test_sentence_without_segmentation_gives_no_counts(sentence):
    counts, logprob = _tokenizer(VOCABULARIES["sparse"]).forward_backward(sentence)

    assert sum(counts.values()) == 0
    assert logprob == -math.inf


@K737
@pytest.mark.parametrize("length", [200, 2000])
def test_long_sentence_counts_every_character_once(length):
    probs = VOCABULARIES["skewed"]
    # Runs of "a" need the rare piece, so 2000 characters underflow float64.
    sentence = "".join(random.Random(0).choices("abc", weights=(1, 4, 4), k=length))
    tokenizer = _tokenizer(probs)
    exact = _log(_exact_probability(sentence, probs))
    if length == 2000:
        assert exact < math.log(5e-324)

    counts, logprob = tokenizer.forward_backward(sentence)

    # Each segmentation covers each character exactly once, and so does the average.
    assert sum(c * len(piece) for piece, c in counts.items()) == pytest.approx(
        length, rel=1e-9
    )
    assert logprob == pytest.approx(exact, rel=1e-12)
    assert logprob == pytest.approx(tokenizer.forward_logprob(sentence), rel=1e-12)


def _long_sentences():
    rng = random.Random(0)
    words = "the cat sat on a mat and then that rat ran to the hat".split()
    # Lengths from about 10 to 700 characters.
    return [" ".join(rng.choices(words, k=k)) for k in (3, 10, 40, 100, 180)]


def _log_likelihood(tokenizer, sentences):
    return sum(tokenizer.forward_logprob("▁" + s.replace(" ", "▁")) for s in sentences)


@K737
def test_em_never_lowers_the_likelihood_of_long_sentences():
    sentences = _long_sentences()
    # The vocabulary size is far above the number of substrings, so nothing is pruned.
    tokenizer = UnigramTokenizer(vocab_size=10**6, max_len=4)
    tokenizer.train(sentences, max_iters=0)
    history = [_log_likelihood(tokenizer, sentences)]

    for _ in range(8):
        totals = {}
        for sentence in sentences:
            counts, _ = tokenizer.forward_backward("▁" + sentence.replace(" ", "▁"))
            for piece, count in counts.items():
                totals[piece] = totals.get(piece, 0.0) + count
        tokenizer.m_step(totals)
        history.append(_log_likelihood(tokenizer, sentences))

    # The smoothing constant of the M step may cost about 1e-12 per piece.
    steps = [after - before for before, after in zip(history, history[1:], strict=False)]
    assert min(steps) > -1e-6
    # EM on a uniform start gains most in its first step.
    assert steps[0] > 100


def test_one_training_step_normalizes_the_expected_counts():
    sentences = ["abab", "ba", "abba"]
    vocabulary = {
        s[i:j]
        for s in ("▁" + sentence for sentence in sentences)
        for i in range(len(s))
        for j in range(i + 1, min(i + 3, len(s)) + 1)
    }
    uniform = dict.fromkeys(vocabulary, Fraction(1, len(vocabulary)))
    totals = {}
    for sentence in sentences:
        for piece, count in _enumerate("▁" + sentence, uniform)[1].items():
            totals[piece] = totals.get(piece, 0) + count
    mass = sum(totals.values())

    tokenizer = UnigramTokenizer(vocab_size=1000, max_len=3, add_special_tokens=False)
    tokenizer.train(sentences, max_iters=1)

    # M step: p(w) = E[c(w)] / sum of E[c].
    expected = {piece: float(count / mass) for piece, count in totals.items()}
    assert tokenizer.probs == pytest.approx(expected, rel=1e-9)


@K737
def test_training_on_long_sentences_beats_uniform_probabilities():
    rng = random.Random(1)
    words = "the cat sat on a mat and then that rat ran to the hat".split()
    # Every sentence has about 2000 characters, so every P(s) underflows float64.
    sentences = [" ".join(rng.choices(words, k=500)) for _ in range(3)]
    tokenizer = UnigramTokenizer(vocab_size=60, max_len=5)
    tokenizer.train(sentences)
    trained = _log_likelihood(tokenizer, sentences)

    tokenizer.probs = dict.fromkeys(tokenizer.probs, 1 / len(tokenizer.probs))
    uniform = _log_likelihood(tokenizer, sentences)

    characters = sum(len(s) + 1 for s in sentences)
    assert trained / characters > uniform / characters + 0.1


@K779
def test_piece_ids_do_not_depend_on_string_hashing():
    # Python randomizes the order of a set of strings in every process. The script loads
    # only the tokenizer package, because importing all of lunarlearn takes seconds.
    script = (
        "from tokenizer import UnigramTokenizer\n"
        "t = UnigramTokenizer(freq_threshold=2)\n"
        "t.train(['abcdefgh ab'])\n"
        "print('ids', ascii(t.id2sym))\n"
    )
    folder = Path(lunarlearn.tokenizer.__file__).parent.parent
    outputs = set()
    for seed in ("1", "2", "3"):
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(folder)},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.add(result.stdout.splitlines()[-1])

    assert len(outputs) == 1


# =============================================================================
# Sentences of a string corpus
# =============================================================================
TEXT = "The library works. New line!\nIs it 3.14? Yes... Really?! No mark"
TEXT_SENTENCES = [
    "The library works.",
    "New line!",
    "Is it 3.",
    "14?",
    "Yes...",
    "Really?!",
    "No mark",
]
PATTERNS = {"none": None, "wordpunct": get_regex("wordpunct"), "gpt2": get_regex("gpt2")}


@K738
@pytest.mark.parametrize("pattern", PATTERNS)
def test_string_corpus_keeps_sentence_punctuation(pattern):
    tokenizer = UnigramTokenizer(regex_pattern=PATTERNS[pattern])
    tokenizer.train(TEXT)

    assert {".", "!", "?"} <= tokenizer.sym2id.keys()


@K738
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("vocab_size", [60, 32000])
def test_string_corpus_round_trip_with_many_sentences(pattern, vocab_size):
    tokenizer = UnigramTokenizer(
        vocab_size=vocab_size, regex_pattern=PATTERNS[pattern], lowercase=False
    )
    tokenizer.train(TEXT)
    text = TEXT.replace("\n", " ")

    assert tokenizer.decode(tokenizer.encode(text)) == text


@K738
@pytest.mark.parametrize("pattern", PATTERNS)
def test_string_and_list_of_sentences_give_the_same_model(pattern):
    from_string = UnigramTokenizer(max_len=5, regex_pattern=PATTERNS[pattern])
    from_string.train(TEXT)
    from_list = UnigramTokenizer(max_len=5, regex_pattern=PATTERNS[pattern])
    from_list.train(TEXT_SENTENCES)

    # Equal pieces mean equal characters and the same sentence boundaries.
    assert set("".join(from_string.id2sym)) == set("".join(from_list.id2sym))
    assert from_string.probs == pytest.approx(from_list.probs)


@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\n\n", pytest.param("\r", marks=K738)])
def test_line_ends_separate_sentences(line_end):
    tokenizer = UnigramTokenizer(max_len=20)
    tokenizer.train(f"ab{line_end}cd", max_iters=0)
    expected = UnigramTokenizer(max_len=20)
    expected.train(["ab", "cd"], max_iters=0)

    assert set(tokenizer.id2sym) == set(expected.id2sym)
