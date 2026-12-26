"""Transforms of text and of token numbers: words, characters, spacing and masks."""

import re
from collections import Counter

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation import (
    BackTranslation,
    CharTypos,
    Paraphrase,
    PunctWhitespaceNoise,
    RandomCasing,
    RandomCharDeleteInsert,
    RandomDeletion,
    RandomInsertion,
    RandomSwap,
    SpanMaskingIds,
    SynonymReplacement,
    TextAugmentViaTokenizer,
    TokenDropoutIds,
    WordDropout,
)
from lunarlearn.data.augmentation.utils import simple_word_detokenize, simple_word_tokenize
from tests.data.dataloader.checks import host, int64

TEXT = "The small dog isn't fast (really): it paid 3.14 for \"state-of-the-art\" toys, twice."
MARKS = ".,:;!?()\"“”"


def _words(text):
    """Split at white space and strip the punctuation around each word."""
    words = [word.strip(MARKS) for word in text.split()]
    return [word for word in words if word]


def _frame(text):
    """Return the text with every word replaced by W, so only spacing and punctuation is left."""
    return re.sub(rf"[^\s{re.escape(MARKS)}]([^\s]*[^\s{re.escape(MARKS)}])?", "W", text)


# ===========================
# Words and spacing
# ===========================
@pytest.mark.parametrize("text", [
    "It isn't.", "He said: “it’s fine”.", "fast (really)", "fast (really) good, [yes] {no}!",
    "a \"quoted word\" and 'another one'", "state-of-the-art", "3.14 and 1,000.50 or -7 %",
    "$5, 10% & #1 @home a/b c_d e=f", "Wait... what?! ;-)", "a  b\t c\n\nd \r\n e", " a ", "", "  ",
    "zażółć gęślą jaźń", "हिन्दी 日本語 😀 x²", "end.Next one,two",
])
def test_split_and_join_gives_the_same_text(text):
    tokens = simple_word_tokenize(text)
    assert isinstance(tokens, list) and all(tokens)
    assert simple_word_detokenize(tokens) == text


def test_words_with_marks_inside_are_one_word():
    """Half of "isn't" or of "3.14" is not a word, and changing it would make a new one."""
    tokens = simple_word_tokenize(TEXT)
    assert [t for t in tokens if t[0].isalnum()] == _words(TEXT)


def test_join_separates_words_without_a_space():
    """The tokenizer never returns two words in a row, so the second one was inserted."""
    assert simple_word_detokenize(["a", "b", ",", " ", "c", "d", "."]) == "a b, c d."
    assert simple_word_detokenize([]) == ""


def _drop_words(monkeypatch, transform, text, dropped):
    """Apply the transform to the text so that exactly the words with these numbers are drawn."""
    draws = iter([0.0 if i in dropped else 0.9 for i in range(len(_words(text)))])
    with monkeypatch.context() as patch:
        patch.setattr(np.random, "rand", lambda: next(draws))
        return transform(text)


@pytest.mark.parametrize("cls", [RandomDeletion, WordDropout])
@pytest.mark.parametrize(("text", "dropped", "expected"), [
    ("The cat sat.", {0}, "cat sat."),
    ("The cat sat.", {1}, "The sat."),
    ("The cat sat.", {2}, "The cat."),
    ("The cat sat.", {0, 1}, "sat."),
    ("The cat sat.", {1, 2}, "The."),
    ("so fast (yes)", {1}, "so (yes)"),
    ("so (very fast) yes", {1}, "so (fast) yes"),
    ("so (very fast) yes", {2}, "so (very) yes"),
    ("it isn't 3.14, no", {1}, "it 3.14, no"),
    ("it isn't 3.14, no", {2}, "it isn't, no"),
    ("a\nb c", {1}, "a\nc"),
    ("x b\nc", {1}, "x\nc"),
    ("a  b", {0}, "b"),
])
def test_deletion_of_chosen_words(lunar, monkeypatch, cls, text, dropped, expected):
    """A word goes with one of the spaces around it, and the line breaks stay."""
    assert _drop_words(monkeypatch, cls(0.5), text, dropped) == expected


@pytest.mark.parametrize("cls", [RandomDeletion, WordDropout])
def test_deletion(lunar, cls):
    words, p, n = _words(TEXT), 0.3, 400
    transform, left = cls(p), 0
    for _ in range(n):
        out = transform(TEXT)
        rest = iter(words)
        assert all(word in rest for word in _words(out))  # the same words in the same order
        assert re.sub(r"[W\s]", "", _frame(out)) == re.sub(r"[W\s]", "", _frame(TEXT))
        assert not re.search(r"\s\s|\s[.,:)]|\(\s|^\s|\s$", out)
        left += len(_words(out))
    # Five standard deviations of the number of kept words.
    total = n * len(words)
    assert abs(left / total - (1 - p)) <= 5 * np.sqrt(p * (1 - p) / total)


@pytest.mark.parametrize("cls", [RandomDeletion, WordDropout])
def test_deletion_keeps_one_word(lunar, cls):
    """A text without words has no content, but it would keep its label."""
    seen = set()
    for _ in range(60):
        out = cls(1)("one, two three!")
        assert re.sub(r"\w+", "W", out) in ("W,!", ", W!")
        seen.update(_words(out))
    assert seen == {"one", "two", "three"}
    assert cls(1)("?!") == "?!"


def test_swap(lunar):
    words, seen = _words(TEXT), set()
    for _ in range(400):
        out = RandomSwap(1)(TEXT)
        assert _frame(out) == _frame(TEXT)
        changed = [i for i, (a, b) in enumerate(zip(_words(out), words, strict=True)) if a != b]
        assert len(changed) == 2
        i, j = changed
        assert _words(out)[i] == words[j] and _words(out)[j] == words[i]
        seen.update(changed)
    assert seen == set(range(len(words)))
    out = RandomSwap(20)(TEXT)
    assert sorted(_words(out)) == sorted(words) and _words(out) != words
    for text in ("one", "one!", "", "?!"):
        assert RandomSwap(3)(text) == text


SYNONYMS = {"small": ["tiny", "little"], "dog": ["hound"], "toys": ["puzzles", "gadgets", "games"]}


@pytest.mark.parametrize("n", [0, 1, 2, 3, 9])
def test_synonyms(lunar, n):
    """min(n, words with a synonym) words change, and nothing else."""
    words, seen = _words(TEXT), {}
    for _ in range(100):
        out = SynonymReplacement(n, SYNONYMS)(TEXT)
        assert _frame(out) == _frame(TEXT)
        pairs = [(a, b) for a, b in zip(words, _words(out), strict=True) if a != b]
        assert len(pairs) == min(n, 3)
        for word, new in pairs:
            seen.setdefault(word, set()).add(new)
    assert seen == ({word: set(new) for word, new in SYNONYMS.items()} if n else {})


@pytest.mark.parametrize(("text", "expected"), [
    ("a dog", "a hound"), ("Dog days", "Hound days"), ("A DOG!", "A HOUND!"),
    ("the (dog) sat", "the (hound) sat"), ("hotdog dogs", "hotdog dogs"), ("cat", "cat"),
])
def test_synonyms_keep_the_case_and_the_spacing(lunar, text, expected):
    assert SynonymReplacement(1, SYNONYMS)(text) == expected


def test_synonym_sources(lunar):
    from lunarlearn.data.augmentation.utils import SynonymProvider

    class Reversed(SynonymProvider):
        def get(self, word_lower):
            return [word_lower[::-1]]

    assert SynonymReplacement(1, Reversed())("Good") == "Doog"
    for synonyms in ("small", None):
        assert SynonymReplacement(1, synonyms)("good") in ("great", "nice", "solid", "decent")
    assert SynonymReplacement(1, {})("good") == "good"
    with pytest.raises(TypeError, match="synonyms"):
        SynonymReplacement(1, 3)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_insertion(lunar, n):
    """n synonyms of words of the text are added, also if most words have no synonym."""
    synonyms = {word: [f"new{word}"] for word in SYNONYMS}
    seen = set()
    for _ in range(60 * (n == 1) + 40):
        out = RandomInsertion(n, synonyms)(TEXT)
        words = _words(out)
        added = [word for word in words if word.startswith("new")]
        assert len(added) == n and len(words) == len(_words(TEXT)) + n
        # Without the new words, each with one space, the text is the original one.
        rest = re.sub(r"new\w+ ", "", out)
        rest = re.sub(r" new\w+", "", rest)
        assert rest == TEXT
        seen.update(added)
        seen.add(words.index(added[0]) if n == 1 else None)
    assert {"newsmall", "newdog", "newtoys"} <= seen
    if n == 1:
        assert 0 in seen and len(_words(TEXT)) in seen


def test_synonyms_with_several_words(lunar):
    """A phrase from the dict, or from WordNet, is separated from the words next to it."""
    synonyms = {"fast": ["very quick"], "dog": ["C++"]}
    assert SynonymReplacement(2, synonyms)("Fast dog.") == "Very quick C++."
    results = {RandomInsertion(1, synonyms)("fast dog") for _ in range(80)}
    assert results == {text for phrase in ("very quick", "C++") for text in (
        f"{phrase} fast dog", f"fast {phrase} dog", f"fast dog {phrase}",
    )}


def test_insertion_without_synonyms(lunar):
    for text in ("no words from the map", "", "?!", " "):
        assert RandomInsertion(3, SYNONYMS)(text) == text


@pytest.mark.parametrize(("make", "expected"), [
    (lambda **pair: RandomSwap(1, **pair), {"dog a", "a dog"}),
    (lambda **pair: SynonymReplacement(1, SYNONYMS, **pair), {"a hound"}),
    (lambda **pair: RandomInsertion(1, SYNONYMS, **pair), {"hound a dog", "a hound dog", "a dog hound"}),
    (lambda **pair: RandomDeletion(1, **pair), {"a", "dog"}),
    (lambda **pair: WordDropout(1, **pair), {"a", "dog"}),
], ids=["swap", "synonym", "insertion", "deletion", "dropout"])
def test_own_tokenizer(lunar, make, expected):
    """A tokenizer without tokens for spaces works too, if its detokenizer adds them."""
    transform = make(tokenizer=str.split, detokenizer=" ".join)
    results = {transform("a dog") for _ in range(40)}
    assert results <= expected and len(results) >= min(2, len(expected) - ("dog a" in expected))
    # Without a change the text is returned as it was, not joined again.
    assert make(tokenizer=str.split, detokenizer=" ".join)("?!  ?!") == "?!  ?!"


# ===========================
# Characters
# ===========================
def _keyboard():
    """Return the position (x, y) of each letter: every row is moved to the right."""
    rows = (("qwertyuiop", 0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75))
    return {c: np.array([x + shift, y]) for y, (keys, shift) in enumerate(rows)
            for x, c in enumerate(keys)}


def test_typos(lunar):
    """Each letter becomes the one of a key next to it, in the same case."""
    keys, text = _keyboard(), "The quick brown FOX jumps over 13 lazy dogs, ok?"
    for _ in range(30):
        out = CharTypos(1)(text)
        for a, b in zip(text, out, strict=True):
            if not a.isalpha():
                assert a == b
                continue
            assert a.isupper() == b.isupper() and a.lower() != b.lower()
            assert np.linalg.norm(keys[a.lower()] - keys[b.lower()]) < 1.7
    n, p = 4000, 0.2
    changed = sum(c != "g" for c in CharTypos(p)("g" * n)) / n
    assert abs(changed - p) <= 5 * np.sqrt(p * (1 - p) / n)
    assert CharTypos(1)("żółć 日本") == "żółć 日本"  # no such keys


def test_deleted_and_inserted_characters(lunar):
    n, p = 4000, 0.2
    limit = 5 * np.sqrt(p * (1 - p) / n)
    out = RandomCharDeleteInsert(p, 0)("G" * n)
    assert set(out) == {"G"} and abs(len(out) / n - (1 - p)) <= limit
    out = RandomCharDeleteInsert(0, p, alphabet="xy")("G" * n)
    assert out.count("G") == n and set(out) == {"G", "x", "y"}
    assert abs((len(out) - n) / n - p) <= limit
    assert RandomCharDeleteInsert(1, 1)("text") == ""
    out = RandomCharDeleteInsert(0, 1)("TEXT")
    assert out[::2] == "TEXT" and re.fullmatch("[a-z0-9]{4}", out[1::2])


def test_casing(lunar):
    assert RandomCasing(1)("Some TEXT, 1x") == "sOME text, 1X"
    n, p = 4000, 0.2
    changed = RandomCasing(p)("g" * n).count("G") / n
    assert abs(changed - p) <= 5 * np.sqrt(p * (1 - p) / n)


def test_punctuation_and_white_space(lunar):
    """A drawn space is removed or doubled, and punctuation comes only after letters."""
    transform, counts = PunctWhitespaceNoise(p_space=1, p_punct=0), Counter()
    for _ in range(50):
        gaps = re.fullmatch(r"a(\s*)b(\s*)c(\s*)d", transform("a b\nc\td")).groups()
        for gap, original in zip(gaps, " \n\t", strict=True):
            assert gap in ("", 2 * original)
            counts[len(gap)] += 1
    assert abs(counts[0] / 150 - 0.5) <= 5 * 0.5 / np.sqrt(150)
    out = PunctWhitespaceNoise(0, 1)("ab 1")
    assert re.fullmatch(r"a[!?.,;:]b[!?.,;:] 1", out)
    n, p = 4000, 0.2
    out = PunctWhitespaceNoise(p, 0)("a " * n)
    changed = sum(len(gap) != 1 for gap in out.split("a")[1:]) / n
    assert abs(changed - p) <= 5 * np.sqrt(p * (1 - p) / n)


@pytest.mark.parametrize("cls", [BackTranslation, Paraphrase])
def test_transforms_with_a_function(lunar, cls):
    assert cls(str.upper)("text") == "TEXT"
    assert cls()("text") == "text"
    with pytest.raises(RuntimeError, match=cls.__name__):
        cls(strict=True)("text")


# ===========================
# Token numbers
# ===========================
IDS = int64([101, *range(1, 99), 102])  # 98 tokens between two special ones
SPECIAL = [101, 102]


def test_token_dropout(lunar):
    p, n, changed = 0.3, 100, 0
    for _ in range(n):
        out = TokenDropoutIds(p, mask_id=-5, keep_ids=SPECIAL)(IDS)
        assert out[0] == 101 and out[-1] == 102
        np.testing.assert_array_equal(out[out != -5], IDS[out != -5])
        changed += np.sum(out == -5)
    total = 98 * n
    assert abs(changed / total - p) <= 5 * np.sqrt(p * (1 - p) / total)
    out = TokenDropoutIds(1, mask_id=7, keep_ids=SPECIAL)(IDS)
    np.testing.assert_array_equal(out, [101, *[7] * 98, 102])
    np.testing.assert_array_equal(TokenDropoutIds(1)(IDS), np.zeros(100))


@pytest.mark.parametrize("span", [(1, 1), (2, 5), (4, 4)])
@pytest.mark.parametrize("p", [0.001, 0.15, 0.5, 0.9, 1.0])
def test_span_masking_share(lunar, p, span):
    """Exactly round(p * n) of the n ordinary tokens are masked, and at least one."""
    transform = SpanMaskingIds(p, span, mask_id=-5, keep_ids=SPECIAL)
    for _ in range(10):
        out = transform(IDS)
        assert out[0] == 101 and out[-1] == 102
        np.testing.assert_array_equal(out[out != -5], IDS[out != -5])
        assert np.sum(out == -5) == max(1, round(p * 98))


def test_span_masking_counts_only_unmasked_tokens(lunar):
    """Tokens that are the mask already, e.g. padding, cannot be masked again."""
    ids = np.concatenate([IDS, np.full(60, 0)])
    for _ in range(10):
        out = SpanMaskingIds(0.5, mask_id=0, keep_ids=SPECIAL)(ids)
        assert np.sum(out[:100] == 0) == 49
        assert np.all(out[100:] == 0)
    np.testing.assert_array_equal(SpanMaskingIds(1, mask_id=0)(ids[100:]), ids[100:])


def test_spans(lunar):
    """Two spans of three tokens. Only spans that meet or reach the end look different."""
    lengths, starts = Counter(), set()
    for _ in range(500):
        masked = SpanMaskingIds(0.06, (3, 3), mask_id=-5)(IDS) == -5
        edges = np.flatnonzero(np.diff(np.concatenate([[0], masked, [0]])))
        lengths[tuple(edges[1::2] - edges[::2])] += 1
        starts.update(edges[::2].tolist())
        assert masked.sum() == 6
    assert lengths[(3, 3)] > 400
    assert starts >= set(range(98))
    longest = Counter()
    for _ in range(100):
        masked = SpanMaskingIds(0.05, (2, 5), mask_id=-5)(IDS) == -5
        edges = np.flatnonzero(np.diff(np.concatenate([[0], masked, [0]])))
        longest[int((edges[1::2] - edges[::2]).max())] += 1
    assert longest.keys() == {2, 3, 4, 5}
    assert longest[5] >= 10  # in 1 of 4 draws, and shorter spans rarely meet


@pytest.mark.parametrize("cls", [TokenDropoutIds, SpanMaskingIds])
def test_empty_and_special_tokens_only(device, cls):
    for ids in (int64([]), int64([101, 102, 102])):
        out = cls(1, keep_ids=SPECIAL)(backend.xp.asarray(ids))
        assert backend.device_of(out) == device and out.dtype == np.int64
        np.testing.assert_array_equal(host(out), ids)


class _Characters:
    """Tokenizer with one number for each character."""

    def encode(self, text, shift=0):
        return [ord(c) + shift for c in text]

    def decode(self, ids, shift=0):
        assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
        return "".join(chr(i - shift) for i in ids)


def test_text_transform_of_token_numbers(device):
    ids = backend.xp.asarray([ord(c) + 5 for c in "a dog"])
    transform = TextAugmentViaTokenizer(
        _Characters(), SynonymReplacement(1, SYNONYMS), {"shift": 5}, {"shift": 5}
    )
    out = transform(ids)
    assert backend.device_of(out) == device and out.dtype == np.int64
    np.testing.assert_array_equal(host(out), [ord(c) + 5 for c in "a hound"])


@pytest.mark.gpu
def test_token_numbers_stay_on_the_device_of_the_input(lunar, gpu):
    transform = TextAugmentViaTokenizer(_Characters(), str.upper)
    for activate, module, place in (
        (backend.use_gpu, np, "cpu"), (backend.use_cpu, gpu, "gpu"),
    ):
        activate()
        out = transform(module.asarray(_Characters().encode("dog")))
        assert backend.device_of(out) == place
        np.testing.assert_array_equal(host(out), _Characters().encode("DOG"))
