"""Verify that BPE with a regex pattern merges only inside the matched chunks."""

import random
from collections import Counter

import pytest

from lunarlearn.tokenizer import BPETokenizer, compile_pattern, get_regex


TYPES = ("bytes", "characters")
MODES = ("naive", "heap")
PATTERNS = (None, "wordpunct", "gpt2")


WORDS = "low lower lowest new newer wide wider banana bandana aaaa aaa żółw don't".split()


def _text(seed, words=200):
    rng = random.Random(seed)
    weights = [1 / (i + 1) for i in range(len(WORDS))]
    separators = rng.choices((" ", ", ", ". ", "  ", "\n"), (12, 2, 2, 1, 1), k=words)
    chosen = rng.choices(WORDS, weights, k=words)
    return "".join(w + s for w, s in zip(chosen, separators, strict=True))


# =============================================================================
# Reference: a plain BPE loop over a list of chunks.
# A symbol is a leaf (one byte or one character) or a pair of symbols, so two symbols
# are equal only if they were built by the same merges.
# =============================================================================
def _chunks(text, pattern, kind):
    if pattern is None:
        pieces = [text]
    else:
        pieces = compile_pattern(get_regex(pattern)).findall(text)
    if kind == "bytes":
        return [[bytes([b]) for b in piece.encode("utf-8")] for piece in pieces]
    return [list(piece) for piece in pieces]


def _count_pairs(chunks):
    return Counter(p for c in chunks for p in zip(c, c[1:], strict=False))


def _merge(chunk, pair):
    out = []
    for symbol in chunk:
        out.append(symbol)
        # Left to right: a symbol that is already part of a merge is not reused.
        if tuple(out[-2:]) == pair and len(out) >= 2:
            out[-2:] = [pair]
    return out


def _reference_merges(chunks, limit):
    """Merge the most frequent pair until the limit or the first tie."""
    merges = []
    while len(merges) < limit:
        top = _count_pairs(chunks).most_common(2)
        if not top or (len(top) == 2 and top[0][1] == top[1][1]):
            break
        merges.append(top[0][0])
        chunks = [_merge(chunk, top[0][0]) for chunk in chunks]
    return merges


def _reference_encode(chunks, merges):
    out = []
    for chunk in chunks:
        while True:
            present = _count_pairs([chunk])
            pair = next((p for p in merges if p in present), None)
            if pair is None:
                break
            chunk = _merge(chunk, pair)
        out.extend(chunk)
    return out


def _symbols(tokenizer):
    """Map every token ID to the symbol of the reference loop."""
    symbols = dict(tokenizer.id2sym)
    for (left, right), merged in tokenizer.merges.items():
        symbols[merged] = (symbols[left], symbols[right])
    return symbols


def _merged_pairs(tokenizer):
    symbols = _symbols(tokenizer)
    return [symbols[merged] for merged in tokenizer.merges.values()]


def _base_size(kind, text, specials=0):
    return (256 if kind == "bytes" else len(set(text))) + specials


def _train(kind, pattern, mode, text, merges, **kwargs):
    tokenizer = BPETokenizer(
        kind,
        vocab_size=_base_size(kind, text) + merges,
        regex_pattern=None if pattern is None else get_regex(pattern),
        lowercase=False,
        add_special_tokens=False,
        **kwargs,
    )
    tokenizer.train(text, mode=mode)
    return tokenizer


# =============================================================================
# Training
# =============================================================================
# Random text whose first ten merges have a single best pair for every pattern.
TIE_FREE = "".join(random.Random(3257).choices("abcde .", (9, 7, 5, 3, 2, 4, 1), k=400))


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("mode", MODES)
def test_merges_match_reference_without_ties(kind, pattern, mode):
    expected = _reference_merges(_chunks(TIE_FREE, pattern, kind), limit=30)
    assert len(expected) >= 10

    tokenizer = _train(kind, pattern, mode, TIE_FREE, merges=len(expected))

    assert _merged_pairs(tokenizer) == expected


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("threshold", [None, 6])
def test_every_merge_takes_a_most_frequent_pair(kind, pattern, mode, threshold):
    text = _text(seed=3)
    tokenizer = _train(kind, pattern, mode, text, merges=60, freq_threshold=threshold)

    # Replay the learned merges. Any of the tied pairs is a valid choice.
    chunks = _chunks(text, pattern, kind)
    for pair in _merged_pairs(tokenizer):
        counts = _count_pairs(chunks)
        assert counts[pair] == max(counts.values())
        assert threshold is None or counts[pair] >= threshold
        chunks = [_merge(chunk, pair) for chunk in chunks]

    # Training stops early only when no pair is left or all of them are too rare.
    if len(tokenizer.merges) < 60:
        assert max(_count_pairs(chunks).values(), default=0) < (threshold or 1)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("mode", MODES)
def test_training_ends_when_every_chunk_is_one_symbol(kind, mode):
    tokenizer = _train(kind, "wordpunct", mode, "ab ab abc", merges=100)

    assert [tokenizer.decode([i]) for i in tokenizer.merges.values()] == ["ab", "abc"]


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", ["wordpunct", "gpt2"])
@pytest.mark.parametrize("mode", MODES)
def test_no_symbol_crosses_a_chunk_boundary(kind, pattern, mode):
    text = _text(seed=4)
    tokenizer = _train(kind, pattern, mode, text, merges=1000)
    pieces = set(compile_pattern(get_regex(pattern)).findall(text))
    if kind == "bytes":
        pieces = {piece.encode("utf-8") for piece in pieces}

    assert tokenizer.merges
    for merged in tokenizer.merges.values():
        symbol = tokenizer.id2sym[merged]
        assert any(symbol in piece for piece in pieces), symbol


# =============================================================================
# Encoding
# =============================================================================
@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("mode", MODES)
def test_encode_matches_reference(kind, pattern, mode):
    tokenizer = _train(kind, pattern, mode, _text(seed=5), merges=60)
    symbols, merges = _symbols(tokenizer), _merged_pairs(tokenizer)

    for text in (_text(seed=6, words=60), "aaaaa", "lowlow", " ", ""):
        ids = tokenizer.encode(text)
        expected = _reference_encode(_chunks(text, pattern, kind), merges)
        assert [symbols[i] for i in ids] == expected
        assert tokenizer.decode(ids) == text


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("seed", range(6))
def test_encode_of_repeated_symbols_matches_reference(kind, pattern, seed):
    """Few symbols give overlapping pairs, where the first occurrence from the left wins."""
    rng = random.Random(seed)
    letters = "ab" if seed % 2 else "aab "
    tokenizer = _train(kind, pattern, "heap", "".join(rng.choices(letters, k=300)), merges=25)
    symbols, merges = _symbols(tokenizer), _merged_pairs(tokenizer)

    for text in ["a", "aa", "a" * 37, *("".join(rng.choices(letters, k=k)) for k in (2, 5, 60, 150))]:
        expected = _reference_encode(_chunks(text, pattern, kind), merges)
        assert [symbols[i] for i in tokenizer.encode(text)] == expected


def test_unknown_characters_are_not_merged():
    tokenizer = _train("characters", None, "heap", "abab abab", merges=3)
    tokenizer.add_special_tokens = True
    tokenizer.special_tokens["<unk>"] = 99

    known = tokenizer.encode("abab")
    assert tokenizer.encode("xababxxabab") == [99, *known, 99, 99, *known]


@pytest.mark.parametrize("kind", TYPES)
def test_encode_does_not_merge_across_chunks(kind):
    # The model without a pattern learns "b a". The pattern then separates the letters.
    tokenizer = _train(kind, None, "naive", "b a" * 20, merges=2)
    assert "b a" in tokenizer.decode_batch([[i] for i in tokenizer.merges.values()])
    tokenizer.regex = compile_pattern(get_regex("wordpunct"))

    ids = tokenizer.encode("b a")

    assert [tokenizer.decode([i]) for i in ids] == ["b", " ", "a"]


@pytest.mark.parametrize("specials", [True, False])
@pytest.mark.parametrize("pattern", ["wordpunct", "gpt2"])
@pytest.mark.parametrize("mode", MODES)
def test_unseen_word_of_known_characters_round_trips(specials, pattern, mode):
    text = "the cat sat on the old gate"
    tokenizer = BPETokenizer(
        "characters",
        vocab_size=_base_size("characters", text, 4 * specials) + 5,
        regex_pattern=get_regex(pattern),
        add_special_tokens=specials,
    )
    tokenizer.train(text, mode=mode)

    ids = tokenizer.encode("the dog sat")

    assert not set(ids) & set(tokenizer.special_tokens.values())
    assert tokenizer.decode(ids) == "the dog sat"


# =============================================================================
# Order of equally frequent pairs and of the first symbols
# =============================================================================
@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize(
    "mode, expected",
    [
        # Each pair occurs twice. "naive" takes the one that appears first in the text.
        ("naive", ["dc", "ba", "fe"]),
        # "heap" takes the smallest IDs. They follow the byte values and, for equally
        # frequent characters, the alphabet, so "b" comes before "d" and "f".
        ("heap", ["ba", "dc", "fe"]),
    ],
)
def test_tied_pairs_follow_the_documented_order(kind, pattern, mode, expected):
    # Single spaces make pairs such as "c " that occur only once.
    tokenizer = _train(kind, pattern, mode, "dc ba fe\ndc\tba\nfe", merges=3)

    assert tokenizer.decode_batch([[i] for i in tokenizer.merges.values()]) == expected


@pytest.mark.parametrize("pattern", PATTERNS)
def test_first_character_ids_follow_the_frequency_in_the_text(pattern):
    # "b" is in more distinct words, but "a" occurs more often in the text.
    text = "a a a a a a a b bc bd"
    tokenizer = _train("characters", pattern, "naive", text, merges=0)

    # Counts: 9 spaces, 7 a, 3 b, 1 c and 1 d. A tie follows the alphabet.
    assert [tokenizer.id2sym[i] for i in range(5)] == [" ", "a", "b", "c", "d"]
