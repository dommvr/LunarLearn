"""Verify that BPE keeps encoded chunks between calls without changing any ID."""

import random

import pytest

from lunarlearn.tokenizer import BPETokenizer, bpe, get_regex


TRAIN = "the cat sat on the mat. The Cat and the hat, then that bat! " * 3
OTHER = "then a hen that ate the tan ant chatted; oath, heat, tea " * 3
ALPHABET = "abcdehmnopstTC ,.!;"


def _tokenizer(kind="bytes", text=TRAIN, pattern="gpt2", merges=25, **kwargs):
    base = 256 if kind == "bytes" else len(set(text))
    tokenizer = BPETokenizer(kind, vocab_size=base + 4 + merges, lowercase=kwargs.pop("lowercase", False),
                             regex_pattern=None if pattern is None else get_regex(pattern), **kwargs)
    tokenizer.train(text, mode="heap")
    return tokenizer


def _texts(seed=1, count=40):
    """Return short texts that share words with each other and with both training texts."""
    rng = random.Random(seed)
    words = (TRAIN + OTHER).split() + ["xyz", "żółw", "aaaa"]
    return ["", " ", *(" ".join(rng.choices(words, k=rng.randint(1, 12))) for _ in range(count))]


def _without_cache(tokenizer, text):
    """Encode every chunk anew."""
    return [i for chunk in tokenizer._normalize_text(text) for i in tokenizer._encode_chunk(chunk)]


@pytest.fixture
def encoded_chunks(monkeypatch):
    """Record every chunk whose merges are replayed."""
    chunks = []

    def encode_chunk(self, chunk, call=BPETokenizer._encode_chunk):
        chunks.append(chunk)
        return call(self, chunk)

    monkeypatch.setattr(BPETokenizer, "_encode_chunk", encode_chunk)
    return chunks


@pytest.mark.parametrize("kind", ["bytes", "characters"])
@pytest.mark.parametrize("pattern", [None, "wordpunct", "gpt2"])
@pytest.mark.parametrize("lowercase", [False, True])
def test_many_texts_match_uncached_encoding(kind, pattern, lowercase):
    tokenizer = _tokenizer(kind, pattern=pattern, lowercase=lowercase)
    texts = _texts()
    expected = [_without_cache(tokenizer, text) for text in texts]
    if kind == "characters":
        assert any(tokenizer.special_tokens["<unk>"] in ids for ids in expected)

    # The second round reads chunks that the first one stored.
    for _ in range(2):
        assert [tokenizer.encode(text) for text in texts] == expected
        assert tokenizer.encode_batch(texts) == expected


def test_later_calls_reuse_chunks(encoded_chunks):
    tokenizer = _tokenizer()
    tokenizer.encode("the cat sat")
    assert encoded_chunks == ["the", " cat", " sat"]
    tokenizer.encode("the mat sat")
    tokenizer.encode_batch(["the cat", "the hat"])
    assert encoded_chunks == ["the", " cat", " sat", " mat", " hat"]


@pytest.mark.parametrize("lowercase", [False, True])
def test_letter_case(lowercase):
    tokenizer = _tokenizer(lowercase=lowercase)
    upper, lower = tokenizer.encode("The Cat"), tokenizer.encode("the cat")
    assert tokenizer.decode(upper) == ("the cat" if lowercase else "The Cat")
    assert tokenizer.decode(lower) == "the cat"
    assert (upper == lower) == lowercase

    # The setting applies to the next call, also for chunks that are already stored.
    tokenizer.lowercase = not lowercase
    assert tokenizer.decode(tokenizer.encode("The Cat")) == ("The Cat" if lowercase else "the cat")


@pytest.mark.parametrize("kind", ["bytes", "characters"])
def test_bos_and_eos_are_not_stored(kind):
    tokenizer = _tokenizer(kind)
    bos, eos = tokenizer.special_tokens["<bos>"], tokenizer.special_tokens["<eos>"]
    # One chunk, so a stored value that encode returned or extended would show here.
    plain = _without_cache(tokenizer, "that")
    for _ in range(2):
        assert tokenizer.encode("that", add_bos=True, add_eos=True) == [bos, *plain, eos]
        assert tokenizer.encode_batch(["that"], add_eos=True) == [[*plain, eos]]
        tokenizer.encode("that").append(-1)
        assert tokenizer.encode("that") == plain


@pytest.mark.parametrize("kind", ["bytes", "characters"])
@pytest.mark.parametrize("mode", ["naive", "heap"])
def test_train_forgets_chunks(kind, mode):
    tokenizer, fresh = _tokenizer(kind), _tokenizer(kind)
    texts = _texts()
    before = tokenizer.encode_batch(texts)

    for model in (tokenizer, fresh):
        model.train(OTHER, mode=mode)

    # The fresh model has never encoded anything before this training.
    expected = [_without_cache(fresh, text) for text in texts]
    assert expected != before
    assert [tokenizer.encode(text) for text in texts] == expected


@pytest.mark.parametrize("kind", ["bytes", "characters"])
def test_load_forgets_chunks(kind, tmp_path):
    tokenizer, other = _tokenizer(kind), _tokenizer(kind, OTHER)
    texts = _texts()
    before = tokenizer.encode_batch(texts)
    expected = [_without_cache(other, text) for text in texts]
    assert expected != before
    other.save(tmp_path / "other.json")

    # A failed load keeps the model and its IDs.
    with pytest.raises(FileNotFoundError):
        tokenizer.load(tmp_path / "missing.json")
    assert tokenizer.encode_batch(texts) == before
    assert [_without_cache(tokenizer, text) for text in texts] == before

    tokenizer.load(tmp_path / "other.json")
    assert [tokenizer.encode(text) for text in texts] == expected


@pytest.mark.parametrize("limit", [0, 5])
def test_full_cache_stops_growing(monkeypatch, encoded_chunks, limit):
    monkeypatch.setattr(bpe, "_CACHED_CHUNKS", limit)
    tokenizer = _tokenizer()
    texts = _texts()
    expected = [_without_cache(tokenizer, text) for text in texts]
    for _ in range(2):
        assert [tokenizer.encode(text) for text in texts] == expected
        assert len(tokenizer._chunk_cache) == limit

    # Inside one call every distinct chunk is still encoded at most once.
    encoded_chunks.clear()
    tokenizer.encode("moth moth moth moth")
    assert encoded_chunks == ["moth", " moth"]


def test_long_chunks_are_not_kept(encoded_chunks):
    # Without a pattern each text is one chunk, and keeping whole texts would fill the memory.
    tokenizer = _tokenizer(pattern=None)
    size = bpe._CACHED_CHUNK_CHARS
    rng = random.Random(2)
    short, long = ("".join(rng.choices(ALPHABET, k=k)) for k in (size, size + 1))
    for text in (short, long):
        for _ in range(2):
            assert tokenizer.decode(tokenizer.encode(text)) == text
    assert encoded_chunks == [short, long, long]
    assert set(tokenizer._chunk_cache) == {short}


def test_save_ignores_encoded_texts(tmp_path):
    tokenizer = _tokenizer()
    tokenizer.save(tmp_path / "before.json")
    tokenizer.encode_batch(_texts())
    tokenizer.save(tmp_path / "after.json")
    assert (tmp_path / "after.json").read_bytes() == (tmp_path / "before.json").read_bytes()
