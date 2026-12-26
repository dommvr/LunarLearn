"""Verify errors, printed output, saving and loading of both tokenizers."""

import json

import pytest

from lunarlearn.tokenizer import BPETokenizer, UnigramTokenizer, get_regex


KINDS = ("bytes", "characters", "unigram")
PATTERNS = {"none": None, "re": get_regex("wordpunct"), "regex": get_regex("gpt2")}
CORPUS = ["the cat sat on the mat", "the old rat ran, and the cat sat"]


def _make(kind, **kwargs):
    if kind == "unigram":
        return UnigramTokenizer(vocab_size=60, **kwargs)
    return BPETokenizer(kind, vocab_size=290 if kind == "bytes" else 40, **kwargs)


def _train(tokenizer):
    corpus = CORPUS if isinstance(tokenizer, UnigramTokenizer) else " ".join(CORPUS)
    tokenizer.train(corpus)
    return tokenizer


def _write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return path


# =============================================================================
# Errors
# =============================================================================
@pytest.mark.parametrize("kind", ["chars", "", None])
def test_unknown_bpe_type_is_rejected(kind):
    with pytest.raises(ValueError, match="'bytes' or 'characters'") as error:
        BPETokenizer(kind)
    assert repr(kind) in str(error.value)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("specials", [True, False])
@pytest.mark.parametrize("text", ["cat", ""])
def test_encode_before_training_is_an_error(kind, specials, text):
    tokenizer = _make(kind, add_special_tokens=specials)

    with pytest.raises(RuntimeError, match=r"train.*load"):
        tokenizer.encode(text)
    with pytest.raises(RuntimeError, match=r"train.*load"):
        tokenizer.encode_batch([text])


@pytest.mark.parametrize("kind", KINDS)
def test_encode_works_after_load(kind, tmp_path):
    trained = _train(_make(kind))
    trained.save(tmp_path / "model.json")
    restored = _make(kind)
    restored.load(tmp_path / "model.json")

    assert restored.encode("the cat") == trained.encode("the cat")


@pytest.mark.parametrize("specials", [True, False])
def test_training_on_empty_text_counts_as_training(specials):
    tokenizer = BPETokenizer("characters", add_special_tokens=specials)
    tokenizer.train("")

    assert tokenizer.encode("") == []


@pytest.mark.parametrize("kind", ["characters", "unigram"])
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("text", ["x", "the xat", "the cat x"])
def test_unknown_character_without_special_tokens_is_an_error(kind, pattern, text):
    tokenizer = _train(
        _make(kind, add_special_tokens=False, regex_pattern=PATTERNS[pattern])
    )

    with pytest.raises(ValueError, match="'x'.*add_special_tokens=True"):
        tokenizer.encode(text)


@pytest.mark.xfail(strict=True, reason="K-783")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("engine", ["re", "regex"])
@pytest.mark.parametrize("pattern", [r"(\w)+|\s+", r"(\w+)|(\s+)"])
def test_pattern_with_capturing_groups_keeps_whole_matches(kind, engine, pattern):
    """findall() would return the groups: only the last letter, or tuples."""
    tokenizer = _make(kind, regex_pattern=(engine, pattern))
    tokenizer.train(["ab cd"] if kind == "unigram" else "ab cd")

    # The second text needs the single letters, not whole words from the training text.
    for text in ("ab cd", "ba dc"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


# =============================================================================
# Printed output
# =============================================================================
@pytest.mark.parametrize("kind", ["bytes", "characters"])
@pytest.mark.parametrize("mode", ["naive", "heap"])
def test_bpe_training_prints_nothing(kind, mode, capsys):
    _make(kind).train(CORPUS[0], mode=mode)

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_unigram_training_prints_nothing_by_default(capsys):
    _make("unigram").train(CORPUS)

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_unigram_verbose_training_prints_each_iteration(capsys):
    _make("unigram").train(CORPUS, max_iters=2, verbose=True)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert all("log-likelihood" in line and "vocab" in line for line in lines)


# =============================================================================
# Saving and loading
# =============================================================================
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("specials", [True, False])
@pytest.mark.parametrize("lowercase", [True, False])
def test_save_and_load_keep_encode_and_decode(kind, pattern, specials, lowercase, tmp_path):
    options = {
        "regex_pattern": PATTERNS[pattern],
        "add_special_tokens": specials,
        "lowercase": lowercase,
    }
    trained = _train(_make(kind, **options))
    trained.save(tmp_path / "model.json")
    # The settings of the new object differ, so they must come from the file.
    restored = _make(kind, add_special_tokens=not specials, lowercase=not lowercase)
    restored.load(tmp_path / "model.json")

    texts = [*CORPUS, ""]
    if specials:
        texts += ["The CAT", "the xat ż", "the matron, drat"]
    for text in texts:
        ids = trained.encode(text, add_bos=True, add_eos=True)
        assert restored.encode(text, add_bos=True, add_eos=True) == ids
        assert restored.decode(ids) == trained.decode(ids)


@pytest.mark.xfail(strict=True, reason="K-784")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("specials", [True, False])
def test_save_before_training_is_an_error(kind, specials, tmp_path):
    path = tmp_path / "model.json"
    _train(_make(kind)).save(path)
    before = path.read_bytes()

    for target in (path, tmp_path / "new.json"):
        with pytest.raises(RuntimeError, match=r"train.*load"):
            _make(kind, add_special_tokens=specials).save(target)

    # The error comes before the file is opened, so the earlier model survives.
    assert path.read_bytes() == before
    assert not (tmp_path / "new.json").exists()


@pytest.mark.parametrize("kind", ["bytes", "characters"])
def test_bpe_trained_on_empty_text_can_be_saved(kind, tmp_path):
    trained = _make(kind)
    trained.train("")
    trained.save(tmp_path / "model.json")
    restored = _make(kind)
    restored.load(tmp_path / "model.json")

    assert restored.encode("ab", add_eos=True) == trained.encode("ab", add_eos=True)


@pytest.mark.parametrize("pattern", ["re", "regex"])
def test_loaded_characters_model_encodes_unseen_words(pattern, tmp_path):
    options = {"regex_pattern": PATTERNS[pattern], "add_special_tokens": False}
    trained = _train(_make("characters", **options))
    trained.save(tmp_path / "model.json")
    restored = _make("characters")
    restored.load(tmp_path / "model.json")

    ids = restored.encode("the matron, drat")

    assert ids == trained.encode("the matron, drat")
    assert restored.decode(ids) == "the matron, drat"


def test_old_bpe_bytes_file_loads_and_merges_inside_chunks(tmp_path):
    # Before F6.2 a merge could cross chunks: "ab" + " " and "ab " + "ab".
    symbols = {i: bytes([i]).decode("latin1") for i in range(256)}
    symbols |= {260: "ab", 261: "ab ", 262: "ab ab"}
    old = {
        "type": "bytes",
        "vocab_size": 263,
        "lowercase": True,
        "regex": get_regex("wordpunct")[1],
        "merges": [[97, 98, 260], [260, 32, 261], [261, 260, 262]],
        "id2sym": {str(i): symbol for i, symbol in symbols.items()},
        "special_tokens": [["<pad>", 256], ["<unk>", 257], ["<bos>", 258], ["<eos>", 259]],
    }
    tokenizer = BPETokenizer()
    tokenizer.load(_write(tmp_path / "old.json", old))

    # Stored IDs keep their meaning. New text uses only the merges inside a chunk.
    assert tokenizer.decode([262]) == "ab ab"
    assert tokenizer.encode("ab ab") == [260, 32, 260]


@pytest.mark.parametrize("pattern", ["wordpunct", "gpt2"])
def test_old_bpe_characters_file_loads(pattern, tmp_path):
    # Before F6.2 the first symbols of a model with a pattern were whole chunks.
    old = {
        "type": "characters",
        "vocab_size": 8,
        "lowercase": True,
        "regex": get_regex(pattern)[1],
        "regex_engine": get_regex(pattern)[0],
        "add_special_tokens": True,
        "merges": [[4, 5, 7]],
        "id2sym": {"4": "the", "5": " ", "6": "cat", "7": "the "},
        "special_tokens": [["<pad>", 0], ["<unk>", 1], ["<bos>", 2], ["<eos>", 3]],
    }
    tokenizer = BPETokenizer()
    tokenizer.load(_write(tmp_path / "old.json", old))

    assert tokenizer.decode([2, 7, 6, 3]) == "the cat"
    assert tokenizer.decode(tokenizer.encode(" ")) == " "


@pytest.mark.parametrize("pattern", [None, "wordpunct", "gpt2"])
def test_old_unigram_file_loads(pattern, tmp_path):
    old = {
        "vocab_size": 8,
        "max_len": 4,
        "regex_pattern": None if pattern is None else get_regex(pattern)[1],
        "lowercase": True,
        "add_special_tokens": True,
        "id2sym": ["▁", "a", "l", "▁ala", "<pad>", "<unk>", "<bos>", "<eos>"],
        "probs": [0.1, 0.1, 0.1, 0.7, 1e-12, 1e-12, 1e-12, 1e-12],
    }
    tokenizer = UnigramTokenizer()
    tokenizer.load(_write(tmp_path / "old.json", old))

    # P(▁ala) = 0.7 is far above 0.1 ** 4 for the four single characters.
    assert tokenizer.encode("ala ALA") == [3, 3]
    assert tokenizer.decode([3, 3]) == "ala ala"
