"""Token metrics with hand-counted n-grams and longest common subsequences."""

import math

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 5)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.xfail(strict=True, reason="K-585")
def test_perplexity(lunar, shape, masked):
    from lunarlearn.train.metrics import Perplexity

    rng = np.random.default_rng(42)
    logits = rng.normal(size=shape)
    targets = rng.integers(shape[-1], size=shape[:-1])
    keep = np.ones_like(targets, dtype=bool)
    if masked:
        keep[..., 1] = False
    loss = torch.nn.functional.cross_entropy(torch.from_numpy(logits[keep]), torch.from_numpy(targets[keep]))
    mask = lunar.Tensor(keep) if masked else None
    result = Perplexity(eps=1e-14)(lunar.Tensor(logits), lunar.Tensor(targets, dtype=int), mask=mask)
    assert result == pytest.approx(math.exp(loss.item()), rel=1e-10)


@pytest.fixture
def tokens(lunar, kind):
    vocab = {}

    def encode(sentence):
        words = sentence.split()
        if kind == "str":
            return words
        ids = [vocab.setdefault(word, len(vocab)) for word in words]
        if kind == "tensor":
            return lunar.Tensor(ids, dtype=int)
        return np.asarray(ids, dtype=int) if kind == "array" else ids

    return encode


@pytest.mark.parametrize("kind", [
    pytest.param("str", marks=pytest.mark.xfail(strict=True, reason="K-586")),
    "int", "array",
    pytest.param("tensor", marks=pytest.mark.xfail(strict=True, reason="K-586")),
])
def test_bleu(tokens):
    from lunarlearn.train.metrics import BLEU

    # Only two of three "a" tokens and one of two "a a" bigrams count.
    pred = tokens("a a a b")
    ref = tokens("a a b c d")
    expected = math.exp(1 - 5 / 4) * math.sqrt(3 / 4 * 2 / 3)
    assert BLEU(max_n=2)(pred, ref) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("kind", [
    pytest.param("str", marks=pytest.mark.xfail(strict=True, reason="K-586")),
    "int", "array",
    pytest.param("tensor", marks=pytest.mark.xfail(strict=True, reason="K-586")),
])
def test_corpus_bleu(tokens):
    from lunarlearn.train.metrics import CorpusBLEU

    pred = [tokens("the cat is cute"), tokens("hello world")]
    refs = [[tokens("the cat is very cute")], [tokens("hello beautiful world"), tokens("hi world")]]
    # Six unigrams, two of four bigrams and one of two trigrams match.
    expected = math.exp(1 - 7 / 6) * (1 * 0.5 * 0.5) ** (1 / 3)
    assert CorpusBLEU(max_n=3)(pred, refs) == pytest.approx(expected, rel=1e-10)


def test_bleu_smoothing(lunar):
    from lunarlearn.train.metrics import BLEU, CorpusBLEU

    # A missing match at order four for BLEU, no candidate 4-grams for CorpusBLEU.
    assert BLEU(eps=1e-4)([1, 2, 3, 4], [1, 2, 3, 5]) == pytest.approx((1e-4 / 4) ** 0.25)
    assert CorpusBLEU(eps=1e-4)([[1, 2, 3]], [[[1, 2, 3]]]) == pytest.approx(0.1)
    assert BLEU()([], [1]) == 0


def test_corpus_clipping(lunar):
    from lunarlearn.train.metrics import CorpusBLEU

    # Overlapping bigrams count twice in aaa. Take the max across refs, never the sum.
    result = CorpusBLEU(max_n=2)([[1] * 4], [[[1] * 3, [1] * 2]])
    assert result == pytest.approx(math.sqrt(3 / 4 * 2 / 3))


@pytest.mark.parametrize("kind", ["str", "int", "array", "tensor"])
@pytest.mark.parametrize("name", ["RougeL", "CorpusRougeL", "CorpusRougeLMultiRef"])
def test_rouge_l(tokens, name):
    from lunarlearn.train import metrics

    pred = [tokens("a b c d"), tokens("b a")]
    refs = [tokens("a x c y d"), tokens("a b")]
    # LCS lengths 3 (a c d) and 1 (order matters). F_beta = (1+b^2)L/(m+b^2 n).
    metric = getattr(metrics, name)(beta=2, eps=1e-14)
    first = 5 * 3 / (4 + 4 * 5)
    if name == "RougeL":
        result, expected = metric(pred[0], refs[0]), first
    elif name == "CorpusRougeL":
        result, expected = metric(pred, refs), (first + 0.5) / 2
    else:
        result = metric(pred, [[refs[0], tokens("z")], [refs[1], tokens("b a")]])
        expected = (first + 1) / 2
    assert result == pytest.approx(expected, rel=1e-10)
