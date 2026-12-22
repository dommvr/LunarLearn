"""Token metrics with hand-counted n-grams and longest common subsequences."""

import math

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 5)])
@pytest.mark.parametrize("masked", [False, True])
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
    pytest.param("str"),
    "int", "array",
    pytest.param("tensor"),
])
def test_bleu(tokens):
    from lunarlearn.train.metrics import BLEU

    # Only two of three "a" tokens and one of two "a a" bigrams count.
    pred = tokens("a a a b")
    ref = tokens("a a b c d")
    expected = math.exp(1 - 5 / 4) * math.sqrt(3 / 4 * 2 / 3)
    assert BLEU(max_n=2)(pred, ref) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("kind", [
    pytest.param("str"),
    "int", "array",
    pytest.param("tensor"),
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


def _ngram_counts(tokens, n):
    from collections import Counter

    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _reference_bleu(pred, ref, max_n, eps):
    # Papineni et al. (2002) with the docstring smoothing: eps replaces a zero precision.
    if not pred:
        return 0.0
    log_mean = 0.0
    for n in range(1, max_n + 1):
        counts, limits = _ngram_counts(pred, n), _ngram_counts(ref, n)
        total = sum(counts.values())
        clipped = sum(min(c, limits[g]) for g, c in counts.items())
        log_mean += math.log(clipped / total if clipped else eps) / max_n
    penalty = math.exp(1 - len(ref) / len(pred)) if len(pred) < len(ref) else 1.0
    return penalty * math.exp(log_mean)


def _reference_rouge_l(pred, ref, beta):
    # Lin (2004): F-measure of LCS recall and precision. LCS by memoized recursion.
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def lcs(i, j):
        if i == len(pred) or j == len(ref):
            return 0
        if pred[i] == ref[j]:
            return 1 + lcs(i + 1, j + 1)
        return max(lcs(i + 1, j), lcs(i, j + 1))

    length = lcs(0, 0) if pred and ref else 0
    if length == 0:
        return 0.0
    recall, precision = length / len(ref), length / len(pred)
    return (1 + beta**2) * recall * precision / (recall + beta**2 * precision)


# Review F4.6N-C: random sentences over small vocabularies, including sentences shorter than n.
def test_random_sentences(lunar):
    from lunarlearn.train.metrics import BLEU, RougeL

    rng = np.random.default_rng(5)
    for _ in range(100):
        vocab, max_n = rng.choice([3, 5, 10]), int(rng.integers(1, 5))
        pred = rng.integers(0, vocab, rng.integers(0, 9)).tolist()
        ref = rng.integers(0, vocab, rng.integers(1, 9)).tolist()
        words = ([f"w{t}" for t in pred], [f"w{t}" for t in ref])
        beta = float(rng.choice([0.5, 1.2, 2.0]))
        expected = _reference_bleu(pred, ref, max_n, 1e-12)
        assert BLEU(max_n=max_n, eps=1e-12)(*words) == pytest.approx(expected, rel=1e-9, abs=1e-15)
        expected = _reference_rouge_l(pred, ref, beta)
        assert RougeL(beta=beta, eps=1e-14)(*words) == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("long_first", [pytest.param(True), False])
def test_corpus_bleu_length_tie(lunar, long_first):
    from lunarlearn.train.metrics import CorpusBLEU

    pred = [1, 2, 3, 4]
    refs = [pred + [5], pred[:-1]]
    assert CorpusBLEU().compute([pred], [refs if long_first else refs[::-1]]) == pytest.approx(1)


def test_corpus_bleu_random_ties(lunar):
    from lunarlearn.train.metrics import CorpusBLEU

    rng = np.random.default_rng(628)
    for _ in range(50):
        preds, targets = [], []
        ref_length = 0
        for i in range(rng.integers(2, 6)):
            pred = rng.integers(5, size=rng.integers(5, 10)).tolist()
            gap = int(rng.integers(1, 3))
            longer = pred + [0] * gap
            if i == 0:
                # A longer untied reference can keep the corpus penalty active.
                refs = [pred + [1] * 4]
                ref_length += len(pred) + 4
            else:
                longer[-gap - 1] = 9
                refs = [longer, pred[:-gap]]
                rng.shuffle(refs)
                ref_length += len(pred) - gap
            preds.append(pred)
            targets.append(refs)

        length = sum(map(len, preds))
        penalty = math.exp(min(0, 1 - ref_length / length))
        product = 1.0
        for n in range(1, 5):
            hits = total = 0
            for pred, refs in zip(preds, targets, strict=True):
                counts = _ngram_counts(pred, n)
                limits = _ngram_counts(refs[0], n)
                for ref in refs[1:]:
                    limits |= _ngram_counts(ref, n)
                hits += sum((counts & limits).values())
                total += sum(counts.values())
            product *= hits / total
        assert CorpusBLEU().compute(preds, targets) == pytest.approx(penalty * product ** 0.25)


def _check_batches(metric, preds, targets, cuts, expected, mask=None):
    parts = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    assert metric.value() == 0.0
    for order in (parts, parts[::-1]):
        for part in order:
            kwargs = {} if mask is None else {"mask": mask[part]}
            metric.update(preds[part], targets[part], **kwargs)
        assert type(metric.value()) is float
        assert metric.value() == pytest.approx(expected, rel=1e-10)
        metric.reset()
        assert metric.value() == 0.0
    kwargs = {} if mask is None else {"mask": mask}
    assert metric.compute(preds, targets, **kwargs) == pytest.approx(expected, rel=1e-10)
    assert metric.value() == 0.0


def _corpus_score(preds, targets):
    pairs = list(zip(preds, targets, strict=True))
    length = sum(map(len, preds))
    closest = sum(min(map(len, refs), key=lambda r: (abs(r - len(p)), r)) for p, refs in pairs)
    product = 1.0
    for n in (1, 2, 3):
        hits = total = 0
        for p, (a, b) in pairs:
            counts = _ngram_counts(p, n)
            limits = _ngram_counts(a, n) | _ngram_counts(b, n)
            hits += (counts & limits).total()
            total += counts.total()
        product *= hits / total
    return math.exp(min(0, 1 - closest / length)) * product ** (1 / 3)


@pytest.mark.parametrize("name", ["CorpusBLEU", "CorpusRougeL", "CorpusRougeLMultiRef"])
@pytest.mark.xfail(strict=True, reason="K-629")
def test_corpus_batches(lunar, name):
    from lunarlearn.train import metrics

    rng = np.random.default_rng(629)
    for i in range(24):
        cuts = [0, 1, 6, 9, 11][:3 + i % 3]
        preds = [rng.integers(5, size=rng.integers(4, 9)).tolist() for _ in range(cuts[-1])]
        refs = [[p[:3] + rng.integers(5, size=rng.integers(1, 10)).tolist(),
                 rng.integers(5, size=rng.integers(4, 11)).tolist()] for p in preds]
        if name == "CorpusBLEU":
            metric = metrics.CorpusBLEU(max_n=3)
            expected = _corpus_score(preds, refs)
        else:
            metric = getattr(metrics, name)(beta=2)
            if name == "CorpusRougeL":
                refs = [r[:1] for r in refs]
            expected = np.mean([max(_reference_rouge_l(p, r, 2) for r in group)
                                for p, group in zip(preds, refs, strict=True)])
            if name == "CorpusRougeL":
                refs = [r[0] for r in refs]
        _check_batches(metric, preds, refs, cuts, expected)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("tail", [(5,), (3, 5)])
@pytest.mark.xfail(strict=True, reason="K-629")
def test_perplexity_batches(lunar, tail, masked):
    from lunarlearn.train.metrics import Perplexity

    rng = np.random.default_rng(630)
    for i in range(24):
        cuts = [0, 1, 6, 9, 11][:3 + i % 3]
        logits = rng.normal(size=(cuts[-1], *tail))
        labels = rng.integers(5, size=logits.shape[:-1])
        x = torch.from_numpy(logits.reshape(-1, 5))
        y = torch.from_numpy(labels.ravel())
        mask = None
        if masked:
            weights = rng.random(labels.shape)
            weights[0] = 0
            losses = torch.nn.functional.cross_entropy(x, y, reduction="none")
            mean = (losses @ torch.from_numpy(weights.ravel())) / weights.sum()
            mask = lunar.Tensor(weights)
        else:
            mean = torch.nn.functional.cross_entropy(x, y, reduction="sum") / y.numel()
        _check_batches(Perplexity(), lunar.Tensor(logits), lunar.Tensor(labels, dtype=int),
                       cuts, math.exp(mean.item()), mask)


def test_zero_token_weight(lunar):
    from lunarlearn.train.metrics import Perplexity

    metric = Perplexity()
    x, y = lunar.Tensor([[1., 2.]]), lunar.Tensor([0], dtype=int)
    metric.update(x, y, mask=lunar.Tensor([0.]))
    assert metric.value() == metric.compute(x, y, mask=lunar.Tensor([0.])) == 1.0


@pytest.mark.xfail(strict=True, reason="K-629")
def test_bleu_k629(lunar):
    from lunarlearn.train.metrics import CorpusBLEU

    _check_batches(CorpusBLEU(max_n=1), [[1, 2]] * 4, [[[1, 2]]] + [[[1, 3]]] * 3, [0, 1, 4], 5 / 8)


@pytest.mark.xfail(strict=True, reason="K-629")
def test_perplexity_k629(lunar):
    from lunarlearn.train.metrics import Perplexity

    x = lunar.Tensor([[0., 0.]] * 2 + [[0., 2.]] * 3)
    expected = (2**2 * (1 + math.exp(2))**3)**0.2
    _check_batches(Perplexity(), x, lunar.Tensor([0] * 5, dtype=int), [0, 2, 5], expected)


@pytest.mark.parametrize("name", ["BLEU", "RougeL"])
def test_sentence_updates(lunar, name):
    from lunarlearn.train import metrics

    metric = getattr(metrics, name)()
    pairs = [("abcd", "abcd"), ("abc", "cab"), ("d", "de")]
    for pair in pairs:
        metric.update(*pair)
    assert metric.value() == pytest.approx(np.mean([metric.compute(*pair) for pair in pairs]))
