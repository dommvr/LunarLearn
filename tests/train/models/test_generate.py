"""Decoding by GPT-2, LLaMA and T5 against a loop of full forward passes."""

from functools import partial
from types import GeneratorType

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic import make_copy_task
from lunarlearn.nn.layers import Embedding
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train import Trainer
from lunarlearn.train.models import nlp
from lunarlearn.train.models.nlp import t5
from tests.train.models.zoo_checks import predict

V, MAX_LEN = 17, 24
_SIZES = dict(vocab_size=V, d_model=8, max_len=MAX_LEN, keep_prob=0.5)
_BUILD = {
    "gpt2": partial(nlp.GPT2, n_heads=2, n_layers=2, **_SIZES),
    "llama": partial(nlp.LLaMA, n_heads=4, n_kv_heads=2, n_layers=2, ff_dim=13, **_SIZES),
    "t5": partial(nlp.T5, n_heads=2, n_enc_layers=1, n_dec_layers=2, ff_dim=13, **_SIZES),
}
_PROMPT = [[3, 5, 1, 9], [4, 1, 1, 2], [7, 12, 6, 16]]


def _ids(values):
    return Tensor(np.asarray(values), dtype=backend.xp.int64)


def _model(kind, **kwargs):
    model = _BUILD[kind](**kwargs)
    predict(model, _ids(_PROMPT))
    # A new model with a shared output matrix repeats its last token. These weights
    # give sequences that depend on the whole prefix, and token vectors of equal
    # length keep one of them from winning everywhere.
    rng = np.random.default_rng(3)
    for p in model.parameters():
        if min(p.shape) > 1:
            embedding = p.shape in ((V, 8), (MAX_LEN, 8))
            p.data[...] = rng.normal(size=p.shape, scale=1 if embedding or kind == "llama" else 0.3)
        if p.shape == (V, 8):
            p.data *= 3 / np.linalg.norm(p.data, axis=1, keepdims=True)
    model.train()
    return model


def _scores(model, prompt, tokens, pad=None):
    """Return host logits of the last position from one full forward pass."""
    model.eval()
    args = (_ids(prompt), _ids(tokens)) if isinstance(model, nlp.T5) else (_ids(tokens),)
    with backend.no_grad():
        out = model(*args, pad_idx=pad).numpy()[:, -1]
    model.train()
    return out


def _start(model, prompt, start=0):
    return np.full((len(prompt), 1), start) if isinstance(model, nlp.T5) else np.array(prompt)


def _greedy(model, prompt, steps, *, pad=None, eos=None, start=0):
    """Reference without a cache: finished rows continue with pad, or with eos."""
    tokens = _start(model, prompt, start)
    done = np.zeros(len(tokens), dtype=bool)
    for _ in range(steps):
        new = _scores(model, prompt, tokens, pad).argmax(-1)
        if eos is not None:
            new[done] = eos if pad is None else pad
            done |= new == eos
        tokens = np.concatenate([tokens, new[:, None]], axis=1)
        if done.all():
            break
    return tokens


@pytest.fixture
def calls(monkeypatch):
    """Record the length, mode and autograd state of every token lookup."""
    record = []
    forward = Embedding.forward

    def spy(self, x):
        record.append((x.shape[1], self.training, backend.is_grad_enabled()))
        return forward(self, x)

    monkeypatch.setattr(Embedding, "forward", spy)
    return record


# ------------------------------------------------------------------
# Tokens
# ------------------------------------------------------------------

@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("cached", [True, False])
def test_greedy(lunar, calls, kind, cached):
    model = _model(kind)
    expected = _greedy(model, _PROMPT, 7)
    assert len(np.unique(expected[:, -7:])) > 5
    calls.clear()
    out = model.generate(_ids(_PROMPT), max_new_tokens=7, use_cache=cached)
    assert isinstance(out, Tensor) and out.data.dtype == np.int64 and not out.requires_grad
    np.testing.assert_array_equal(out.data, expected)
    # Dropout must stay off, and no pass may build a graph.
    assert not any(training or grad for _, training, grad in calls)
    lengths = [length for length, _, _ in calls]
    if kind == "t5" and cached:
        # The source is encoded once.
        assert lengths == [4] + [1] * 7
    elif kind == "t5":
        assert [n for n in range(1, 8) if n in lengths] == list(range(1, 8))
    else:
        assert lengths == ([4] + [1] * 6 if cached else list(range(4, 11)))


def test_defaults(lunar):
    model = _BUILD["gpt2"](max_len=60, n_layers=1)
    out = model.generate(_ids([[3, 5]]))
    assert out.shape == (1, 52)
    model = _BUILD["t5"](max_len=60, n_dec_layers=1)
    assert model.generate(_ids([[3, 5]])).shape == (1, 51)


def test_decoder_start(lunar):
    model = _model("t5")
    out = model.generate(_ids(_PROMPT), max_new_tokens=5, decoder_start_id=11)
    np.testing.assert_array_equal(out.data, _greedy(model, _PROMPT, 5, start=11))
    assert (out.data[:, 0] == 11).all()


@pytest.mark.parametrize("kind", _BUILD)
def test_sampling(lunar, kind):
    model = _model(kind)
    options = dict(do_sample=True, temperature=3.0, top_k=5, top_p=0.9)
    outputs = []
    for cached in (True, False):
        backend.set_seed(11)
        outputs.append(model.generate(_ids(_PROMPT), max_new_tokens=8, use_cache=cached, **options).data)
    np.testing.assert_array_equal(*outputs)
    # Every token belongs to the five largest logits of a full forward pass.
    prefix = outputs[0].shape[1] - 8
    ranks = []
    for i in range(prefix, prefix + 8):
        scores = _scores(model, _PROMPT, outputs[0][:, :i])
        chosen = np.take_along_axis(scores, outputs[0][:, i:i + 1], axis=1)
        ranks.append((scores > chosen).sum(axis=1))
    assert np.max(ranks) < 5 and np.any(ranks)

    if kind != "t5":
        # A loop of one-token calls draws the same numbers in the same order.
        backend.set_seed(11)
        tokens = np.array(_PROMPT)
        for _ in range(8):
            tokens = model.generate(_ids(tokens), max_new_tokens=1, use_cache=False, **options).data
        np.testing.assert_array_equal(tokens, outputs[0])


@pytest.mark.parametrize("kind", _BUILD)
def test_stream(lunar, calls, kind):
    model = _model(kind)
    whole = model.generate(_ids(_PROMPT), max_new_tokens=5)
    assert not isinstance(whole, GeneratorType)
    calls.clear()
    stream = model.generate(_ids(_PROMPT), max_new_tokens=5, stream=True)
    assert isinstance(stream, GeneratorType)
    parts = [next(stream)]
    # The first token arrives before the later ones are computed.
    assert len(calls) == (2 if kind == "t5" else 1)
    parts.extend(stream)
    assert all(isinstance(p, Tensor) and p.shape == (3, 1) and p.data.dtype == np.int64 for p in parts)
    np.testing.assert_array_equal(np.concatenate([p.data for p in parts], axis=1), whole.data[:, -5:])


# ------------------------------------------------------------------
# Sampling distribution
# ------------------------------------------------------------------

def _expected(scores, temperature, top_k, top_p):
    """Scale by the temperature, keep k tokens, renormalize, then keep the nucleus."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
    weights = [np.exp((scores[i] - scores[order[0]]) / temperature) for i in order]
    kept, total = [], 0
    for i, weight in zip(order, weights, strict=True):
        kept.append((i, weight))
        total += weight / sum(weights)
        if total >= top_p:
            break
    probs = np.zeros(len(scores))
    for i, weight in kept:
        probs[i] = weight / sum(w for _, w in kept)
    return probs


@pytest.mark.parametrize("temperature,top_k,top_p,size", [
    (1.0, None, 1.0, V),
    (2.0, None, 1.0, V),
    (1.0, 4, 1.0, 4),
    (1.0, 40, 1.0, V),
    (1.0, None, 0.7, None),
    (1.0, None, 1e-9, 1),
    (1.0, 1, 1.0, 1),
    (2.0, 6, 0.8, None),
])
def test_distribution(lunar, temperature, top_k, top_p, size):
    model, n = _model("gpt2", n_layers=1), 20_000
    prompt = [[3]]
    # Weaker logits give every token a chance.
    model.transformer.enc_embedding.W.data *= 0.3
    scores = _scores(model, prompt, np.array(prompt))[0]
    expected = _expected(scores, temperature, top_k, top_p)
    support = np.count_nonzero(expected)
    assert support == size if size else 1 < support < (top_k or V)
    out = model.generate(_ids(np.repeat(prompt, n, axis=0)), max_new_tokens=1, do_sample=True,
                         temperature=temperature, top_k=top_k, top_p=top_p)
    counts = np.bincount(out.data[:, -1], minlength=V)
    assert not counts[expected == 0].any()
    # Five standard deviations of a binomial frequency, plus one draw for rare tokens.
    margin = 5 * np.sqrt(expected * (1 - expected) / n) + 1 / n
    assert (np.abs(counts / n - expected) <= margin).all()


@pytest.mark.parametrize("top_p,size", [(0.25, 1), (0.5, 2), (0.75, 3), (0.76, 4), (1.0, 4)])
def test_nucleus_boundary(lunar, top_p, size):
    # Zero weights give four probabilities of exactly 1/4, so their sums reach top_p exactly.
    model = nlp.GPT2(vocab_size=4, d_model=8, n_heads=2, n_layers=1, max_len=4)
    predict(model, _ids([[0]]))
    model.transformer.enc_embedding.W.data[...] = 0
    out = model.generate(_ids(np.zeros((400, 1))), max_new_tokens=1, do_sample=True, top_p=top_p)
    assert len(np.unique(out.data[:, -1])) == size


@pytest.mark.gpu
@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("sample", [False, True])
def test_same_tokens_on_gpu(lunar, gpu, kind, sample):
    model = _model(kind)
    options = dict(max_new_tokens=8, do_sample=sample, temperature=3.0, top_p=0.9)
    np.random.seed(5)
    expected = model.generate(_ids(_PROMPT), **options).data
    state = model.state_dict()
    lunar.use_gpu(warmup=False)
    clone = _BUILD[kind]()
    clone.load_state_dict(state)
    # Only NumPy's generator may matter.
    gpu.random.seed(1234)
    np.random.seed(5)
    out = clone.generate(_ids(_PROMPT), **options)
    assert out.device == "gpu" and out.data.dtype == np.int64
    np.testing.assert_array_equal(out.numpy(), expected)


# ------------------------------------------------------------------
# End of sequence and padding
# ------------------------------------------------------------------

@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("pad", [None, 0])
def test_end_of_sequence(lunar, calls, kind, cached, pad):
    model = _model(kind)
    # Take an eos that stops the rows at different steps, all before the limit.
    free = _greedy(model, _PROMPT, 14, pad=pad)[:, -14:]
    ends = {}
    for eos in range(1, V):
        steps = [list(row).index(eos) if eos in row else None for row in free]
        rows = [i for i, step in enumerate(steps) if step is not None and step < 12]
        if len({steps[i] for i in rows}) > 1:
            ends[eos] = rows
    eos, rows = max(ends.items(), key=lambda item: len(item[1]))
    prompt = [_PROMPT[i] for i in rows]
    expected = _greedy(model, prompt, 14, pad=pad, eos=eos)
    new = expected.shape[1] - _start(model, prompt).shape[1]
    assert new < 14
    calls.clear()
    out = model.generate(_ids(prompt), max_new_tokens=14, eos_id=eos, pad_idx=pad, use_cache=cached)
    np.testing.assert_array_equal(out.data, expected)
    if cached:
        assert len(calls) == new + (kind == "t5")


@pytest.mark.parametrize("cached", [True, False])
def test_left_padding(lunar, cached):
    prompts = [[3, 5, 1, 9], [4, 2], [7]]
    padded = [[0] * (4 - len(p)) + p for p in prompts]
    # Learned positions count the padding too, as in the full forward pass.
    model = _model("gpt2")
    out = model.generate(_ids(padded), max_new_tokens=7, pad_idx=0, use_cache=cached)
    np.testing.assert_array_equal(out.data, _greedy(model, padded, 7, pad=0))
    # Rotary positions are relative, so every row equals its prompt alone.
    model = _model("llama")
    out = model.generate(_ids(padded), max_new_tokens=7, pad_idx=0, use_cache=cached)
    for row, prompt in zip(out.data, prompts, strict=True):
        alone = _greedy(model, [prompt], 7, pad=0)[0]
        np.testing.assert_array_equal(row[-7:], alone[-7:])


@pytest.mark.parametrize("cached", [True, False])
def test_source_padding(lunar, cached):
    model = _model("t5")
    prompts = [[3, 5, 1, 9], [4, 2], [7]]
    padded = [p + [0] * (4 - len(p)) for p in prompts]
    out = model.generate(_ids(padded), max_new_tokens=7, pad_idx=0, decoder_start_id=1, use_cache=cached)
    for row, prompt in zip(out.data, prompts, strict=True):
        np.testing.assert_array_equal(row, _greedy(model, [prompt], 7, pad=0, start=1)[0])


# ------------------------------------------------------------------
# State and arguments
# ------------------------------------------------------------------

def _modes(model):
    return [module.training for module in model.modules()]


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("training", [True, False])
def test_mode_is_restored(lunar, monkeypatch, kind, training):
    model, ids = _model(kind), _ids(_PROMPT)
    (model.train if training else model.eval)()
    before = _modes(model)
    model.generate(ids, max_new_tokens=2)
    assert _modes(model) == before

    stream = model.generate(ids, max_new_tokens=5, stream=True)
    next(stream)
    # Code that consumes the stream may still need gradients.
    assert backend.is_grad_enabled()
    stream.close()
    assert _modes(model) == before and backend.is_grad_enabled()

    block = model.transformer.decoderblock[1]
    forward, count = block.forward, []

    def fail(*args, **kwargs):
        count.append(1)
        if len(count) == 3:
            raise RuntimeError("stop here")
        return forward(*args, **kwargs)

    monkeypatch.setattr(block, "forward", fail)
    with pytest.raises(RuntimeError, match="stop here"):
        model.generate(ids, max_new_tokens=5)
    assert _modes(model) == before and backend.is_grad_enabled()


def _run(model, stream, **options):
    out = model.generate(stream=stream, **options)
    return list(out) if stream else out


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("stream", [False, True])
def test_length_limit(lunar, calls, kind, stream):
    model, ids = _model(kind), _ids(_PROMPT)
    used = 1 if kind == "t5" else 4
    # A full sequence of max_len tokens fits. One more is left open, because its
    # last token never enters the model.
    _run(model, stream, input_ids=ids, max_new_tokens=MAX_LEN - used)
    calls.clear()
    with pytest.raises(ValueError, match="max_len"):
        _run(model, stream, input_ids=ids, max_new_tokens=MAX_LEN - used + 2)
    assert not calls


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("name,value", [
    ("temperature", 0), ("temperature", -1.0), ("top_p", 0), ("top_p", 1.1), ("top_p", -0.2), ("top_k", 0), ("top_k", -3),
])
def test_invalid_arguments(lunar, calls, kind, name, value):
    model = _model(kind)
    calls.clear()
    for stream in (False, True):
        with pytest.raises(ValueError, match=name):
            _run(model, stream, input_ids=_ids(_PROMPT), max_new_tokens=2, do_sample=True, **{name: value})
    assert not calls


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

@pytest.mark.slow
def test_gpt2_learns_to_copy(lunar):
    backend.set_dtype("float32")
    length, vocab = 5, 10

    def data(n, seed):
        source, target, _ = make_copy_task(n, vocab, length, length, random_state=seed)
        # [BOS x EOS] is the prompt and [x EOS] its continuation. Score only the
        # continuation: zero, the padding ID, hides the targets inside the prompt.
        tokens = np.concatenate([source, target[:, 1:]], axis=1)
        labels = tokens[:, 1:].copy()
        labels[:, :length + 1] = 0
        return tokens, labels

    def batches(tokens, labels, size=64):
        return [(_ids(tokens[i:i + size, :-1]), _ids(labels[i:i + size])) for i in range(0, len(tokens), size)]

    model = nlp.GPT2(vocab_size=vocab, d_model=32, n_heads=2, n_layers=2, max_len=2 * length + 3, keep_prob=1.0)
    trainer = Trainer(model, Adam(learning_rate=0.005), CrossEntropy(axis=-1, ignore_index=0))
    trainer.train(batches(*data(2048, 1)), epochs=8)
    tokens, labels = data(256, 2)
    accuracy = trainer.evaluate(batches(tokens, labels))[1]
    assert accuracy >= 0.95
    prompt = length + 2
    out = model.generate(_ids(tokens[:, :prompt]), max_new_tokens=length + 1).data
    assert (out[:, prompt:] == tokens[:, prompt:]).mean() >= 0.95


# ------------------------------------------------------------------
# Generation contracts clarified in D-223
# ------------------------------------------------------------------

@pytest.mark.parametrize("kind", _BUILD)
def test_one_token_over_limit(lunar, calls, kind):
    model = _model(kind)
    calls.clear()
    initial = 1 if kind == "t5" else len(_PROMPT[0])
    with pytest.raises(ValueError, match="max_len"):
        model.generate(_ids(_PROMPT), max_new_tokens=MAX_LEN - initial + 1)
    assert not calls


def test_stream_preserves_mixed_modes_between_tokens(lunar):
    model = _model("gpt2")
    model.transformer.decoderblock[0].eval()
    before = _modes(model)
    assert any(before) and not all(before)
    stream = model.generate(_ids(_PROMPT), max_new_tokens=2, stream=True)
    next(stream)
    assert _modes(model) == before
    stream.close()
    assert _modes(model) == before


def test_t5_encodes_once_without_decoder_cache(lunar, calls):
    model = _model("t5")
    calls.clear()
    model.generate(_ids(_PROMPT), max_new_tokens=3, use_cache=False)
    assert [length for length, _, _ in calls] == [4, 1, 2, 3]


@pytest.mark.parametrize("kind", _BUILD)
def test_seeded_batch_sampling_against_full_forward(lunar, kind):
    model = _model(kind)
    prompt = [[0, 0, 3, 5], [0, 2, 1, 7], [8, 6, 9, 2]]
    expected = _start(model, prompt)
    rng = np.random.RandomState(79)
    for _ in range(5):
        chosen = []
        for row in _scores(model, prompt, expected, pad=0):
            # One draw per row in descending probability order.
            probs = _expected(row, 4.0, 9, 0.9)
            ids = sorted(range(V), key=lambda i: -row[i])
            chosen.append(rng.choice(ids, p=probs[ids]))
        expected = np.column_stack((expected, chosen))

    for cached in (True, False):
        np.random.seed(79)
        out = model.generate(_ids(prompt), max_new_tokens=5, pad_idx=0, use_cache=cached,
                             do_sample=True, temperature=4.0, top_k=9, top_p=0.9)
        np.testing.assert_array_equal(out.data, expected)


# ------------------------------------------------------------------
# NumPy integers and the length of the T5 source (F7.10b)
# ------------------------------------------------------------------

_K936 = pytest.mark.xfail(strict=True, reason="K-936")
_K937 = pytest.mark.xfail(strict=True, reason="K-937")


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dtype", [pytest.param(np.uint8, marks=_K936), np.int8, np.int64])
def test_numpy_integers(lunar, kind, stream, dtype):
    # -np.uint8(3) is 253, which selected a token outside this vocabulary.
    model = _model(kind, vocab_size=19)
    outputs = []
    for convert in (int, dtype):
        backend.set_seed(7)
        out = _run(model, stream, input_ids=_ids(_PROMPT), max_new_tokens=convert(6), do_sample=True,
                   temperature=3.0, top_k=convert(3))
        outputs.append(np.concatenate([part.data for part in out], axis=1) if stream else out.data)
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("stream", [False, True])
def test_numpy_length_at_limit(lunar, calls, kind, stream):
    model, used = _model(kind), 1 if kind == "t5" else 4
    out = _run(model, stream, input_ids=_ids(_PROMPT), max_new_tokens=np.int8(MAX_LEN - used))
    assert (len(out) if stream else out.shape[1] - used) == MAX_LEN - used
    calls.clear()
    with pytest.raises(ValueError, match="max_len"):
        _run(model, stream, input_ids=_ids(_PROMPT), max_new_tokens=np.int8(MAX_LEN - used + 1))
    assert not calls


@_K936
@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("stream", [False, True])
def test_numpy_length_overflow(lunar, calls, kind, stream):
    # In int8, 1 + 127 wraps to -128, below every limit.
    model = _model(kind)
    calls.clear()
    with pytest.raises(ValueError, match="max_len"):
        _run(model, stream, input_ids=_ids(_PROMPT), max_new_tokens=np.int8(127))
    assert not calls


@pytest.mark.parametrize("kind", _BUILD)
@pytest.mark.parametrize("name", ["max_new_tokens", "top_k"])
@pytest.mark.parametrize("value", [True, np.True_, 2.0, np.float64(2)])
def test_not_an_integer(lunar, calls, kind, name, value):
    options = {"max_new_tokens": 2, "do_sample": True, name: value}
    for stream in (False, True):
        with pytest.raises(ValueError, match=name):
            _run(_BUILD[kind](), stream, input_ids=_ids(_PROMPT), **options)
    assert not calls


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("new", [0, 1])
def test_longest_source(lunar, stream, new):
    model = _BUILD["t5"]()
    out = _run(model, stream, input_ids=_ids(np.ones((2, MAX_LEN))), max_new_tokens=new, pad_idx=0)
    assert (len(out) if stream else out.shape[1] - 1) == new


@_K937
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("new", [0, 1])
def test_source_too_long(lunar, monkeypatch, calls, stream, new):
    # The source has its own limit, although one start token and one new token fit.
    model = _BUILD["t5"]()
    monkeypatch.setattr(t5, "make_pad_mask", lambda *args: pytest.fail("mask of a rejected source"))
    with pytest.raises(ValueError, match="source.*max_len"):
        _run(model, stream, input_ids=_ids(np.ones((2, MAX_LEN + 1))), max_new_tokens=new, pad_idx=0)
    assert not calls and model.transformer.enc_embedding.W is None
