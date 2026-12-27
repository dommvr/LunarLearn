"""GPT-2, LLaMA, BERT and T5 against torch, with the published parameter counts."""

from functools import partial

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Parameter, Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense, LayerNorm, PositionalEncoding
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train import Trainer
from lunarlearn.train.models import nlp
from tests.helpers import assert_close_torch, to_torch
from tests.nn.transformer.test_positional_bias import _rotate
from tests.nn.transformer.test_vit import _Weights
from tests.train.models.zoo_checks import (
    check_devices, check_restore, check_training, predict, tokens, unused_layer, waiting_layers,
)

V = 17
_SIZES = dict(vocab_size=V, d_model=8, n_heads=2, n_layers=2, max_len=12, keep_prob=1.0)
_GPT2 = partial(nlp.GPT2, **_SIZES)
# Two query heads share each KV head, and head width two still rotates one pair.
_LLAMA = partial(nlp.LLaMA, **{**_SIZES, "n_heads": 4}, n_kv_heads=2, ff_dim=13)
_BERT = partial(nlp.BERT, **_SIZES)
_T5 = partial(nlp.T5, vocab_size=V, d_model=8, n_heads=2, n_enc_layers=2, n_dec_layers=2,
              ff_dim=13, max_len=12, keep_prob=1.0)


class _BothHeads(Module):
    """Join the outputs of both BERT heads, so the shared checks see one tensor."""

    def __init__(self):
        super().__init__()
        self.bert = _BERT()

    def forward(self, x):
        out = self.bert(x)
        assert out.keys() == {"mlm_logits", "nsp_logits"}
        n = x.shape[0]
        return ops.concatenate([out["mlm_logits"].reshape(n, -1), out["nsp_logits"]], axis=1)


def _ids(values):
    return Tensor(np.asarray(values), dtype=backend.xp.int64)


_LANGUAGE = [pytest.param(_GPT2, id="gpt2"), pytest.param(_LLAMA, id="llama"), pytest.param(_T5, id="t5")]
_MLM = pytest.param(partial(_BERT, use_nsp_head=False), id="mlm")
_MODELS = [
    pytest.param(_GPT2, (6, V), id="gpt2"),
    pytest.param(_LLAMA, (6, V), id="llama"),
    pytest.param(_T5, (6, V), id="t5"),
    pytest.param(_BothHeads, 6 * V + 2, id="bert"),
    pytest.param(partial(_BERT, use_nsp_head=False), (6, V), id="mlm"),
    pytest.param(partial(_BERT, use_mlm_head=False), 2, id="nsp"),
]


# ------------------------------------------------------------------
# Checks of every zoo model
# ------------------------------------------------------------------

@pytest.mark.parametrize("build,output", _MODELS)
def test_training_and_restore(lunar, build, output):
    sample = partial(tokens, 3, 6, V)
    check_training(build, sample, output)
    check_restore(build, sample)


@pytest.mark.gpu
@pytest.mark.parametrize("build,output", _MODELS)
def test_cpu_and_gpu(lunar, gpu, build, output):
    check_devices(build, partial(tokens, 3, 6, V))


@pytest.mark.parametrize("build", [
    nlp.GPT2, nlp.LLaMA, nlp.BERT, nlp.T5, nlp.LLaMA7B, partial(nlp.GPT2Medium, 50257), partial(nlp.BERTLarge, 30522),
    partial(nlp.T5Small, 32128),
])
def test_default_arguments(lunar, build):
    assert build().count_parameters() == 0
    with pytest.raises(NotImplementedError):
        build(pretrained=True)


@pytest.mark.parametrize("build", [_GPT2, _LLAMA, _BERT, _T5])
@pytest.mark.parametrize("name,value", [
    ("vocab_size", 0), ("d_model", 9), ("n_heads", 0), ("n_heads", 3), ("max_len", 0), ("keep_prob", 0), ("keep_prob", 1.5),
])
def test_invalid_arguments(lunar, build, name, value):
    # d_model and n_heads must divide, so the message may name either.
    pattern = "d_model|heads" if name in ("d_model", "n_heads") else name
    with pytest.raises(ValueError, match=pattern):
        build(**{name: value})


@pytest.mark.parametrize("build,name", [
    (_GPT2, "n_layers"), (_LLAMA, "n_layers"), (_BERT, "n_layers"), (_T5, "n_enc_layers"), (_T5, "n_dec_layers"),
    (_LLAMA, "ff_dim"), (_T5, "ff_dim"), (_LLAMA, "n_kv_heads"),
])
def test_invalid_sizes(lunar, build, name):
    with pytest.raises(ValueError, match=name):
        build(**{name: 0})


# ------------------------------------------------------------------
# Outputs
# ------------------------------------------------------------------

@pytest.mark.parametrize("build", _LANGUAGE)
def test_language_outputs(lunar, build):
    model, x = build(), tokens(2, 5, V)
    logits = predict(model, x)
    assert isinstance(logits, Tensor) and logits.shape == (2, 5, V)
    model.eval()
    for options in (dict(return_attn=True), dict(use_cache=True), dict(return_attn=True, use_cache=True)):
        out, attn, cache = model(x, **options)
        assert_close_torch(out, logits)
        assert bool(attn) == ("return_attn" in options)
        assert bool(cache) == ("use_cache" in options)
        if attn:
            assert len(attn["dec_attn"]) == 2
            assert attn["dec_attn"][0]["self"].shape[-2:] == (5, 5)
        if cache:
            assert len(cache) == 2


def test_t5_target_length(lunar):
    model = _T5()
    source, target = tokens(2, 5, V), tokens(2, 3, V)
    assert predict(model, source).shape == (2, 5, V)
    logits = model(source, target)
    assert isinstance(logits, Tensor) and logits.shape == (2, 3, V)
    # Without a target the source also feeds the decoder.
    assert_close_torch(model(source), model(source, source))


@pytest.mark.parametrize("mlm,nsp", [(True, True), (True, False), (False, True), (False, False)])
def test_bert_outputs(lunar, mlm, nsp):
    model, x = _BERT(use_mlm_head=mlm, use_nsp_head=nsp), tokens(3, 5, V)
    shapes = {}
    if mlm:
        shapes["mlm_logits"] = (3, 5, V)
    if nsp:
        shapes["nsp_logits"] = (3, 2)
    model.eval()
    out = model(x)
    if len(shapes) == 2:
        assert {name: value.shape for name, value in out.items()} == shapes
    else:
        assert isinstance(out, Tensor)
        assert out.shape == next(iter(shapes.values()), (3, 5, 8))
    hidden = model(x, return_hidden=True)
    assert isinstance(hidden, Tensor) and hidden.shape == (3, 5, 8)
    if not shapes:
        assert_close_torch(hidden, out)


# ------------------------------------------------------------------
# Published parameter counts
# ------------------------------------------------------------------

def _norm_count(norm, d):
    # LayerNorm learns a scale and an offset, RMSNorm only a scale.
    return d * (2 if isinstance(norm, LayerNorm) else 1)


def _attention_count(attention, d):
    kv = attention.n_kv_heads * d // attention.num_heads
    return 2 * d * d + 2 * d * kv + attention.bias * 2 * (d + kv)


def _feedforward_count(ff, d):
    hidden = ff.dense1.nodes
    if ff.dense3 is not None:
        return 3 * d * hidden
    return (d + 1) * hidden + (hidden + 1) * d


def _embedding_count(net):
    table = net.enc_embedding
    positions = next(m for m in net.modules() if isinstance(m, PositionalEncoding))
    return table.vocab_size * table.emb_dim + (positions.mode == "learnable") * positions.max_len * table.emb_dim


def _decoder_count(model):
    """Count GPT-2 or LLaMA from the configuration of its layers."""
    net = model.transformer
    vocab, d = net.enc_embedding.vocab_size, net.enc_embedding.emb_dim
    total = _embedding_count(net)
    for block in net.decoderblock:
        total += _attention_count(block.self_attn, d) + _feedforward_count(block.feedforward, d)
        total += _norm_count(block.norm1, d) + _norm_count(block.norm3, d)
    if isinstance(net.out_head, Module) and not hasattr(net.out_head, "_modules"):
        total += _norm_count(net.out_head, d)
    elif net.out_head is not None:
        total += _norm_count(net.out_head[0], d) + d * (d + 1)
    return total + (not net.tie_weights) * vocab * d + net.linear.bias * vocab


def _bert_count(model):
    """Count BERT without the MLM head, from the configuration of its layers."""
    net = model.transformer
    d = net.enc_embedding.emb_dim
    total = _embedding_count(net)
    for block in net.encoderblock:
        total += _attention_count(block.mhattention, d) + _feedforward_count(block.feedforward, d)
    total += sum(_norm_count(m, d) for m in model.modules() if isinstance(m, LayerNorm))
    if model.use_nsp_head:
        total += d * (d + 1) + (d + 1) * 2
    return total


@pytest.mark.parametrize("build", [_GPT2, _LLAMA])
def test_decoder_count_formula(lunar, build):
    model = build()
    predict(model, tokens(1, 3, V))
    assert model.count_parameters() == _decoder_count(model)


def test_bert_count_formula(lunar):
    for nsp in (False, True):
        model = _BERT(use_mlm_head=False, use_nsp_head=nsp)
        predict(model, tokens(1, 3, V))
        assert model.count_parameters() == _bert_count(model)


@pytest.mark.parametrize("build,count", [
    (nlp.GPT2, 124_439_808),
    (partial(nlp.GPT2Small, 50257), 124_439_808),
    (partial(nlp.GPT2Medium, 50257), 354_823_168),
    (partial(nlp.GPT2Large, 50257), 774_030_080),
    (partial(nlp.GPT2XL, 50257), 1_557_611_200),
    (nlp.LLaMA, 6_738_415_616),
    (nlp.LLaMA7B, 6_738_415_616),
])
def test_decoder_counts(lunar, build, count):
    assert _decoder_count(build()) == count


def test_bert_count(lunar):
    # The published encoder with its pooler has two segment embeddings, which this
    # class omits, and no NSP classifier, whose two outputs are counted here.
    model = nlp.BERT(use_mlm_head=False)
    assert _bert_count(model) - 2 * (768 + 1) == 109_482_240 - 2 * 768


# ------------------------------------------------------------------
# The same model in torch
# ------------------------------------------------------------------

class _Twin(_Weights):
    """Torch leaves of all parameters, trained by Adam next to the model."""

    def __init__(self, model):
        super().__init__(model)
        self.model, self.used = model, set()
        self.moments = {key: (torch.zeros_like(p), torch.zeros_like(p)) for key, p in self.leaves.items()}

    def __call__(self, p):
        self.used.add(id(p))
        return super().__call__(p)

    def rms(self, x, layer):
        return x / (x.square().mean(-1, keepdim=True) + layer.epsilon).sqrt() * self(layer.W)

    def attention(self, x, layer, mask, *, rotary=False, bias=True):
        def project(z, suffix):
            z = z @ self(getattr(layer, "W" + suffix))
            return z + self(getattr(layer, "b" + suffix)) if bias else z

        q, k, v = (project(x, s).unflatten(-1, (-1, layer.d_k)).transpose(1, 2) for s in "qkv")
        if rotary:
            q, k = _rotate(q, 0), _rotate(k, 0)
        groups = q.size(1) // k.size(1)
        k, v = (z.repeat_interleave(groups, dim=1) for z in (k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return project(out.transpose(1, 2).flatten(2), "o")

    def mlp(self, x, ff):
        return self.linear(F.gelu(self.linear(x, ff.dense1), approximate="tanh"), ff.dense2)

    def adam(self, t, lr):
        # By hand, because importing torch.optim alone takes over 3 s.
        with torch.no_grad():
            for key, p in self.leaves.items():
                m, v = self.moments[key]
                m.lerp_(p.grad, 0.1)
                v.lerp_(p.grad.square(), 0.001)
                p -= lr * (m / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
                p.grad = None

    def check_steps(self, reference, *args):
        """Compare outputs and gradients over five Adam steps, then the weights."""
        model, optimizer = self.model, Adam(learning_rate=0.01)
        for step in range(1, 6):
            model.zero_grad()
            out, expected = model(*args), reference(self)
            if not isinstance(out, dict):
                out, expected = {"logits": out}, {"logits": expected}
            assert out.keys() == expected.keys()
            total = target = 0
            for name in expected:
                assert_close_torch(out[name], expected[name])
                weight = np.random.randn(*expected[name].shape) / expected[name].numel() ** 0.5
                total = total + (out[name] * Tensor(weight)).sum()
                target = target + (expected[name] * torch.from_numpy(weight)).sum()
            assert self.used == {id(p) for p in model.parameters()}
            total.backward()
            target.backward()
            for p in model.parameters():
                assert_close_torch(p.grad, self(p).grad)
            optimizer.step(model.parameters(with_layer=True))
            self.adam(step, 0.01)
        for p in model.parameters():
            assert_close_torch(p, self(p))


def _positions(net):
    """Return the learned position table of the encoder, also when a norm follows it."""
    table, = [m.P for m in net.enc_pos_encoding.modules() if isinstance(m, PositionalEncoding)]
    return table


def _scatter(model):
    """Replace the initial zeros and ones, which would hide swapped or unused parameters."""
    for p in model.parameters():
        p.data[...] += backend.xp.asarray(np.random.randn(*p.shape) * 0.2)


def test_gpt2_torch(lunar):
    # Radford et al. (2019): normalization moves to the input of each branch, with
    # one more after the last block. The logits reuse the embedding without a bias.
    model, ids = _GPT2(), tokens(3, 6, V)
    model(ids)
    _scatter(model)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()

    def reference(w):
        net = model.transformer
        x = F.embedding(to_torch(ids), w(net.enc_embedding.W)) + w(net.dec_pos_encoding.P)[:6]
        for block in net.decoderblock:
            x = x + w.attention(w.norm(x, block.norm1), block.self_attn, causal)
            x = x + w.mlp(w.norm(x, block.norm3), block.feedforward)
        return F.linear(w.norm(x, net.out_head), w(net.enc_embedding.W))

    _Twin(model).check_steps(reference, ids)


def test_llama_torch(lunar):
    # Touvron et al. (2023), with the grouped KV heads of LLaMA 2.
    model, ids = _LLAMA(), tokens(3, 6, V)
    model(ids)
    _scatter(model)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()

    def reference(w):
        net = model.transformer
        x = F.embedding(to_torch(ids), w(net.enc_embedding.W))
        for block in net.decoderblock:
            x = x + w.attention(w.rms(x, block.norm1), block.self_attn, causal, rotary=True, bias=False)
            z, ff = w.rms(x, block.norm3), block.feedforward
            gated = F.silu(F.linear(z, w(ff.dense1.W))) * F.linear(z, w(ff.dense3.W))
            x = x + F.linear(gated, w(ff.dense2.W))
        assert net.linear.W is not net.enc_embedding.W
        return F.linear(w.rms(x, net.out_head), w(net.linear.W))

    _Twin(model).check_steps(reference, ids)


@pytest.mark.parametrize("mlm,nsp", [(True, True), (True, False), (False, True)])
def test_bert_torch(lunar, mlm, nsp):
    # Devlin et al. (2019): normalized embeddings, normalization after each residual
    # sum, a tanh pooler of [CLS] and an MLM projection with the embedding matrix.
    model = _BERT(use_mlm_head=mlm, use_nsp_head=nsp)
    ids = _ids([[3, 5, 1, 9, 0, 0], [4, 1, 1, 2, 7, 16]])
    model(ids, pad_idx=0)
    _scatter(model)
    keep = (to_torch(ids) != 0)[:, None, None]
    net = model.transformer
    inside = {id(m) for part in [net.encoderblock, *([model.mlm_head] if mlm else [])] for m in part.modules()}
    # Do not prescribe the names of the embedding norm and of the projection bias.
    embedding_norm, = [m for m in model.modules() if isinstance(m, LayerNorm) and id(m) not in inside]

    def reference(w):
        x = F.embedding(to_torch(ids), w(net.enc_embedding.W)) + w(_positions(net))[:6]
        x = w.norm(x, embedding_norm)
        for block in net.encoderblock:
            x = w.norm(x + w.attention(x, block.mhattention, keep), block.norm1)
            x = w.norm(x + w.mlp(x, block.feedforward), block.norm2)
        out = {}
        if mlm:
            dense, norm = (next(m for m in model.mlm_head.modules() if isinstance(m, kind)) for kind in (Dense, LayerNorm))
            bias, = [p for p in model.parameters() if p.data.size == V]
            h = w.norm(F.gelu(w.linear(x, dense), approximate="tanh"), norm)
            out["mlm_logits"] = F.linear(h, w(net.enc_embedding.W), w(bias).flatten())
        if nsp:
            pooler, classifier = (m for m in model.nsp_head.modules() if isinstance(m, Dense))
            out["nsp_logits"] = w.linear(torch.tanh(w.linear(x[:, 0], pooler)), classifier)
        return out if len(out) == 2 else out.popitem()[1]

    _Twin(model).check_steps(reference, ids, 0)


def test_bert_tied_after_restore(lunar):
    model, x = _BERT(use_nsp_head=False), tokens(2, 5, V)
    model(x)
    _scatter(model)
    clone = _BERT(use_nsp_head=False)
    assert clone.load_state_dict(model.state_dict()) == ([], [])
    clone(x)
    for net in (model, clone):
        # One (V, d) table serves both the lookup and the projection.
        assert [p.shape for p in net.parameters()].count((V, 8)) == 1
        table = net.transformer.enc_embedding.W
        # Token 16 does not occur in x, so its row changes the logits only through the projection.
        row = V - 1
        x.data[x.data == row] = 0
        before = predict(net, x)
        table.data[row] += 1
        after = predict(net, x)
        assert (after.data[..., row] != before.data[..., row]).all()
        assert_close_torch(after[..., :row], before[..., :row])


# ------------------------------------------------------------------
# Masks and incremental decoding
# ------------------------------------------------------------------

@pytest.mark.parametrize("build", _LANGUAGE)
def test_no_future_leak(lunar, build):
    model, x = build(), tokens(2, 7, V)
    source = (tokens(2, 5, V),) if isinstance(model, nlp.T5) else ()
    model.eval()
    logits = model(*source, x)
    for cut in (1, 4):
        changed = x.data.copy()
        changed[:, cut:] = (changed[:, cut:] + 1) % V
        other = model(*source, _ids(changed))
        np.testing.assert_array_equal(other.data[:, :cut], logits.data[:, :cut])
        assert (other.data[:, cut:] != logits.data[:, cut:]).any(axis=-1).all()


@pytest.mark.parametrize("build", [*_LANGUAGE, _MLM])
def test_padding_is_ignored(lunar, build):
    model = build()
    model.eval()
    first, second = (_ids([[3, p, 5, 9, p], [p, p, 4, 1, 2]]) for p in (15, 16))
    keep = first.data != 15
    out, other = model(first, pad_idx=15), model(second, pad_idx=16)
    assert_close_torch(out.data[keep], other.data[keep])
    # Without a mask the two padding tokens give different states.
    assert not np.allclose(model(first).data[keep], model(second).data[keep], atol=1e-6)
    # Padding on the right gives the logits of the shorter sequence.
    short = model(first[:1, :4], pad_idx=15)
    assert_close_torch(out.data[:1, [0, 2, 3]], short.data[:, [0, 2, 3]])


@pytest.mark.parametrize("build", _LANGUAGE)
def test_forward_with_cache(lunar, build):
    model = build()
    model.eval()
    x = _ids([[0, 3, 5, 1, 9, 2], [0, 0, 4, 1, 1, 7]])
    source = (_ids([[3, 5, 8, 0], [4, 0, 0, 0]]),) if isinstance(model, nlp.T5) else ()
    full = model(*source, x, pad_idx=0)
    cache, start = None, 0
    for size in (2, 1, 3):
        step, _, cache = model(*source, x[:, start:start + size], pad_idx=0, cache=cache, use_cache=True)
        assert_close_torch(step, full[:, start:start + size])
        start += size


# ------------------------------------------------------------------
# Trainer
# ------------------------------------------------------------------

@pytest.mark.parametrize("build", [*_LANGUAGE, _MLM])
def test_trainer(lunar, build):
    model = build()
    x = tokens(4, 6, V)
    y = np.random.randint(1, V, size=(4, 6), dtype=np.int64)
    y[0, 2:] = y[2, 5:] = 0
    logits = predict(model, x)
    model.train()
    expected = F.cross_entropy(to_torch(logits).transpose(1, 2), torch.from_numpy(y), ignore_index=0)
    trainer = Trainer(model, Adam(learning_rate=0.03), CrossEntropy(axis=-1, eps=0, ignore_index=0))
    trainer.train([(x, _ids(y))], epochs=25)
    losses = [record["loss"] for record in trainer.history.records]
    assert losses[0] == pytest.approx(expected.item(), rel=1e-6)
    assert losses[-1] < losses[0] / 2
    loss, acc = trainer.evaluate([(x, _ids(y))])
    scores = predict(model, x).numpy()
    counted = y != 0
    assert acc == pytest.approx((scores.argmax(-1) == y)[counted].mean())
    assert loss == pytest.approx(F.cross_entropy(torch.from_numpy(scores[counted]), torch.from_numpy(y[counted])).item(),
                                 rel=1e-6)


# ------------------------------------------------------------------
# Only layers that the model uses (F7.10b)
# ------------------------------------------------------------------

_NO_MLM = partial(_BERT, use_mlm_head=False)
_ONE_STACK = [pytest.param(_GPT2, id="gpt2"), pytest.param(_LLAMA, id="llama"), pytest.param(_BERT, id="bert"),
              pytest.param(_NO_MLM, id="nsp")]


@pytest.mark.parametrize("build", [
    *[pytest.param(*p.values, id=p.id, marks=pytest.mark.xfail(strict=True, reason="K-938")) for p in _ONE_STACK],
    pytest.param(_T5, id="t5"),
])
def test_no_unused_layers(lunar, build):
    model = build()
    model(tokens(2, 5, V))
    assert waiting_layers(model) == []


def _old_state(model):
    """Return the state of a model as saved before F7.10b, with the layers it never used."""
    state = model.state_dict()
    net = state["transformer"]
    if isinstance(model, nlp.BERT):
        net["dec_pos_encoding"] = unused_layer("PositionalEncoding")
        net["linear"] = unused_layer("Dense")
        return state
    net["enc_pos_encoding"] = unused_layer("PositionalEncoding")
    for i, block in enumerate(model.transformer.decoderblock):
        layers = net["decoderblock"][str(i)]
        layers["cross_attn"] = unused_layer("MultiHeadAttention", attention=unused_layer("ScaledDotProductAttention"))
        layers["norm2"] = unused_layer(type(block.norm1).__name__)
    return state


def _outputs(model, x):
    out = predict(model, x)
    return {"": out} if isinstance(out, Tensor) else out


def _assert_same_output(model, x, expected):
    out = _outputs(model, x)
    assert out.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(out[name].data, value.data)


@pytest.mark.parametrize("build", _ONE_STACK)
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("strict", [True, False])
def test_state_with_unused_layers(lunar, build, warm, strict):
    source, x = build(), tokens(2, 5, V)
    expected = _outputs(source, x)
    target = build()
    if warm:
        predict(target, x)
    assert target.load_state_dict(_old_state(source), strict=strict) == ([], [])
    _assert_same_output(target, x, expected)


@pytest.mark.xfail(strict=True, reason="K-938")
@pytest.mark.parametrize("name,weight", [("dec_pos_encoding", "P"), ("linear", "W")])
@pytest.mark.parametrize("warm", [False, True])
def test_bert_weights_of_unused_layers(lunar, name, weight, warm):
    source, target, x = _BERT(), _BERT(), tokens(2, 5, V)
    source(x)
    if warm:
        target(x)
    state = _old_state(source)
    state["transformer"][name][weight] = Parameter(np.ones((V, 8))).state_dict()
    with pytest.raises(KeyError, match=f"transformer.{name}"):
        target.load_state_dict(state)
    assert target.load_state_dict(state, strict=False) == ([], [f"transformer.{name}"])


# ------------------------------------------------------------------
# The weight shared by the BERT embedding and its MLM head (F7.10b)
# ------------------------------------------------------------------

_COPIES = ["transformer.enc_embedding", "transformer.dec_embedding", "mlm_head.3"]
_K935 = pytest.mark.xfail(strict=True, reason="K-935")
# A new model, one whose embedding exists but not its projection, and a used one.
_STAGES = ["new", "hidden", "warm"]


def _bert_pair(stage, **kwargs):
    x = tokens(2, 5, V)
    source, target = _BERT(**kwargs), _BERT(**kwargs)
    source(x)
    _scatter(source)
    if stage != "new":
        target(x, return_hidden=stage == "hidden")
    return source, target, x


def _layer(state, path):
    for name in path.split("."):
        state = state[name]
    return state


def _assert_tied(model):
    net = model.transformer
    assert model.mlm_head[-1].W is net.enc_embedding.W is net.dec_embedding.W
    assert model.mlm_head[-1].b is not None


@pytest.mark.parametrize("stage", [pytest.param("new", marks=_K935), pytest.param("hidden", marks=_K935), "warm"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("change", ["value", "setting"])
def test_bert_conflicting_copies(lunar, stage, strict, change):
    source, target, _ = _bert_pair(stage)
    state = source.state_dict()
    weight = state["mlm_head"]["3"]["W"]
    if change == "value":
        weight["master_data"][0, 0] += 1
    else:
        weight["frozen"] = True
    before = target.state_dict()
    with pytest.raises(ValueError, match="Conflicting") as error:
        target.load_state_dict(state, strict=strict)
    assert "mlm_head.3.W" in str(error.value)
    assert any(f"{path}.W" in str(error.value) for path in _COPIES[:2])
    np.testing.assert_equal(target.state_dict(), before)


@pytest.mark.parametrize("stage", _STAGES)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("nsp", [True, False])
def test_bert_equal_copies(lunar, stage, strict, nsp):
    source, target, x = _bert_pair(stage, use_nsp_head=nsp)
    source.mlm_head[-1].W.lr_scale = 0.5
    state = source.state_dict()
    saved = source.state_dict()
    assert target.load_state_dict(state, strict=strict) == ([], [])
    np.testing.assert_equal(state, saved)
    _assert_same_output(target, x, _outputs(source, x))
    _assert_tied(target)
    assert target.mlm_head[-1].W.lr_scale == 0.5


@pytest.mark.parametrize("stage", [pytest.param("new", marks=_K935), pytest.param("hidden", marks=_K935), "warm"])
@pytest.mark.parametrize("removed", [_COPIES[:2], _COPIES[2:]], ids=["projection", "embedding"])
def test_bert_one_copy(lunar, stage, removed):
    source, target, x = _bert_pair(stage)
    expected = _outputs(source, x)
    state = source.state_dict()
    for path in removed:
        del _layer(state, path)["W"]
    missing = [f"{path}.W" for path in removed]
    before = target.state_dict()
    with pytest.raises(KeyError) as error:
        target.load_state_dict(state)
    assert all(path in str(error.value) for path in missing)
    np.testing.assert_equal(target.state_dict(), before)
    report = target.load_state_dict(state, strict=False)
    assert (sorted(report[0]), report[1]) == (sorted(missing), [])
    _assert_same_output(target, x, expected)
    _assert_tied(target)


@pytest.mark.parametrize("stage", [pytest.param("new", marks=_K935), pytest.param("hidden", marks=_K935), "warm"])
@pytest.mark.parametrize("whole", [False, True])
def test_bert_projection_without_embeddings(lunar, stage, whole):
    # The state has no entry of either embedding, or nothing of the encoder at all.
    source, target, x = _bert_pair(stage)
    state = source.state_dict()
    if whole:
        del state["transformer"]
        missing = ["transformer"]
    else:
        del state["transformer"]["enc_embedding"], state["transformer"]["dec_embedding"]
        missing = sorted(_COPIES[:2])
    with pytest.raises(KeyError):
        target.load_state_dict(state)
    report = target.load_state_dict(state, strict=False)
    assert (sorted(report[0]), report[1]) == (missing, [])
    out = _outputs(target, x)
    _assert_tied(target)
    np.testing.assert_array_equal(target.transformer.enc_embedding.W.data, source.mlm_head[-1].W.data)
    if not whole:
        np.testing.assert_array_equal(out["mlm_logits"].data, _outputs(source, x)["mlm_logits"].data)


@pytest.mark.parametrize("stage", ["new", "warm"])
def test_bert_embedding_without_head(lunar, stage):
    source, target, x = _bert_pair(stage)
    state = source.state_dict()
    del state["mlm_head"]
    assert target.load_state_dict(state, strict=False) == (["mlm_head"], [])
    target(x)
    _assert_tied(target)
    np.testing.assert_array_equal(target.mlm_head[-1].W.data, source.transformer.enc_embedding.W.data)


def test_bert_state_before_projection(lunar):
    # A model that only returned hidden states has no projection to save.
    x = tokens(2, 5, V)
    source, target = _BERT(), _BERT()
    source(x, return_hidden=True)
    assert target.load_state_dict(source.state_dict()) == ([], [])
    np.testing.assert_array_equal(target(x, return_hidden=True).data, source(x, return_hidden=True).data)
    target(x)
    _assert_tied(target)


@pytest.mark.parametrize("stage", ["new", "warm"])
def test_bert_partial_state_without_mlm(lunar, stage):
    source, target, x = _bert_pair(stage, use_mlm_head=False)
    state = source.state_dict()
    del state["transformer"]["dec_embedding"]
    with pytest.raises(KeyError, match="dec_embedding"):
        target.load_state_dict(state)
    assert target.load_state_dict(state, strict=False) == (["transformer.dec_embedding"], [])
    _assert_same_output(target, x, _outputs(source, x))
