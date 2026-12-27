"""End-to-end token models, tied gradients, padding and training."""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import lunarlearn
from lunarlearn.core import Parameter, Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import LayerNorm, RMSNorm
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.transformer.test_blocks import _check, _copy_affine, _torch_block
from tests.train.models.zoo_checks import unused_layer, waiting_layers


def _model(kind, **kwargs):
    return Transformer(d_model=8, n_heads=2, vocab_size=17, max_len=12, n_enc_layers=2,
                       n_dec_layers=1, ff_dim=13, encoder_only=kind == "encoder",
                       decoder_only=kind == "decoder", **kwargs)


def _ids(values):
    return Tensor(np.asarray(values), dtype=backend.xp.int64)


def _tied(model):
    weight = model.enc_embedding.W
    assert isinstance(weight, Parameter) and weight.shape == (17, 8)
    assert model.dec_embedding.W is model.linear.W is weight
    assert sum(p is weight for p in model.parameters()) == 1
    assert isinstance(model.linear.b, Parameter) and model.linear.b.shape == (1, 17)


def _reference(model, kind, src, tgt, padding, head):
    # Separate leaves expose both contributions to the tied gradient.
    lookup = to_torch(model.enc_embedding.W, requires_grad=True)
    projection = lookup.detach().clone().requires_grad_()
    pairs = []

    def embed(ids, positions):
        p = to_torch(positions.P, requires_grad=True)
        pairs.append((positions.P, p))
        return F.embedding(ids, lookup, padding_idx=padding) + p[:ids.size(1)]

    source = to_torch(src)
    src_pad = source == padding if padding is not None else None
    if kind != "decoder":
        x = embed(source, model.enc_pos_encoding)
        for block in model.encoderblock:
            ref = _torch_block(block, True, 0.7, pairs)
            x = ref(x, src_key_padding_mask=src_pad)
    if kind != "encoder":
        tokens = source if kind == "decoder" else to_torch(tgt)
        y = embed(tokens, model.dec_pos_encoding)
        blocked = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool).triu(1)
        pad = tokens == padding if padding is not None else None
        ref = _torch_block(model.decoderblock[0], True, 0.7, pairs,
                           decoder=kind == "both", causal_only=kind == "decoder")
        if kind == "both":
            x = ref(y, x, tgt_mask=blocked, tgt_key_padding_mask=pad, memory_key_padding_mask=src_pad)
        else:
            x = ref(y, src_mask=blocked, src_key_padding_mask=pad)
    if head:
        norm, dense = torch.nn.LayerNorm(8).to(x), torch.nn.Linear(8, 8).to(x)
        _copy_affine(model.out_head[0], norm, pairs)
        _copy_affine(model.out_head[1], dense, pairs)
        x = F.relu(dense(norm(x)))
    bias = to_torch(model.linear.b, requires_grad=True)
    pairs.append((model.linear.b, bias))
    return F.linear(x, projection, bias.flatten()), pairs, lookup, projection


# After construction: K-404 (decoder), K-413 (masks), K-269 (projection),
# K-412 (logits) and K-453 (padding gradient).
@pytest.mark.parametrize("kind, ops_backend", [
    pytest.param("encoder", "cpu"),
    pytest.param("encoder", "gpu", marks=[pytest.mark.gpu]),
    pytest.param("decoder", "cpu"),
    pytest.param("decoder", "gpu", marks=[pytest.mark.gpu]),
    pytest.param("both", "cpu"),
    pytest.param("both", "gpu", marks=[pytest.mark.gpu]),
], indirect=["ops_backend"])
@pytest.mark.parametrize("padding", [None, 0])
def test_transformer(ops_backend, kind, padding):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    head = padding is None

    def make():
        return _model(kind, padding_idx=padding, norm_position="pre", res_scale=0.7, use_output_head=head)

    model = make()
    for source, target in [([[1, 0, 3, 4], [3, 2, 0, 0]], [[2, 3, 0], [1, 0, 4]]), ([[2]], [[3, 1]])]:
        src = _ids(source)
        tgt = _ids(target) if kind == "both" else None
        model.zero_grad()
        out, attn, cache = model(src, tgt)
        assert attn is None and not cache
        _tied(model)
        expected, pairs, lookup, projection = _reference(model, kind, src, tgt, padding, head)
        weight = model.linear.W
        _check(out, expected, pairs, model, shared=weight)
        assert_close_torch(weight.grad, lookup.grad + projection.grad)
        assert model.linear.b.grad.any()
        if padding is not None:
            assert not lookup.grad[padding].any() and projection.grad[padding].any()
            assert_close_torch(weight.grad[padding], projection.grad[padding])
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(src, tgt)[0], expected)
    _tied(fresh)


def test_encoder_return(lunar):
    model = _model("encoder")
    src = _ids([[1, 3, 4]])
    plain = model.encoder(src)
    assert isinstance(plain, Tensor)
    out, weights = model.encoder(src, return_attn=True)
    assert_close_torch(out, plain)
    assert len(weights) == 2
    assert all(w.shape == (1, 2, 3, 3) for w in weights)


def test_shared_encoder(lunar):
    def make():
        return _model("encoder", enc_share_weights=True)

    model = make()
    src = _ids([[3, 1, 4]])
    out, weights = model.encoder(src, return_attn=True)
    assert len(weights) == 2
    first, second = model.encoderblock
    params = {id(p) for p in first.parameters()}
    assert len(params) == 12
    assert params == {id(p) for p in second.parameters()}
    assert len(model.encoderblock.parameters()) == len(params)
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh.encoder(src, return_attn=True)[0], out)


# K-413 is hidden behind construction and projection (also K-404 for decoder-only).
@pytest.mark.parametrize("kind", [
    pytest.param("encoder"),
    pytest.param("decoder"),
    pytest.param("both"),
])
def test_padding_isolation(lunar, kind):
    model = _model(kind, padding_idx=0)
    src = _ids([[1, 0, 2, 3]])
    tgt = _ids([[2, 1, 0, 3]]) if kind == "both" else None
    out, weights, _ = model(src, tgt, return_attn=True)
    if kind != "decoder":
        for attn in weights["enc_attn"]:
            assert not attn.data[..., 1].any()
    if kind != "encoder":
        attn = weights["dec_attn"][0]
        assert not attn["self"].data[..., 2 if tgt is not None else 1].any()
        assert not np.triu(attn["self"].data, 1).any()
        if tgt is not None:
            assert not attn["cross"].data[..., 1].any()
            assert attn["cross"].data[..., 2].all()
    # Move padding to a different ID but preserve the output projection.
    changed = _ids([[1, 6, 2, 3]])
    changed_tgt = _ids([[2, 1, 6, 3]]) if tgt is not None else None
    other = model(changed, changed_tgt, pad_idx=6)[0]
    valid = [0, 1, 3] if tgt is not None else [0, 2, 3]
    assert_close_torch(out[:, valid], other[:, valid])


def test_exclusive_modes(lunar):
    with pytest.raises(ValueError):
        Transformer(encoder_only=True, decoder_only=True)(_ids([[1]]))


# K-412 becomes visible once the tied projection works.
def test_initial_logits(lunar):
    model = Transformer(d_model=16, n_heads=2, vocab_size=257, n_enc_layers=1, ff_dim=23, encoder_only=True)
    src = _ids(np.random.randint(257, size=(8, 10)))
    labels = _ids(np.random.randint(257, size=(8, 10)))
    logits = model(src)[0]
    hidden, _ = model.encoder(src, return_attn=True)
    expected = F.linear(to_torch(hidden), to_torch(model.enc_embedding.W), to_torch(model.linear.b).flatten())
    assert_close_torch(logits, expected)
    loss = CrossEntropy(eps=0)(logits, labels)
    assert_close_torch(loss, F.cross_entropy(expected.transpose(1, 2), to_torch(labels)))
    # Unit-variance logits add roughly 1/2 nat to the uniform baseline.
    assert abs(loss.item() - math.log(257)) < 0.8


def _text():
    text = "luna luna!"
    return _ids([[ord(c) % 17 for c in part] for part in (text[:-1], text[1:])])


# Both text tests also exercise K-404, K-269 and K-412 (GPU also K-413).
@pytest.mark.slow
def test_overfit_text(lunar):
    model = _model("decoder")
    tokens = _text()
    optimizer = Adam(learning_rate=0.03)
    for _ in range(80):
        model.zero_grad()
        logits = model(tokens[:1])[0]
        loss = CrossEntropy()(logits, tokens[1:])
        loss.backward()
        optimizer.step(model.parameters())
    assert loss.item() < 0.05
    np.testing.assert_array_equal(logits.data.argmax(-1), tokens.data[1:])


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_text_autocast(ops_backend):
    from lunarlearn.amp import amp

    ops_backend.set_dtype("float32")
    model = _model("decoder")
    tokens = _text()
    expected = model(tokens[:1])[0]
    ops_backend.set_mixed_precision(True)
    with amp.autocast():
        logits = model(tokens[:1])[0]
        loss = CrossEntropy()(logits, tokens[1:])
    assert logits.device == "gpu" and logits.dtype == np.float16
    assert_close_torch(logits, expected, atol=0.015, rtol=0.01)
    loss.backward()
    for p in model.parameters():
        assert ops_backend.xp.isfinite(p.grad).all()


# K-404, K-269 and K-411 precede K-469 for absolute positions.
@pytest.mark.parametrize("mode", ["none", "learnable", "sinusoidal"])
def test_model_cache(lunar, mode):
    model = _model("decoder", pos_mode=mode)
    tokens = _ids([[1, 2, 4, 3]])
    full = model(tokens)[0]
    cache = None
    for i in range(4):
        step, weights, cache = model(tokens[:, i:i+1], cache=cache, use_cache=True, return_attn=True)
        assert len(cache) == 1
        assert weights["dec_attn"][0]["self"].shape[-1] == i + 1
        assert_close_torch(step, full[:, i:i+1])


def test_model_settings(lunar):
    model = _model("encoder")
    for child, name in [(model.enc_embedding, "W"), (model.enc_pos_encoding, "P")]:
        child.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.25)
    model.encoder(_ids([[1, 2]]), return_attn=True)
    for p in (model.enc_embedding.W, model.enc_pos_encoding.P):
        assert p.frozen and p.decay_exempt and p.lr_scale == 0.25


# F3.11N-C: chunks longer than one token after a prefix need causal rows offset by the prefix
# and the key padding of every earlier chunk. Single-token steps without padding see neither.
@pytest.mark.parametrize("ops_backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)], indirect=True)
@pytest.mark.parametrize("kind", ["decoder", "both"])
@pytest.mark.parametrize("mode", ["learnable", "rotary"])
def test_model_cache_padded_chunks(ops_backend, kind, mode):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    model = _model(kind, padding_idx=0, pos_mode=mode)
    src = _ids([[3, 5, 0, 0], [4, 1, 9, 8]])
    tokens = _ids([[0, 0, 3, 5, 7, 2], [4, 0, 9, 8, 0, 6]])
    context = (src,) if kind == "both" else ()
    full = model(*context, tokens)[0]
    cache, start = None, 0
    for size in [2, 1, 3]:
        step, _, cache = model(*context, tokens[:, start:start + size], cache=cache, use_cache=True)
        assert cache[0]["self"][0].shape[2] == start + size
        assert_close_torch(step, full[:, start:start + size])
        start += size


@pytest.mark.parametrize("decoder_only,shared", [(True, False), (False, False), (False, True)])
def test_transformer_relative_max_len(lunar, decoder_only, shared):
    def make():
        return Transformer(d_model=8, n_heads=2, vocab_size=17, max_len=8, pos_mode="relative",
                           n_enc_layers=2, n_dec_layers=2, ff_dim=13, decoder_only=decoder_only,
                           enc_share_weights=shared)

    def inputs(length):
        src = _ids([list(range(1, length + 1))])
        return src, None if decoder_only else _ids([list(range(length, 0, -1))])

    model = make()
    model(*inputs(3))
    heads = [layer.self_attn for layer in model.decoderblock]
    if not decoder_only:
        heads.extend((layer.block if shared else layer).mhattention for layer in model.encoderblock)
    for mha in heads:
        table = mha.attention.rel_bias
        assert table.shape == (2, 15)
        # Nonzero biases distinguish restored tables from newly initialized ones.
        table.data[...] = np.random.randn(2, 15)

    fresh = make()
    fresh.load_state_dict(model.state_dict())
    for length in (3, 8):
        args = inputs(length)
        np.testing.assert_array_equal(fresh(*args)[0].data, model(*args)[0].data)


@pytest.mark.parametrize("ops_backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)], indirect=True)
def test_causal_kernel_source(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    model = _model("both", attention=CausalScaledDotProductAttention)
    target = _ids([[1, 4, 6, 2]])
    logits, attn, _ = model(_ids([[3, 5, 9, 8]]), target, return_attn=True)
    other = model(_ids([[3, 5, 9, 7]]), target)[0]
    # The first target position already sees the last source token.
    assert (abs(logits - other).numpy()[0, 0] > 1e-4).any()
    assert (attn["dec_attn"][0]["cross"].numpy() > 0).all()
    # Later target tokens stay hidden.
    changed = model(_ids([[3, 5, 9, 8]]), _ids([[1, 4, 6, 3]]))[0].numpy()
    np.testing.assert_array_equal(changed[:, :3], logits.numpy()[:, :3])
    assert (changed[:, 3] != logits.numpy()[:, 3]).any()


@pytest.mark.parametrize("ops_backend", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)], indirect=True)
@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("mode", ["learnable", "rotary"])
def test_causal_kernel_source_cache(ops_backend, size, mode):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    model = _model("both", attention=CausalScaledDotProductAttention, padding_idx=0, pos_mode=mode)
    src = _ids([[3, 5, 9, 0, 0], [4, 1, 9, 8, 2]])
    tokens = _ids([[2, 7, 3, 5, 7, 2], [4, 1, 9, 8, 3, 6]])
    # The same weights with an ordinary kernel, whose mask is already causal for the
    # target, give the reference. Only the encoder must keep the causal kernel.
    plain = _model("both", padding_idx=0, pos_mode=mode)
    full = model(src, tokens)[0]
    plain.encoderblock = model.encoderblock
    plain(src, tokens)
    for p, q in zip(plain.parameters(), model.parameters(), strict=True):
        p.data[...] = q.data
    assert_close_torch(full, plain(src, tokens)[0])
    cache = None
    for start in range(0, 6, size):
        step, _, cache = model(src, tokens[:, start:start + size], cache=cache, use_cache=True)
        assert_close_torch(step, full[:, start:start + size])


# ------------------------------------------------------------------
# Only layers that the mode uses (F7.10b)
# ------------------------------------------------------------------

_POSITIONS = ["sinusoidal", "learnable", "rotary", "alibi", "relative", "none"]


@pytest.mark.parametrize("kind", ["both", "encoder", "decoder"])
@pytest.mark.parametrize("mode", _POSITIONS)
@pytest.mark.parametrize("options", [
    dict(norm=LayerNorm, norm_position="post"),
    dict(norm=RMSNorm, norm_position="pre", final_norm=True, tie_weights=False),
    dict(norm=LayerNorm, norm_position="pre", use_output_head=True, enc_share_weights=True),
], ids=["post", "rms", "head"])
def test_no_unused_layers(lunar, kind, mode, options):
    model = _model(kind, pos_mode=mode, **options)
    args = (_ids([[3, 5, 1]]),) + ((_ids([[2, 4]]),) if kind == "both" else ())
    model(*args)
    assert waiting_layers(model) == []


def _single_stack(kind):
    """Return a used one-stack model and the state that it saved before F7.10b."""
    model = _model(kind, padding_idx=0)
    model(_ids([[3, 5, 1]]))
    state = model.state_dict()
    if kind == "encoder":
        state["dec_pos_encoding"] = unused_layer("PositionalEncoding")
    else:
        state["enc_pos_encoding"] = unused_layer("PositionalEncoding")
        for i in range(len(model.decoderblock)):
            kernel = unused_layer("ScaledDotProductAttention")
            state["decoderblock"][str(i)]["cross_attn"] = unused_layer("MultiHeadAttention", attention=kernel)
            state["decoderblock"][str(i)]["norm2"] = unused_layer("LayerNorm")
    return model, state


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("strict", [True, False])
def test_state_with_unused_layers(lunar, tmp_path, kind, warm, strict):
    source, state = _single_stack(kind)
    lunarlearn.save(state, tmp_path / "state")
    ids = _ids([[3, 5, 1, 0]])
    # The loader also accepts a scalar setting as an array without axes.
    arrays = {**state}
    for name in ("enc_pos_encoding", "dec_pos_encoding"):
        arrays[name] = {key: np.array(value) if isinstance(value, (bool, float)) else value
                        for key, value in state[name].items()}
    for saved in (state, lunarlearn.load(tmp_path / "state"), arrays):
        target = _model(kind, padding_idx=0)
        if warm:
            target(ids)
        assert target.load_state_dict(saved, strict=strict) == ([], [])
        np.testing.assert_array_equal(target(ids)[0].data, source(ids)[0].data)


@pytest.mark.parametrize("kind,path,weight", [
    ("encoder", "dec_pos_encoding", "P"),
    ("decoder", "enc_pos_encoding", "P"),
    ("decoder", "decoderblock.0.cross_attn", "Wq"),
    ("decoder", "decoderblock.0.norm2", "W"),
])
@pytest.mark.parametrize("warm", [False, True])
def test_weights_of_unused_layers(lunar, kind, path, weight, warm):
    # Weights would be lost, so they are reported before the first forward pass too.
    _, state = _single_stack(kind)
    layer = state
    for name in path.split("."):
        layer = layer[name]
    layer[weight] = Parameter(np.ones((2, 8))).state_dict()
    target = _model(kind, padding_idx=0)
    if warm:
        target(_ids([[3, 5, 1]]))
    before = target.state_dict()
    with pytest.raises(KeyError, match=path):
        target.load_state_dict(state)
    np.testing.assert_equal(target.state_dict(), before)
    assert target.load_state_dict(state, strict=False) == ([], [path])
