"""Biased attention, gated feed-forward and vocabulary projection against CPU torch."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import RMSNorm
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.transformer import EncoderBlock, FeedForward, MultiHeadAttention
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from lunarlearn.train.finetuning.lora import LoRAParameter
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.transformer.test_transformer import _ids, _model
from tests.nn.transformer.test_vit import _compare


@pytest.fixture
def device(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    return ops_backend


class _GatedBlock(nn.Module):
    """Pre-normalized block with Shazeer's SwiGLU (2020)."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(8, eps=1e-5)
        self.self_attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.norm2 = nn.RMSNorm(8, eps=1e-5)
        self.linear1 = nn.Linear(8, 13, bias=False)
        self.linear3 = nn.Linear(8, 13, bias=False)
        self.linear2 = nn.Linear(13, 8, bias=False)

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.self_attn(z, z, z)[0]
        z = self.norm2(x)
        return x + self.linear2(F.silu(self.linear1(z)) * self.linear3(z))


def _pairs(layer, ref, gradients=False):
    """Unpack torch's fused QKV parameters or gradients into LunarLearn layout."""
    def value(p):
        return p.grad if gradients else p.detach()

    if isinstance(layer, EncoderBlock):
        ff = layer.feedforward
        for a, b in [(layer.norm1, ref.norm1), (layer.norm2, ref.norm2),
                     (ff.dense1, ref.linear1), (ff.dense2, ref.linear2)]:
            yield a.W, value(b.weight)
            if getattr(b, "bias", None) is not None:
                yield a.b, value(b.bias)
        if isinstance(ref, _GatedBlock):
            yield ff.dense3.W, value(ref.linear3.weight)
        layer, ref = layer.mhattention, ref.self_attn

    for suffix, w, b in zip("qkv", value(ref.in_proj_weight).chunk(3),
                            value(ref.in_proj_bias).chunk(3), strict=True):
        yield getattr(layer, "W" + suffix), w.T
        yield getattr(layer, "b" + suffix), b
    yield layer.Wo, value(ref.out_proj.weight).T
    yield layer.bo, value(ref.out_proj.bias)


@pytest.mark.parametrize("kind", ["self", "cross", "pre", "post", "gated"])
def test_five_sgd_steps(device, kind):
    if kind in ("self", "cross"):
        layer = MultiHeadAttention(8, 2, bias=True)
        ref = nn.MultiheadAttention(8, 2, batch_first=True, bias=True)
        att = ref
    else:
        gated = kind == "gated"
        extras = dict(norm=RMSNorm, ff_activation="swiglu") if gated else {}
        layer = EncoderBlock(8, 2, ff_layer1_nodes=13, ff_layer2_nodes=8, bias=True,
                             norm_position="pre" if gated else kind, **extras)
        ref = _GatedBlock() if gated else nn.TransformerEncoderLayer(
            8, 2, 13, dropout=0, batch_first=True, norm_first=kind == "pre")
        att = ref.self_attn
    x = Tensor(np.random.randn(2, 3, 8))
    ref.to(to_torch(x))
    # A constant key shift cancels in softmax. Check K itself in the cache test too.
    att.in_proj_bias.detach().normal_(std=0.2)
    att.out_proj.bias.detach().normal_(std=0.2)
    layer(x)
    assert {id(p) for p in layer.parameters()} == {id(p) for p, _ in _pairs(layer, ref)}
    for p, target in _pairs(layer, ref):
        p.data[...] = device.xp.asarray(target.numpy().reshape(p.shape))

    optimizer = SGD(learning_rate=0.01)
    for _ in range(5):
        layer.zero_grad()
        ref.zero_grad()
        x = Tensor(np.random.randn(2, 3, 8), requires_grad=True)
        tx = to_torch(x, requires_grad=True)
        if kind in ("self", "cross"):
            context = Tensor(np.random.randn(2, 5, 8), requires_grad=True) if kind == "cross" else None
            memory = tx if context is None else to_torch(context, requires_grad=True)
            actual = layer(x, context=context)[0]
            expected = ref(tx, memory, memory)[0]
        else:
            actual = layer(x)[0]
            expected = ref(tx)
        assert_close_torch(actual, expected)
        grad = torch.randn_like(expected) / expected.numel() ** 0.5
        actual.backward(device.xp.asarray(grad.numpy()))
        expected.backward(grad)
        assert_close_torch(x.grad, tx.grad)
        if kind == "cross":
            assert_close_torch(context.grad, memory.grad)
        for p, target in _pairs(layer, ref, gradients=True):
            assert_close_torch(p.grad, target.reshape(p.shape))
        optimizer.step(layer.parameters())
        with torch.no_grad():
            for param in ref.parameters():
                param.add_(param.grad, alpha=-0.01)
        for p, target in _pairs(layer, ref):
            assert_close_torch(p, target.reshape(p.shape))


@pytest.mark.parametrize("cross", [False, True])
def test_grouped_bias_cache(device, cross):
    layer = MultiHeadAttention(8, 4, n_kv_heads=2, bias=True)
    x = Tensor(np.random.randn(2, 3, 8), requires_grad=True)
    context = Tensor(np.random.randn(2, 5, 8)) if cross else None
    layer(x)
    for b in (layer.bq, layer.bk, layer.bv, layer.bo):
        b.data[...] = device.xp.asarray(np.random.randn(*b.shape))
    mask = None if cross else Tensor(np.tri(3))
    full, _, cache = layer(x, context=context, mask=mask, use_cache=True)

    def reference(tx, w):
        source = to_torch(context) if cross else tx
        q = (tx @ w(layer.Wq) + w(layer.bq)).unflatten(-1, (4, 2)).transpose(1, 2)
        kv = []
        for weight, bias, stored in [(layer.Wk, layer.bk, cache[0]), (layer.Wv, layer.bv, cache[1])]:
            z = (source @ w(weight) + w(bias)).unflatten(-1, (2, 2)).transpose(1, 2)
            assert_close_torch(stored, z)
            kv.append(z.repeat_interleave(2, dim=1))
        out = F.scaled_dot_product_attention(q, *kv, is_causal=not cross)
        return out.transpose(1, 2).flatten(2) @ w(layer.Wo) + w(layer.bo)

    _compare(layer, x, full, reference)
    past = None
    for i in range(3):
        step, _, past = layer(x[:, i:i+1], context=context, use_cache=True, cache=past)
        assert_close_torch(step, full[:, i:i+1])
        for a, b in zip(past, cache, strict=True):
            assert_close_torch(a, b if cross else b[:, :, :i+1])


def test_swiglu(lunar):
    layer = FeedForward(13, 5, ff_activation="swiglu", keep_prob=1)
    x = Tensor(np.random.randn(2, 3, 8), requires_grad=True)
    out = layer(x)
    assert sum(p.data.size for p in layer.parameters()) == 13 * (8 + 8 + 5)

    def reference(tx, w):
        return F.linear(F.silu(F.linear(tx, w(layer.dense1.W))) * F.linear(tx, w(layer.dense3.W)),
                        w(layer.dense2.W))

    _compare(layer, x, out, reference)


def test_rms_output_head(lunar):
    model = _model("both", norm=RMSNorm, use_output_head=True)
    src, tgt = _ids([[1, 2, 4]]), _ids([[5, 2]])
    result = model(src, tgt)[0]
    assert isinstance(model.out_head[0], RMSNorm)
    assert len(model.out_head) == 2
    assert result.shape == (1, 2, 17)
    result.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_exclusive_heads(lunar):
    with pytest.raises(ValueError, match="final_norm"):
        _model("decoder", use_output_head=True, final_norm=True)


@pytest.mark.parametrize("tied,output_bias", [(False, False), (False, True), (True, False), (True, True)])
def test_decoder_projection(device, tied, output_bias):
    def make():
        return _model("decoder", pos_mode="none", bias=True, n_kv_heads=1, norm=RMSNorm,
                      norm_position="pre", ff_activation="swiglu", final_norm=True,
                      tie_weights=tied, output_bias=output_bias, attention=CausalScaledDotProductAttention)

    model = make()
    ids = _ids([[1, 3, 2, 7], [5, 4, 4, 1]])
    for _ in range(2):
        model.zero_grad()
        logits = model(ids)[0]
        logits.backward(device.xp.asarray(np.random.randn(*logits.shape) * 0.01, dtype=logits.dtype))
        assert all(p.grad is not None for p in model.parameters())
        SGD().step(model.parameters())
    model.eval()
    full = model(ids)[0]
    # One KV head of width four, two residual scales and a final RMS scale.
    count = (8 + 1) * (8 + 4 + 4 + 8) + 3 * 8 * 13 + 3 * 8
    count += (2 - tied) * 17 * 8 + output_bias * 17
    assert sum(p.data.size for p in model.parameters()) == count
    assert (model.linear.b is not None) == output_bias
    hidden = model.decoder(ids, mask=Tensor(np.tri(4)))[0]
    normed = F.rms_norm(to_torch(hidden), (8,), to_torch(model.out_head.W), eps=1e-5)
    b = to_torch(model.linear.b).flatten() if output_bias else None
    assert_close_torch(full, F.linear(normed, to_torch(model.linear.W), b))
    fresh = make()
    assert fresh.load_state_dict(model.state_dict()) == ([], [])
    assert fresh.linear.W is None
    assert_close_torch(fresh(ids)[0], full, atol=0, rtol=0)
    for net in (model, fresh):
        assert (net.linear.W is net.enc_embedding.W) == tied
        assert net.enc_embedding.W is net.dec_embedding.W
    cache = None
    for i in range(4):
        step, _, cache = fresh(ids[:, i:i+1], cache=cache, use_cache=True)
        assert_close_torch(step, full[:, i:i+1])


@pytest.mark.parametrize("shared", [False, True])
def test_two_stacks(device, shared):
    def make():
        return _model("both", enc_share_weights=shared, bias=True, final_norm=True, tie_weights=False)

    model = make()
    src, tgt = _ids([[1, 2, 3, 4]]), _ids([[5, 3, 2]])
    model(src, tgt)
    dec = model.decoderblock[0]
    enc = model.encoderblock[0]
    for layer in (dec.cross_attn, dec.self_attn, (enc.block if shared else enc).mhattention):
        for b in (layer.bq, layer.bk, layer.bv, layer.bo):
            b.data[...] = device.xp.asarray(np.random.randn(*b.shape))
    model.eval()
    full = model(src, tgt)[0]
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(src, tgt)[0], full, atol=0, rtol=0)
    cache = None
    for i in range(3):
        step, _, cache = fresh(src, tgt[:, i:i+1], use_cache=True, cache=cache)
        assert_close_torch(step, full[:, i:i+1])


def test_default_decoder_draws(lunar):
    # Reproduce the original initialization order, including Dense before tying.
    rng = np.random.RandomState(42)
    np.random.seed(42)
    model = _model("decoder", pos_mode="rotary")
    model(_ids([[1, 2, 3]]))
    block = model.decoderblock[0]
    np.testing.assert_array_equal(model.enc_embedding.W.data, rng.randn(17, 8) * (1 / np.sqrt(8)))
    for p in (block.self_attn.Wq, block.self_attn.Wk, block.self_attn.Wv, block.self_attn.Wo):
        np.testing.assert_array_equal(p.data, rng.randn(8, 8) * 8 ** -0.5)
    for shape in [(13, 8), (8, 13), (17, 8)]:
        rng.randn(*shape)
    np.testing.assert_array_equal(np.random.randn(8), rng.randn(8))


def test_independent_output(lunar):
    def make():
        return _model("encoder", tie_weights=False, output_bias=False, pos_mode="none")

    model = make()
    ids = _ids([[1, 2, 4]])
    model(ids)
    model.linear.W.data[...] = np.random.randn(17, 8)
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    # Pending state must also survive a second save before materialization.
    restored = make()
    restored.load_state_dict(fresh.state_dict())
    result = restored(ids)[0]
    hidden = to_torch(model.encoder(ids))
    weight = to_torch(model.linear.W, requires_grad=True)
    expected = F.linear(hidden, weight)
    assert_close_torch(result, expected)
    expected.sum().backward()
    result.sum().backward()
    assert_close_torch(restored.linear.W.grad, weight.grad)
    assert restored.linear.W is not restored.enc_embedding.W


@pytest.mark.gpu
def test_decoder_from_cpu(lunar, gpu):
    def make():
        return _model("decoder", bias=True, norm=RMSNorm, norm_position="pre",
                      ff_activation="swiglu", n_kv_heads=1, pos_mode="rotary",
                      final_norm=True, output_bias=False, tie_weights=False,
                      attention=CausalScaledDotProductAttention)

    tokens = [[2, 1, 4, 3]]
    cpu = make()
    expected = to_torch(cpu(_ids(tokens))[0])
    state = cpu.state_dict()
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    model = make()
    model.load_state_dict(state)
    ids = _ids(tokens)
    assert_close_torch(model(ids)[0], expected)
    lunar.set_mixed_precision(True)
    with amp.autocast():
        logits = model(ids)[0]
        _, _, cache = model(ids[:, :2], use_cache=True)
        suffix = model(ids[:, 2:], cache=cache, use_cache=True)[0]
    assert logits.dtype == np.float16
    assert_close_torch(logits, expected, atol=0.01, rtol=0.01)
    assert_close_torch(suffix, expected[:, 2:], atol=0.01, rtol=0.01)
    logits.sum().backward()
    assert all(gpu.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("kind", ["encoder", "both"])
def test_final_norm_other_stacks(device, kind):
    model = _model(kind, final_norm=True)
    src, tgt = _ids([[1, 2, 4]]), _ids([[5, 2]])
    args = (src,) if kind == "encoder" else (src, tgt)
    model(*args)
    # Unequal scales and offsets distinguish the final norm from the last block's norm.
    for p in (model.out_head.W, model.out_head.b, model.linear.b):
        p.data[...] = device.xp.asarray(np.random.randn(*p.shape))
    hidden = model.encoder(src)
    if kind == "both":
        hidden = model.decoder(tgt, mask=Tensor(np.tri(2)), context=hidden)[0]
    normed = F.layer_norm(to_torch(hidden), (8,), to_torch(model.out_head.W), to_torch(model.out_head.b), eps=1e-5)
    expected = F.linear(normed, to_torch(model.enc_embedding.W), to_torch(model.linear.b).flatten())
    assert_close_torch(model(*args)[0], expected)


def test_swiglu_dense_head(device):
    # The optional head has one projection, so it uses swish without a gate.
    model = _model("encoder", ff_activation="swiglu", use_output_head=True)
    ids = _ids([[1, 2, 4]])
    model(ids)
    norm, dense = model.out_head
    dense.b.data[...] = device.xp.asarray(np.random.randn(*dense.b.shape))
    normed = F.layer_norm(to_torch(model.encoder(ids)), (8,), to_torch(norm.W), to_torch(norm.b), eps=1e-5)
    hidden = F.silu(F.linear(normed, to_torch(dense.W), to_torch(dense.b).flatten()))
    expected = F.linear(hidden, to_torch(model.enc_embedding.W), to_torch(model.linear.b).flatten())
    assert_close_torch(model(ids)[0], expected)


def test_lora_with_bias(device):
    # B starts at zero (Hu et al., 2021), so wrapping a biased projection must not change the output.
    layer = MultiHeadAttention(8, 2, bias=True)
    x = Tensor(np.random.randn(2, 3, 8))
    layer(x)
    ref = nn.MultiheadAttention(8, 2, batch_first=True, bias=True).to(to_torch(x))
    ref.in_proj_bias.detach().normal_()
    ref.out_proj.bias.detach().normal_()
    for p, target in _pairs(layer, ref):
        p.data[...] = device.xp.asarray(target.numpy().reshape(p.shape))
    for name in ("Wq", "Wk", "Wv", "Wo"):
        setattr(layer, name, LoRAParameter(getattr(layer, name), rank=2))
    tx = to_torch(x)
    assert_close_torch(layer(x)[0], ref(tx, tx, tx)[0])
