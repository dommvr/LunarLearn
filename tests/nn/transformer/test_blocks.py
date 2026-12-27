"""Residual branches and incremental decoding against CPU PyTorch."""

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import LayerNorm, RMSNorm
from lunarlearn.nn.transformer import DecoderBlock, EncoderBlock, FeedForward, MultiHeadAttention
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.train.models.zoo_checks import waiting_layers


@pytest.fixture
def device(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    return ops_backend.get_device()


def _copy_affine(layer, ref, pairs):
    for p, target in [(layer.W, ref.weight), (layer.b, ref.bias)]:
        target.detach().copy_(to_torch(p).reshape_as(target))
        pairs.append((p, target))


def _copy_attention(layer, ref, pairs):
    # LunarLearn projects x @ W, torch packs the transposed Q/K/V matrices.
    weights = [layer.Wq, layer.Wk, layer.Wv]
    ref.in_proj_weight.detach().copy_(torch.cat([to_torch(p).T for p in weights]))
    ref.out_proj.weight.detach().copy_(to_torch(layer.Wo).T)
    ref.in_proj_bias.detach().zero_()
    ref.out_proj.bias.detach().zero_()
    pairs.append((weights, ref.in_proj_weight))
    pairs.append(([layer.Wo], ref.out_proj.weight))


def _torch_block(block, pre, scale, pairs, *, decoder=False, causal_only=False):
    cls = nn.TransformerDecoderLayer if decoder else nn.TransformerEncoderLayer
    ff = block.feedforward
    ref = cls(8, 2, 13, dropout=0, batch_first=True, norm_first=pre,
              dtype=to_torch(ff.dense1.W).dtype)
    _copy_affine(ff.dense1, ref.linear1, pairs)
    _copy_affine(ff.dense2, ref.linear2, pairs)
    _copy_attention(block.self_attn if decoder or causal_only else block.mhattention, ref.self_attn, pairs)
    if decoder:
        _copy_attention(block.cross_attn, ref.multihead_attn, pairs)
    norms = [block.norm1, block.norm3] if causal_only else [block.norm1, block.norm2]
    if decoder:
        norms.append(block.norm3)
    for i, norm in enumerate(norms, 1):
        _copy_affine(norm, getattr(ref, f"norm{i}"), pairs)
        # Each numbered dropout sits immediately before the residual addition.
        getattr(ref, f"dropout{i}").register_forward_hook(lambda module, args, out: out * scale)
    return ref


def _check(out, expected, pairs, layer, shared=None):
    assert out.device == backend.get_device()
    assert_close_torch(out, expected)
    grad = np.random.randn(*out.shape).astype(out.dtype)
    out.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    checked = set()
    for param, ref in pairs:
        if isinstance(param, list):
            gradients = [g.T for g in ref.grad.chunk(len(param))]
            for p, g in zip(param, gradients, strict=True):
                assert_close_torch(p.grad, g)
                checked.add(id(p))
        else:
            assert_close_torch(param.grad, ref.grad.reshape(param.shape))
            checked.add(id(param))
    for p in layer.parameters():
        assert p is shared or id(p) in checked
        assert backend.device_of(p.data) == out.device


@pytest.mark.parametrize("decoder", [False, True])
@pytest.mark.parametrize("position", ["pre", "post"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("scale", [1., 0.37])
def test_block(device, decoder, position, masked, scale):
    def make():
        cls = DecoderBlock if decoder else EncoderBlock
        return cls(8, 2, ff_layer1_nodes=13, ff_layer2_nodes=8, norm_position=position, res_scale=scale)

    layer = make()
    for batch, length in [(2, 4), (1, 1)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(batch, length, 8), requires_grad=True)
        tx = to_torch(x, requires_grad=True)
        pairs = [(x, tx)]
        kwargs = {"mask": Tensor(np.tri(length)) if masked else None, "return_attn": True}
        blocked = torch.ones(length, length, dtype=torch.bool).triu(1) if masked else None
        if decoder:
            memory = Tensor(np.random.randn(batch, 5, 8), requires_grad=True)
            kwargs["context"] = memory
            tm = to_torch(memory, requires_grad=True)
            pairs.append((memory, tm))
        out, attn, *_ = layer(x, **kwargs)
        ref = _torch_block(layer, position == "pre", scale, pairs, decoder=decoder)
        if decoder:
            expected = ref(tx, tm, tgt_mask=blocked)
            assert attn["cross"].shape == (batch, 2, length, 5)
            attn = attn["self"]
        else:
            expected = ref(tx, src_mask=blocked)
        assert attn.shape == (batch, 2, length, length)
        _check(out, expected, pairs, layer)
    fresh = make()
    fresh.load_state_dict(layer.state_dict())
    assert_close_torch(fresh(x, **kwargs)[0], expected)


def test_feedforward(device):
    def make():
        return FeedForward(13, 5, activation="tanh", keep_prob=0.6)

    layer = make()
    layer.eval()
    for batch, length in [(2, 4), (1, 1)]:
        layer.zero_grad()
        x = Tensor(np.random.randn(batch, length, 8), requires_grad=True)
        out = layer(x)
        tx = to_torch(x, requires_grad=True)
        pairs = [(x, tx)]
        ref = nn.Sequential(nn.Linear(8, 13), nn.Tanh(), nn.Linear(13, 5)).to(tx)
        _copy_affine(layer.dense1, ref[0], pairs)
        _copy_affine(layer.dense2, ref[2], pairs)
        _check(out, ref(tx), pairs, layer)
    fresh = make()
    fresh.load_state_dict(layer.state_dict())
    fresh.eval()
    assert_close_torch(fresh(x), out)


@pytest.mark.parametrize("cls", [EncoderBlock, DecoderBlock, FeedForward])
def test_child_settings(lunar, cls):
    layer = FeedForward(13, 8) if cls is FeedForward else cls(8, 2, ff_layer1_nodes=13, ff_layer2_nodes=8)
    children = [layer.dense1] if cls is FeedForward else [layer.norm1, layer.feedforward.dense2]
    for child in children:
        child.set_param("W", frozen=True, decay_exempt=True, lr_scale=0.25)
    layer(Tensor(np.random.randn(2, 4, 8)))
    for child in children:
        assert child.W.frozen and child.W.decay_exempt and child.W.lr_scale == 0.25


@pytest.mark.parametrize("position", ["pre", "post"])
def test_no_cross_attention(lunar, position, monkeypatch):
    layer = DecoderBlock(8, 2, ff_layer1_nodes=13, ff_layer2_nodes=8,
                         norm_position=position, use_cross_attn=False)
    if getattr(layer, "cross_attn", None) is not None:
        monkeypatch.setattr(layer.cross_attn, "forward", lambda *a, **kw: pytest.fail("cross attention called"))
    x = Tensor(np.random.randn(2, 3, 8), requires_grad=True)
    out, attn, _ = layer(x, return_attn=True)
    assert attn["cross"] is None
    tx = to_torch(x, requires_grad=True)
    pairs = [(x, tx)]
    ref = _torch_block(layer, position == "pre", 1., pairs, causal_only=True)
    _check(out, ref(tx), pairs, layer)


@pytest.mark.parametrize("mode", ["rotary", "alibi", "relative"])
def test_cross_positions(lunar, mode):
    layer = MultiHeadAttention(8, 2, pos_mode=mode)
    x = Tensor(np.random.randn(2, 4, 8))
    context = Tensor(np.random.randn(2, 6, 8))
    if mode == "relative":
        layer(context)
        table = layer.attention.rel_bias
        table.data[...] = np.random.randn(*table.shape)
    out, weights, _ = layer(x, context=context)
    shifted, _, _ = layer(x[:, 2:], context=context)
    layer.pos_mode = "none"
    plain, probs, _ = layer(x, context=context)
    assert_close_torch(out, plain)
    assert_close_torch(weights, probs)
    assert_close_torch(shifted, plain[:, 2:])


@pytest.mark.parametrize("mode", ["none", "rotary", "alibi", "relative"])
# K-466 also affects incremental cross-attention after cache separation.
def test_decoder_cache(lunar, mode):
    layer = DecoderBlock(8, 2, n_kv_heads=1, pos_mode=mode, ff_layer1_nodes=13, ff_layer2_nodes=8)
    x = Tensor(np.random.randn(2, 4, 8))
    memory = Tensor(np.random.randn(2, 6, 8))
    if mode == "relative":
        layer.self_attn(x)
        table = layer.self_attn.attention.rel_bias
        table.data[...] = np.random.randn(*table.shape)
    full, _, _ = layer(x, context=memory, mask=Tensor(np.tri(4)))
    cache = None
    for i in range(4):
        step, attn, cache = layer(x[:, i:i+1], context=memory, cache=cache, use_cache=True, return_attn=True)
        assert attn["self"].shape[-1] == i + 1
        assert attn["cross"].shape[-1] == 6
        assert_close_torch(step, full[:, i:i+1])
        assert isinstance(cache, dict) and {"self", "cross"} <= cache.keys()
        for key, length in [("self", i+1), ("cross", 6)]:
            if key == "cross" and cache[key] is None:
                continue  # D-085 also permits recomputing the context.
            k, v = cache[key]
            assert k.shape == v.shape == (2, 1, length, 4)


def test_custom_branches(lunar):
    from functools import partial

    from lunarlearn.nn.transformer.attention import FlashAttentionLike

    layer = DecoderBlock(8, 2, n_kv_heads=1, att1_keep_prob=0.8, att2_keep_prob=0.7,
                         ff_layer1_nodes=13, ff_layer2_nodes=8, ff_activation="tanh",
                         ff_keep_prob=0.6, attention=FlashAttentionLike,
                         norm=partial(LayerNorm, epsilon=0.01))
    layer.eval()
    x = Tensor(np.random.randn(2, 4, 8))
    memory = Tensor(np.random.randn(2, 6, 8))
    out = layer(x, context=memory)[0]
    assert layer.self_attn.keep_prob == 0.8 and layer.cross_attn.keep_prob == 0.7
    assert layer.feedforward.dropout.keep_prob == 0.6
    for mha in [layer.self_attn, layer.cross_attn]:
        assert isinstance(mha.attention, FlashAttentionLike)
    assert all(norm.epsilon == 0.01 for norm in (layer.norm1, layer.norm2, layer.norm3))
    assert_close_torch(layer(x, context=memory)[0], out)


@pytest.mark.parametrize("block", [EncoderBlock, DecoderBlock])
@pytest.mark.parametrize("max_len,width", [(6, 11), (None, 3)])
def test_block_relative_max_len(lunar, block, max_len, width):
    layer = block(8, 2, pos_mode="relative", max_len=max_len, ff_layer1_nodes=13, ff_layer2_nodes=8)
    x = Tensor(np.random.randn(2, 2, 8))
    if block is EncoderBlock:
        layer(x)
        mha = layer.mhattention
    else:
        layer(x, context=Tensor(np.random.randn(2, 4, 8)))
        assert layer.cross_attn.attention.rel_bias is None
        mha = layer.self_attn
    assert mha.attention.rel_bias.shape == (2, width)


@pytest.mark.parametrize("position", ["pre", "post"])
@pytest.mark.parametrize("padded", [False, True])
def test_causal_kernel_cross_attention(device, position, padded):
    # The kernel hides later target positions. The source is known in full, so
    # only its padding is hidden (Vaswani et al., 2017).
    layer = DecoderBlock(8, 2, ff_layer1_nodes=13, ff_layer2_nodes=8, norm_position=position,
                         attention=CausalScaledDotProductAttention)
    x = Tensor(np.random.randn(2, 4, 8), requires_grad=True)
    memory = Tensor(np.random.randn(2, 6, 8), requires_grad=True)
    keep = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 1, 1, 1]], dtype=bool)
    mask = (None, Tensor(keep[:, None, None])) if padded else None
    out, attn, _ = layer(x, mask=mask, context=memory, return_attn=True)
    pairs = [(x, to_torch(x, requires_grad=True)), (memory, to_torch(memory, requires_grad=True))]
    ref = _torch_block(layer, position == "pre", 1., pairs, decoder=True)
    blocked = torch.ones(4, 4, dtype=torch.bool).triu(1)
    expected = ref(pairs[0][1], pairs[1][1], tgt_mask=blocked,
                   memory_key_padding_mask=torch.from_numpy(~keep) if padded else None)
    assert not np.triu(attn["self"].numpy(), 1).any()
    _check(out, expected, pairs, layer)


@pytest.mark.parametrize("cross", [True, pytest.param(False, marks=pytest.mark.xfail(strict=True, reason="K-938"))])
@pytest.mark.parametrize("position", ["pre", "post"])
@pytest.mark.parametrize("norm", [LayerNorm, RMSNorm])
@pytest.mark.parametrize("mode", [None, "rotary", "alibi", "relative"])
def test_decoder_without_unused_layers(lunar, cross, position, norm, mode):
    layer = DecoderBlock(8, 2, pos_mode=mode, ff_layer1_nodes=13, ff_layer2_nodes=8, norm=norm,
                         norm_position=position, use_cross_attn=cross)
    layer(Tensor(np.random.randn(2, 4, 8)), context=Tensor(np.random.randn(2, 6, 8)) if cross else None)
    assert waiting_layers(layer) == []
    assert (layer.cross_attn is not None) == (layer.norm2 is not None) == cross
