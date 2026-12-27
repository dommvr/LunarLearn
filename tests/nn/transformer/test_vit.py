"""ViT (Dosovitskiy et al., eqs. 1-4) and the extra DeiT token against CPU torch."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn.layers import LayerNorm
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.transformer import VisionTransformer
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.nn.transformer.test_positional_bias import _alibi, _rotate
from tests.train.models.zoo_checks import waiting_layers


class _Weights:
    """One torch leaf per parameter, including shared parameters."""

    def __init__(self, model):
        self.leaves = {id(p): to_torch(p, requires_grad=True) for p in model.parameters()}

    def __call__(self, p):
        return self.leaves[id(p)]

    def linear(self, x, layer):
        bias = self(layer.b).reshape(-1) if layer.b is not None else None
        return F.linear(x, self(layer.W), bias)

    def norm(self, x, layer):
        return F.layer_norm(x, (x.size(-1),), self(layer.W), self(layer.b))


def _compare(model, x, actual, reference):
    w = _Weights(model)
    tx = to_torch(x, requires_grad=True)
    expected = reference(tx, w)
    device = backend.get_device()
    assert actual.device == device and actual.dtype == backend.DTYPE
    assert_close_torch(actual, expected)
    # A nonuniform cotangent distinguishes tokens even after layer normalization.
    grad = np.random.randn(*actual.shape).astype(actual.dtype) / actual.size ** 0.5
    actual.backward(backend.xp.asarray(grad))
    expected.backward(to_torch(grad))
    assert_close_torch(x.grad, tx.grad)
    for p in model.parameters():
        assert backend.device_of(p.data) == device
        assert w(p).grad is not None and p.grad is not None
        assert_close_torch(p.grad, w(p).grad)
    return expected.detach()


def _vit(**kwargs):
    return VisionTransformer(img_size=6, patch_size=2, n_classes=3, d_model=8, n_heads=2,
                             n_layers=2, ff_dim=13, **kwargs)


def _outputs(model, x, distill):
    cls, dist = model(x)
    assert (dist is not None) == distill
    return ops.concatenate([cls, dist], axis=-1) if distill else cls


def _reference(model, x, w, distill, head, shared, mode):
    batch = x.size(0)
    patches = F.unfold(x, 2, stride=2).transpose(1, 2)
    patches = w.norm(w.linear(patches, model.patch_emb.projection), model.patch_emb.norm)
    tokens = [model.cls_encoding.cls_token]
    if distill:
        tokens.append(model.cls_encoding.dist_token)
    x = torch.cat([w(p).expand(batch, 1, 8) for p in tokens] + [patches], dim=1)
    if mode == "learnable":
        x = x + w(model.pos_encoding.P)[:x.size(1)]
    elif mode == "sinusoidal":
        angles = torch.arange(x.size(1), dtype=x.dtype)[:, None] / (10000 ** (torch.arange(4, dtype=x.dtype) / 4))
        x = x + torch.stack([angles.sin(), angles.cos()], -1).flatten(1)

    for i in range(2):
        block = model.encoder[i]
        if shared:
            assert block.block is model.encoder[0].block
            block = block.block
        att = block.mhattention
        z = w.norm(x, block.norm1) if shared else x
        q, k, v = [(z @ w(p)).unflatten(-1, (2, 4)).transpose(1, 2) for p in (att.Wq, att.Wk, att.Wv)]
        bias = None
        if mode == "rotary":
            q, k = _rotate(q, 0), _rotate(k, 0)
        elif mode == "alibi":
            bias = _alibi(2, x.size(1), x.size(1)).to(x)
        elif mode == "relative":
            table = w(att.attention.rel_bias)
            pos = torch.arange(x.size(1))
            bias = table[:, table.size(1)//2 + pos[:, None] - pos]
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).flatten(2)
        scale = 0.7 if shared else 1.0
        x = x + scale * (context @ w(att.Wo))
        if not shared:
            x = w.norm(x, block.norm1)
        z = w.norm(x, block.norm2) if shared else x
        ff = block.feedforward
        z = w.linear(z, ff.dense1)
        z = F.gelu(z, approximate="tanh") if shared else F.relu(z)
        x = x + scale * w.linear(z, ff.dense2)
        if not shared:
            x = w.norm(x, block.norm2)

    heads = [model.cls_head, model.dist_head] if distill else [model.cls_head]
    return torch.cat([w.linear(w.norm(x[:, i], h[0]), h[1]) if head else x[:, i]
                      for i, h in enumerate(heads)], dim=-1)


@pytest.mark.parametrize("distill,head,shared,mode", [
    (False, False, False, "learnable"), (True, True, False, "learnable"),
    (False, False, False, "relative"), (False, True, False, "rotary"), (True, True, False, "alibi"),
    (True, False, True, "sinusoidal"), (False, True, True, "none"),
])
# K-514 follows on GPU with sinusoidal positions.
def test_vit(ops_backend, distill, head, shared, mode):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")

    def make():
        model = _vit(distillation=distill, use_output_head=head, enc_share_weights=shared,
                     norm_position="pre" if shared else "post", res_scale=0.7 if shared else 1.,
                     ff_activation="gelu" if shared else "relu", pos_mode=mode,
                     norm=LayerNorm, attention=ScaledDotProductAttention, keep_prob=0.8)
        model.eval()
        return model

    model = make()
    for batch, side in [(1, 6), (3, 6 if mode in ("learnable", "sinusoidal") else 4)]:
        model.zero_grad()
        x = Tensor(np.random.randn(batch, 2, side, side), requires_grad=True)
        actual = _outputs(model, x, distill)
        expected = _compare(model, x, actual, lambda tx, w: _reference(model, tx, w, distill, head, shared, mode))
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(_outputs(fresh, x, distill), expected)


@pytest.mark.parametrize("mode", ["learnable", "sinusoidal"])
@pytest.mark.parametrize("h,w", [(4, 4), (6, 4), (8, 8)])
def test_fixed_position_grid(lunar, mode, h, w):
    model = _vit(pos_mode=mode)
    with backend.no_grad(), pytest.raises(ValueError, match=rf"{h}x{w}.*img_size=6"):
        model(Tensor(np.ones((1, 2, h, w))))


@pytest.mark.parametrize("mode", ["none", "rotary", "alibi"])
def test_variable_position_grid(ops_backend, mode):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    model = _vit(pos_mode=mode, use_output_head=True)
    for batch, side in [(2, 4), (1, 8)]:
        model.zero_grad()
        x = Tensor(np.random.randn(batch, 2, side, side), requires_grad=True)
        _compare(model, x, _outputs(model, x, False),
                 lambda tx, w: _reference(model, tx, w, False, True, False, mode))


def test_token_settings(lunar):
    model = _vit(distillation=True)
    for layer, name in [(model.cls_encoding, "cls_token"), (model.cls_encoding, "dist_token"),
                        (model.pos_encoding, "P")]:
        layer.set_param(name, frozen=True, decay_exempt=True, lr_scale=0.25)
    model.pos_encoding(model.cls_encoding(model.patch_emb(Tensor(np.ones((1, 2, 6, 6))))))
    for p in (model.cls_encoding.cls_token, model.cls_encoding.dist_token, model.pos_encoding.P):
        assert p.frozen and p.decay_exempt and p.lr_scale == 0.25


def _overfit(model, predict):
    x = Tensor(np.random.randn(3, 2, 8, 8))
    labels = Tensor(np.arange(3), dtype=np.int64)
    optimizer = Adam(learning_rate=0.01)
    for _ in range(80):
        model.zero_grad()
        logits = predict(model, x)
        loss = CrossEntropy()(logits, labels)
        loss.backward()
        optimizer.step(model.parameters())
    assert loss.item() < 0.05
    np.testing.assert_array_equal(logits.data.argmax(-1), labels.data)


def _autocast(model, predict):
    from lunarlearn.amp import amp

    x = Tensor(np.random.randn(2, 2, 8, 8), requires_grad=True)
    expected = predict(model, x)
    backend.set_mixed_precision(True)
    with amp.autocast():
        logits = predict(model, x)
    assert logits.device == "gpu" and logits.dtype == np.float16
    assert_close_torch(logits, expected, atol=0.015, rtol=0.01)
    logits.backward(backend.xp.ones_like(logits.data))
    for p in [x, *model.parameters()]:
        assert p.grad is not None and backend.xp.isfinite(p.grad).all()


def _classifier():
    return VisionTransformer(img_size=8, patch_size=2, d_model=8, n_heads=2, n_layers=2,
                             ff_dim=16, n_classes=3, use_output_head=True)


@pytest.mark.slow
def test_vit_overfit(lunar):
    _overfit(_classifier(), lambda m, x: m(x)[0])


@pytest.mark.gpu
@pytest.mark.parametrize("ops_backend", ["gpu"], indirect=True)
def test_vit_autocast(ops_backend):
    ops_backend.set_dtype("float32")
    _autocast(_classifier(), lambda m, x: m(x)[0])


@pytest.mark.parametrize("mode", ["sinusoidal", "learnable", "rotary", "alibi", "relative", "none"])
def test_no_unused_layers(lunar, mode):
    model = _vit(pos_mode=mode)
    model(Tensor(np.random.randn(2, 3, 6, 6)))
    assert waiting_layers(model) == []
