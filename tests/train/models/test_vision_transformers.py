"""ViT and DeiT against torch, with timm and torchvision parameter counts."""

from functools import partial
from inspect import signature

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.train.models import vision
from tests.nn.transformer.test_vit import _compare
from tests.train.models.zoo_checks import check_devices, check_restore, check_training, image, predict


_TINY = dict(img_size=6, patch_size=2, d_model=8, n_heads=2, n_layers=2, ff_dim=13, n_classes=5)
_SMALL = [
    pytest.param(partial(vision.VIT_B16, **_TINY), (3, 3, 6, 6), id="vit",
                 marks=pytest.mark.xfail(strict=True, reason="K-910"),
                 ),
    pytest.param(partial(vision.DeiT, **_TINY), (3, 3, 6, 6), id="deit",
                 marks=pytest.mark.xfail(strict=True, reason="K-908"),
                 ),
    pytest.param(partial(vision.Swin, patch_size=2, n_classes=5, embed_dim=8, depths=(2, 1),
                         num_heads=(2, 4), window_size=2), (3, 3, 8, 8), id="swin"),
]


@pytest.mark.parametrize("build,shape", _SMALL)
def test_training_and_restore(lunar, build, shape):
    check_training(build, shape, 5)
    check_restore(build, shape)


@pytest.mark.gpu
@pytest.mark.parametrize("build,shape", _SMALL)
def test_cpu_and_gpu(lunar, gpu, build, shape):
    check_devices(build, shape)


@pytest.mark.parametrize("build,kwargs", [
    (vision.VIT_B16, dict(img_size=15)),
    (vision.VIT_B16, dict(norm_position="middle")),
    (vision.DeiT, dict(patch_size=0)),
    (vision.DeiT, dict(n_layers=0)),
    (vision.DeiT, dict(ff_dim=0)),
    (vision.Swin, dict(depths=(1, 2))),
    (vision.Swin, dict(depths=(1, 0), num_heads=(2, 4))),
    (vision.Swin, dict(num_heads=(3, 5, 12, 24))),
    (vision.Swin, dict(window_size=0)),
    (vision.Swin, dict(mlp_ratio=0)),
])
@pytest.mark.xfail(strict=True, reason="K-910")
def test_invalid_arguments(lunar, build, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        build(**kwargs)


@pytest.mark.xfail(strict=True, reason="K-035")
def test_swin_defaults(lunar):
    for name in ("depths", "num_heads"):
        assert isinstance(signature(vision.Swin).parameters[name].default, tuple)


def _vit_count(vit):
    patch = vit.patch_emb
    d = patch.emb_dim
    total = (3 * patch.patch_size**2 + patch.projection.bias + 2 * (patch.norm is not None)) * d
    total += (1 + vit.distillation + vit.pos_encoding.max_len) * d
    for block in vit.encoder:
        hidden = block.feedforward.dense1.nodes
        total += 4 * (d + block.mhattention.bias) * d + 4 * d
        total += (d + 1) * hidden + (hidden + 1) * d
    # Distillation adds a classifier, sharing the class token's normalization.
    total += 2 * d + (d + 1) * vit.cls_head[1].nodes
    if vit.distillation:
        assert vit.dist_head[0] is vit.cls_head[0]
        total += (d + 1) * vit.dist_head[1].nodes
    return total


def _swin_count(swin):
    patch = swin.patch_embed
    d = swin.embed_dim
    total = (3 * patch.patch_size**2 + patch.proj.bias + 2) * d
    for i, (depth, heads) in enumerate(zip(swin.depths, swin.num_heads, strict=True)):
        if i:
            # Merge four neighbors, normalize 4d features, then reduce to 2d.
            total += 8 * d + 4 * d * (2 * d)
            d *= 2
        hidden = int(d * swin.mlp_ratio)
        attention = 4 * (d + 1) * d + heads * (2 * swin.window_size - 1)**2
        total += depth * (attention + 4 * d + (d + 1) * hidden + (hidden + 1) * d)
    return total + 2 * d + (d + 1) * swin.head.nodes


@pytest.mark.parametrize("build,count", [
    (vision.VIT_B16, 86_567_656),
    (vision.DeiT, 86_567_656),
    (partial(vision.DeiTBase, distillation=False), 86_567_656),
    (vision.DeiTBase, 87_338_192),
    (vision.DeiTSmall, 22_050_664),
])
@pytest.mark.xfail(strict=True, reason="K-908")
def test_vit_count(lunar, build, count):
    vit = build().vit
    assert vit.img_size == 224 and vit.patch_emb.patch_size == 16
    assert _vit_count(vit) == count


@pytest.mark.parametrize("build,count", [(vision.SwinSmall, 49_606_258), (vision.SwinBase, 87_768_224)])
@pytest.mark.xfail(strict=True, reason="K-527")
def test_swin_count(lunar, build, count):
    assert _swin_count(build().swin) == count


@pytest.mark.xfail(strict=True, reason="K-525")
def test_swin_patch_bias(lunar):
    assert _swin_count(vision.Swin().swin) == 28_288_354


@pytest.mark.slow
@pytest.mark.parametrize("build,count", [
    pytest.param(vision.DeiTTiny, 5_717_416,
                 marks=pytest.mark.xfail(strict=True, reason="K-908"),
                 ),
    pytest.param(vision.SwinTiny, 28_288_354,
                 marks=pytest.mark.xfail(strict=True, reason="K-527"),
                 ),
])
def test_imagenet(lunar, build, count):
    backend.set_dtype("float32")
    model = build()
    logits = predict(model, image(1, 3, 224, 224))
    assert logits.shape == (1, 1000) and np.isfinite(logits.data).all()
    formula = _vit_count(model.vit) if build is vision.DeiTTiny else _swin_count(model.swin)
    assert model.count_parameters() == formula == count


# K-528 follows K-527.
@pytest.mark.xfail(strict=True, reason="K-527")
def test_swin_tiny_size(lunar):
    model = vision.SwinTiny()
    with pytest.raises(ValueError, match=r"192x192.*stage 1.*grid 48x48.*window_size=7.*multiple of 224.*224x224"):
        model(image(1, 3, 192, 192))
    assert model.swin.layers is None


def _reference(vit, x, w, distill):
    # Dosovitskiy et al., eqs. 1-4. DeiT adds one token before the patches.
    patches = w.linear(F.unfold(x, 2, stride=2).transpose(1, 2), vit.patch_emb.projection)
    tokens = [vit.cls_encoding.cls_token]
    if distill:
        tokens.append(vit.cls_encoding.dist_token)
    x = torch.cat([w(p).expand(len(x), 1, 8) for p in tokens] + [patches], 1) + w(vit.pos_encoding.P)
    for block in vit.encoder:
        att = block.mhattention
        z = w.norm(x, block.norm1)
        q, k, v = [(z @ w(weight) + w(bias)).unflatten(-1, (2, 4)).transpose(1, 2)
                   for weight, bias in [(att.Wq, att.bq), (att.Wk, att.bk), (att.Wv, att.bv)]]
        context = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + context @ w(att.Wo) + w(att.bo)
        ff = block.feedforward
        z = w.linear(w.norm(x, block.norm2), ff.dense1)
        x = x + w.linear(F.gelu(z, approximate="tanh"), ff.dense2)
    x = w.norm(x, vit.cls_head[0])
    cls = w.linear(x[:, 0], vit.cls_head[1])
    if distill:
        return torch.cat([cls, w.linear(x[:, 1], vit.dist_head[1])], -1)
    return cls


# K-908 follows the duplicate keyword error in VIT_B16.
@pytest.mark.parametrize("build", [
    pytest.param(vision.VIT_B16,
                 marks=pytest.mark.xfail(strict=True, reason="K-910"),
                 ),
    pytest.param(vision.DeiT,
                 marks=pytest.mark.xfail(strict=True, reason="K-908"),
                 ),
])
@pytest.mark.parametrize("distill", [False, True])
def test_vit_torch(lunar, build, distill):
    model = build(**_TINY, distillation=distill)
    x = Tensor(np.random.randn(2, 3, 6, 6), requires_grad=True)
    model(x)
    vit = model.vit
    assert vit.patch_emb.norm is None and vit.patch_emb.projection.b is not None
    assert model.count_parameters() == _vit_count(vit)
    for name, p in model.named_parameters():
        if name.split(".")[-1] in {"b", "bq", "bk", "bv", "bo"}:
            p.data[...] = np.random.randn(*p.shape) / 5
    output = model(x)
    if distill:
        assert isinstance(output, tuple) and len(output) == 2
        output = ops.concatenate(output, axis=-1)
    expected = _compare(model, x, output, lambda tx, w: _reference(vit, tx, w, distill))
    if distill:
        cls, dist = expected.chunk(2, dim=-1)
        expected = (cls + dist) / 2
    clone = build(**_TINY, distillation=distill)
    assert clone.load_state_dict(model.state_dict()) == ([], [])
    np.testing.assert_array_equal(predict(clone, x).data, predict(model, x).data)
    np.testing.assert_allclose(predict(model, x).data, expected.numpy(), rtol=1e-10, atol=1e-11)


@pytest.mark.xfail(strict=True, reason="K-910")
def test_vit_options(lunar):
    model = vision.VIT_B16(**_TINY, use_output_head=False, enc_share_weights=True,
                           bias=False, patch_norm=True, patch_bias=False, pos_mode="none")
    x = image(2, 3, 4, 6)
    features = model(x)
    raw, dist = model.vit(x)
    assert features.shape == (2, 8) and dist is None
    np.testing.assert_array_equal(features.data, raw.data)
    assert model.vit.patch_emb.norm is not None and model.vit.patch_emb.projection.b is None
    assert model.vit.encoder[0].block.mhattention.bq is None
