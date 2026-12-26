"""Both patch projections are affine maps on flattened, non-overlapping tiles."""

import numpy as np
import pytest
from torch.nn import functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.layers import ConvPatchEmbedding, PatchEmbedding
from lunarlearn.nn.transformer import SwinTransformer, VisionTransformer
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch
from tests.nn.transformer.test_vit import _compare


@pytest.fixture
def device(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    return ops_backend


@pytest.mark.parametrize("cls", [PatchEmbedding, ConvPatchEmbedding])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.xfail(strict=True, reason="K-525")
def test_patch_bias(device, cls, norm):
    model = cls(2, 5, norm=norm, bias=True)
    x = Tensor(np.random.randn(2, 3, 4, 6), requires_grad=True)
    model(x)
    proj = model.projection if cls is PatchEmbedding else model.proj
    proj.b.data[...] = device.xp.arange(5).reshape(proj.b.shape) / 5
    assert sum(p.data.size for p in model.parameters()) == 5 * (3 * 2**2 + 1 + 2 * norm)

    def reference(tx, w):
        patches = F.unfold(tx, 2, stride=2).transpose(1, 2)
        out = F.linear(patches, w(proj.W).reshape(5, -1), w(proj.b).flatten())
        return w.norm(out, model.norm) if norm else out

    actual = model(x)
    _compare(model, x, actual, reference)
    fresh = cls(2, 5, norm=norm, bias=True)
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(fresh(x), actual, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["vit", "shared", "swin"])
@pytest.mark.xfail(strict=True, reason="K-525, K-908")
def test_patch_models(device, kind):
    def make():
        if kind == "swin":
            return SwinTransformer(2, 3, 8, (1,), (2,), 2, mlp_ratio=2, patch_bias=True)
        return VisionTransformer(4, 2, 3, 8, 2, n_layers=2, ff_dim=16, enc_share_weights=kind == "shared",
                                 bias=True, patch_bias=True, patch_norm=False, use_output_head=True)

    def logits(model):
        return model(x) if kind == "swin" else model(x)[0]

    x = Tensor(np.random.randn(2, 3, 4, 4))
    model = make()
    logits(model)
    # Patch projection, classifier with final norm, and each block's QKVO, MLP and two norms.
    count = (12 + 1) * 8 + 2 * 8 + (8 + 1) * 3
    block = 4 * (8 + 1) * 8 + (8 + 1) * 16 + (16 + 1) * 8 + 4 * 8
    if kind == "swin":
        proj = model.patch_embed.proj
        count += block + 2 * 8 + 2 * (2 * 2 - 1)**2  # Patch norm and relative biases.
    else:
        proj = model.patch_emb.projection
        assert model.patch_emb.norm is None
        count += (1 + 5) * 8 + (2 if kind == "vit" else 1) * block
    assert sum(p.data.size for p in model.parameters()) == count
    proj.b.data[...] = device.xp.arange(8).reshape(proj.b.shape) / 8
    model.eval()
    out = logits(model)
    out.sum().backward()
    assert device.xp.any(proj.b.grad)
    fresh = make()
    fresh.load_state_dict(model.state_dict())
    assert_close_torch(logits(fresh), out, rtol=0, atol=0)
