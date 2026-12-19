"""Check each adversarial objective independently on real and fake scores."""

import numpy as np
import pytest
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.nn.gans import GANLoss
from tests.helpers import assert_close_torch, to_torch

_MODES = ["vanilla", "lsgan", "hinge", "wasserstein"]


def _reference(mode, real, fake):
    if mode == "vanilla":
        return F.softplus(-real).mean() + F.softplus(fake).mean(), F.softplus(-fake).mean()
    if mode == "lsgan":
        return (real - 1).square().mean() + fake.square().mean(), (fake - 1).square().mean()
    if mode == "hinge":
        return (1 - real).relu().mean() + (1 + fake).relu().mean(), -fake.mean()
    assert mode == "wasserstein"
    return fake.mean() - real.mean(), -fake.mean()


@pytest.mark.parametrize("mode", [None, *_MODES])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("role", ["discriminator", "generator", "generator-only"])
@pytest.mark.xfail(strict=True, reason="K-231")
def test_gan_loss(lunar, mode, batch, role):
    loss = GANLoss() if mode is None else GANLoss(mode=mode)
    real = lunar.Tensor([[0.3], [1.5], [-2]][:batch], requires_grad=True)
    fake = lunar.Tensor([[-0.7], [-1.5], [2.4]][:batch], requires_grad=True)
    r, f = (to_torch(x, requires_grad=True) for x in (real, fake))
    index = 0 if role == "discriminator" else 1
    actual = loss(None if role == "generator-only" else real, fake)[index]
    expected = _reference(mode or "vanilla", r, f)[index]
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    expected.backward()
    assert_close_torch(fake.grad, f.grad, rtol=1e-12, atol=1e-12)
    if role == "discriminator":
        assert_close_torch(real.grad, r.grad, rtol=1e-12, atol=1e-12)
    else:
        assert real.grad is None


@pytest.mark.xfail(strict=True, reason="K-231")
def test_unknown_gan_mode():
    with pytest.raises(ValueError, match="unknown"):
        GANLoss(mode="unknown")


@pytest.mark.gpu
@pytest.mark.parametrize("mode", _MODES)
# K-481: combining float32 reductions must preserve their precision.
@pytest.mark.xfail(strict=True, reason="K-231")
def test_gan_autocast(lunar, gpu, monkeypatch, mode):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    real = lunar.Tensor([[0.25], [2]], dtype=np.float16)
    fake = lunar.Tensor([[-0.5], [1]], dtype=np.float16)
    with amp.autocast():
        d_loss, g_loss = GANLoss(mode)(real, fake)
    expected = _reference(mode, to_torch(real).float(), to_torch(fake).float())
    for result, ref in zip((d_loss, g_loss), expected, strict=True):
        assert result.device == "gpu" and result.dtype == np.float32
        assert gpu.isfinite(result.data).all()
        assert_close_torch(result, ref)
