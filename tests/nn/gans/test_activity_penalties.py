"""Activity penalties (D-127) in alternating GAN updates, against PyTorch loops."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN
from lunarlearn.nn.layers import CheckpointBlock, Dense
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.nn.regularizers import Activity
from tests.helpers import assert_close_torch, to_torch
from tests.nn.gans.test_gan import _linear_pair, _sgd
from tests.nn.gans.test_ganloss import _reference

_LAM = 0.8


def _dense(net):
    return next(m for m in net.modules() if isinstance(m, Dense))


def _penalize(net):
    _dense(net).activity_regularizer = Activity(_LAM, mode="l2")


def _build(roles="GD"):
    """Return a GAN of two linear layers, penalized in the given roles, and its torch twins."""
    g, gen = _linear_pair(3, 2)
    d, disc = _linear_pair(2, 1)
    for role, net in [("G", g), ("D", d)]:
        if role in roles:
            _penalize(net)
    return GAN(g, d, SGD(0.04), SGD(0.04), use_ema=False), gen, disc


def _penalty(role, roles, *outputs):
    return sum(_LAM * y.square().mean() for y in outputs) if role in roles else 0


@pytest.mark.parametrize("d_steps", [1, 3])
@pytest.mark.parametrize("roles", ["D", "G", "GD"])
def test_penalized_sgd(lunar, roles, d_steps):
    gan, gen, disc = _build(roles)
    real = Tensor(np.random.randn(5, 2))
    x = to_torch(real)
    for seed in range(3):
        np.random.seed(seed)
        losses = gan.step(real, 3, d_steps)
        np.random.seed(seed)
        for _ in range(d_steps):
            r, f = disc(x), disc(gen(to_torch(np.random.randn(5, 3))).detach())
            d_loss, _ = _reference("vanilla", r, f)
            # Both forward passes of D leave a penalty.
            _sgd(disc, d_loss + _penalty("D", roles, r, f))
        fake = gen(to_torch(np.random.randn(5, 3)))
        _, g_loss = _reference("vanilla", disc(x), disc(fake))
        # The penalty of D also depends on G, but does not belong to this update.
        _sgd(gen, g_loss + _penalty("G", roles, fake))

        # Like Trainer, step reports the losses before regularization.
        assert losses == pytest.approx(
            {"d_loss": d_loss.item(), "g_loss": g_loss.item()}, abs=1e-11, rel=1e-11
        )
        for net, twin in [(gan.G, gen), (gan.D, disc)]:
            for p, q in zip(net.parameters(), twin.parameters(), strict=True):
                assert_close_torch(p, q.reshape(p.shape), atol=1e-11, rtol=1e-11)


def test_checkpointed_penalties(lunar):
    """D runs inside a checkpoint also in the update of G, which must ignore its penalty."""
    gan, gen, disc = _build()
    gan.G, gan.D = (Sequential(CheckpointBlock(net)) for net in (gan.G, gan.D))
    real = Tensor(np.random.randn(5, 2))
    x = to_torch(real)
    for seed in range(2):
        np.random.seed(seed)
        losses = gan.step(real, 3)
        np.random.seed(seed)
        r, f = disc(x), disc(gen(to_torch(np.random.randn(5, 3))).detach())
        d_loss, _ = _reference("vanilla", r, f)
        _sgd(disc, d_loss + _penalty("D", "GD", r, f))
        fake = gen(to_torch(np.random.randn(5, 3)))
        _, g_loss = _reference("vanilla", disc(x), disc(fake))
        _sgd(gen, g_loss + _penalty("G", "GD", fake))
        assert losses == pytest.approx(
            {"d_loss": d_loss.item(), "g_loss": g_loss.item()}, abs=1e-11, rel=1e-11
        )
        for net, twin in [(gan.G, gen), (gan.D, disc)]:
            for p, q in zip(net.parameters(), twin.parameters(), strict=True):
                assert_close_torch(p, q.reshape(p.shape), atol=1e-11, rtol=1e-11)
        assert _pending(gan) == (0, 0)


def _pending(gan):
    return len(gan.G.pop_activity_penalties()), len(gan.D.pop_activity_penalties())


def test_stale_penalties(lunar):
    real = Tensor(np.random.randn(5, 2))
    weights = []
    for stale in (False, True):
        np.random.seed(3)
        gan, *_ = _build()
        for seed in range(2):
            if stale:
                gan.D(gan.G(Tensor(np.ones((5, 3)))))
            np.random.seed(seed)
            gan.step(real, 3, d_steps=2)
            assert _pending(gan) == (0, 0)
        weights.append([p.data for net in (gan.G, gan.D) for p in net.parameters()])
    for p, q in zip(*weights, strict=True):
        np.testing.assert_array_equal(p, q)


# The second call of D scores the samples in the update of D, the third in the update of G.
@pytest.mark.parametrize("failing_call", [2, 3])
def test_interrupted_step(lunar, monkeypatch, failing_call):
    gan, *_ = _build()
    forward, calls = gan.D.forward, []

    def fail(x):
        y = forward(x)
        calls.append(y)
        if len(calls) == failing_call:
            raise RuntimeError("discriminator failed")
        return y

    monkeypatch.setattr(gan.D, "forward", fail)
    with pytest.raises(RuntimeError, match="discriminator failed"):
        gan.step(Tensor(np.ones((5, 2))), 3)
    assert _pending(gan) == (0, 0)
