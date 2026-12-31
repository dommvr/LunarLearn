"""Train an adversarial pair on eight separated planar modes."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.gans import GAN
from lunarlearn.nn.layers import Dense, LeakyReLU
from lunarlearn.nn.layers.spectralnorm import SpectralNorm
from lunarlearn.nn.optim.optimizers import Adam


@pytest.mark.slow
@pytest.mark.parametrize("r1", [
    False, pytest.param(True, marks=pytest.mark.xfail(strict=True, reason="K-894", raises=NotImplementedError)),
])
def test_eight_gaussians(lunar, r1):
    # Seeds 0, 1, 2: 8/8 modes each, 96.2%, 94.5%, 97.4% within 4 sigma.
    # Keep one run in the slow suite (about 40 s on the i5).
    seed = 0
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    angles = np.arange(8) * np.pi / 4
    centers = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sigma = 0.09  # 4 sigma < sin(pi/8), so the eight disks are disjoint.
    g = Sequential(Dense(64, "relu"), Dense(64, "relu"), Dense(2))
    if r1:
        # Seed 0, same eight disks and acceptance thresholds as the spectral baseline.
        d = Sequential(Dense(64), LeakyReLU(alpha=0.2), Dense(64), LeakyReLU(alpha=0.2), Dense(1))
        gan = GAN(
            g, d, Adam(0.001, beta1=0.0, beta2=0.9), Adam(0.002, beta1=0.0, beta2=0.9),
            loss="wasserstein", mode_gp="r1", gamma_gp=0.1, ema_decay=0.98,
        )
    else:
        d = Sequential(
            SpectralNorm(Dense(64)),
            LeakyReLU(alpha=0.2),
            SpectralNorm(Dense(64)),
            LeakyReLU(alpha=0.2),
            SpectralNorm(Dense(1)),
        )
        gan = GAN(
            g, d, Adam(0.001, beta1=0.5), Adam(0.002, beta1=0.5), gamma_gp=0, ema_decay=0.98
        )
    g(Tensor(np.ones((2, 2))))  # Isolate convergence from lazy initialization (K-897).
    for _ in range(1300 if r1 else 2500):
        real = centers[rng.integers(8, size=128)] + rng.normal(0, sigma, (128, 2))
        gan.step(Tensor(real), 2, enable_amp=False)

    samples = gan.generate(4096, 2, use_ema=True, enable_amp=False).data
    distances = np.linalg.norm(samples[:, None] - centers, axis=-1)
    counts = np.bincount(distances.argmin(1), minlength=8)
    assert (counts >= 0.02 * len(samples)).sum() >= 7, counts
    assert (distances.min(1) <= 4 * sigma).mean() >= 0.70
