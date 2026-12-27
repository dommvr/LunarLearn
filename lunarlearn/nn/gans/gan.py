from contextlib import nullcontext

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.amp.loss_scaler import _read_scalars
from lunarlearn.core import ops
from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.gans.ganloss import GANLoss
from lunarlearn.nn.gans.utils import _PENALTY_MODES, _SECOND_ORDER_MESSAGE, gradient_penalty, sample_noise
from lunarlearn.nn.layers import (
    Activation,
    BatchNorm1D,
    BatchNorm2D,
    Conv2D,
    Conv2DTranspose,
    Dense,
    Flatten,
    LeakyReLU,
    Reshape,
)
from lunarlearn.nn.module import Module
from lunarlearn.train.callbacks.model_ema import ModelEMA


class Generator(Module):
    """DCGAN generator (Radford et al., 2016) producing 64x64 images.

    A dense projection of the noise z gives a (8*base, 4, 4) map. Each of four
    transposed convolutions doubles the resolution, and the first three halve the width:
    (8*base, 4, 4) -> (4*base, 8, 8) -> (2*base, 16, 16) -> (base, 32, 32)
    -> (channels, 64, 64). Batch normalization and ReLU follow every layer
    except the last, which ends with tanh. Layers before a normalization have
    no bias, because subtracting the batch mean would cancel it.

    Differences from the paper: base is 64 instead of 128, kernels are 4x4
    instead of 5x5 (a kernel divisible by the stride overlaps evenly) and
    weights use the default initializers of the layers instead of N(0, 0.02**2).

    Parameters
    ----------
    channels : int, default=3
        Number of image channels.
    base : int, default=64
        Width of the last hidden map. Other widths are its multiples.

    Raises
    ------
    ValueError
        If channels or base is not a positive integer.

    Methods
    -------
    forward(z):
        Map noise (N, z_dim) to images (N, channels, 64, 64) in [-1, 1].
        Training needs N > 1 for the first normalization.
    """

    def __init__(self, channels=3, base=64):
        super().__init__()
        self.net = ModuleList([
            Dense(base*8*4*4, bias=False), BatchNorm1D(), Activation("relu"),
            Reshape(-1, base*8, 4, 4),
            Conv2DTranspose(base*4, 4, strides=2, padding=1, bias=False), BatchNorm2D(), Activation('relu'),
            Conv2DTranspose(base*2, 4, strides=2, padding=1, bias=False), BatchNorm2D(), Activation('relu'),
            Conv2DTranspose(base, 4, strides=2, padding=1, bias=False), BatchNorm2D(), Activation('relu'),
            Conv2DTranspose(channels, 4, strides=2, padding=1), Activation('tanh')
        ])

    def forward(self, z):
        """Map noise (N, z_dim) to images (N, channels, 64, 64)."""
        return self.net(z)


class Discriminator(Module):
    """DCGAN discriminator (Radford et al., 2016) returning one raw score per image.

    Four convolutions halve the resolution and use base, 2*base, 4*base and
    8*base filters, so a 64x64 image ends as (8*base, 4, 4) before the dense
    score. LeakyReLU(0.2) follows each of them. As in the paper, batch
    normalization comes before the activation in all but the first
    convolution, and normalized convolutions have no bias.

    Differences from the paper: base is 64 instead of 128, kernels are 4x4
    instead of 5x5, weights use the default initializers of the layers, and
    the sigmoid is left out because GANLoss expects logits.

    Parameters
    ----------
    base : int, default=64
        Number of filters of the first convolution.

    Raises
    ------
    ValueError
        If base is not a positive integer.

    Methods
    -------
    forward(x):
        Map images (N, C, H, W) to scores (N, 1).
    """

    def __init__(self, base=64):
        super().__init__()
        self.net = ModuleList([
            Conv2D(base, 4, strides=2, padding=1), LeakyReLU(alpha=0.2),
            Conv2D(base*2, 4, strides=2, padding=1, bias=False), BatchNorm2D(), LeakyReLU(alpha=0.2),
            Conv2D(base*4, 4, strides=2, padding=1, bias=False), BatchNorm2D(), LeakyReLU(alpha=0.2),
            Conv2D(base*8, 4, strides=2, padding=1, bias=False), BatchNorm2D(), LeakyReLU(alpha=0.2),
            Flatten(),
            Dense(1)
        ])

    def forward(self, x):
        """Map images (N, C, H, W) to raw scores (N, 1)."""
        return self.net(x)


class GAN:
    """Train a generator G against a discriminator D with alternating updates.

    Args:
        generator (Module): G, mapping noise (N, z_dim) to samples.
        discriminator (Module): D, mapping samples to raw scores.
        g_opt (BaseOptimizer): Optimizer of G.
        d_opt (BaseOptimizer): Optimizer of D.
        loss (str): GANLoss mode: "vanilla" (default), "lsgan", "hinge" or "wasserstein".
        mode_gp (str): Gradient penalty, "r1" (default) or "standard" (WGAN-GP).
        gamma_gp (float): Penalty weight. Only 0.0 (default) is supported until F8:
            training with a penalty needs second-order derivatives. Wrap the
            layers of D in SpectralNorm to limit its slope instead. The default
            used to be 10.0. It was skipped without notice for losses other than
            "wasserstein", and there the penalty was a constant whose auxiliary
            backward pass added a wrong gradient to the weights of D.
        use_ema (bool): Track an average of the weights of G, default True.
        ema_decay (float): Coefficient d of the average in [0, 1), default 0.999.
            See ModelEMA for how to match it to the number of steps.

    Attributes:
        G_ema (ModelEMA or None): Average of G. None without use_ema and until the
            first step of G, because a lazy generator has no weights to copy before.

    Raises:
        ValueError: If loss, mode_gp, gamma_gp or ema_decay is invalid.
        NotImplementedError: If gamma_gp is positive.
    """

    def __init__(self, generator, discriminator, g_opt, d_opt, loss="vanilla", mode_gp="r1", gamma_gp=0.0, use_ema=True, ema_decay=0.999):
        if mode_gp not in _PENALTY_MODES:
            raise ValueError(f"mode_gp must be one of {_PENALTY_MODES}, got {mode_gp!r}")
        if not gamma_gp >= 0:
            raise ValueError(f"gamma_gp must be non-negative, got {gamma_gp!r}")
        if gamma_gp > 0:
            raise NotImplementedError(f"gamma_gp={gamma_gp!r}: {_SECOND_ORDER_MESSAGE}")
        if use_ema:
            ModelEMA(ema_decay)  # Reject an invalid decay before training starts.
        self.G = generator
        self.G_ema = None
        self.D = discriminator
        self.g_opt = g_opt
        self.d_opt = d_opt
        self.loss = GANLoss(mode=loss)
        self.mode_gp = mode_gp
        self.gamma_gp = gamma_gp
        self.use_ema = use_ema
        self.ema_decay = ema_decay

    def _update_ema(self):
        if self.G_ema is None:
            self.G_ema = ModelEMA(self.ema_decay)
        self.G_ema.update(self.G)

    def step(self, real_batch, z_dim, d_steps=1, distribution="normal", truncation=1.0, enable_amp=True):
        """Update D d_steps times on the same real batch, then update G once.

        Every update draws new noise. Both networks are left in training mode.

        Args:
            real_batch (Tensor): Real samples of shape (N, ...).
            z_dim (int): Number of noise features per sample.
            d_steps (int): Discriminator updates per generator update, default 1.
            distribution (str): Noise distribution, see sample_noise.
            truncation (float): Used by sample_noise for "truncated_normal".
            enable_amp (bool): Use mixed precision when it is available.

        Returns:
            dict: Python floats "d_loss" (last update of D) and "g_loss",
            without the AMP loss scale.

        Raises:
            ValueError: If d_steps is less than 1.
        """
        if d_steps < 1:
            raise ValueError(f"d_steps must be at least 1, got {d_steps!r}")
        self.G.train()
        self.D.train()
        batch_size = real_batch.shape[0]

        # === Discriminator ===
        for _ in range(d_steps):
            with amp.autocast(enabled=enable_amp):
                self.D.zero_grad()

                d_real = self.D(real_batch)
                z = sample_noise(batch_size, z_dim, truncation=truncation, distribution=distribution)
                # The samples are constants for D. Without a graph G keeps no activations,
                # while training mode still updates its BatchNorm statistics.
                with backend.no_grad():
                    fake = self.G(z)
                d_fake = self.D(fake)

                d_loss, _ = self.loss(d_real, d_fake)
                if self.gamma_gp > 0:
                    d_loss = d_loss + gradient_penalty(
                        self.D, real_batch, fake if self.mode_gp == "standard" else None,
                        gamma=self.gamma_gp, mode=self.mode_gp, enable_amp=enable_amp)
                amp.scale_loss(d_loss).backward()
                amp.step_if_ready(self.d_opt, self.D)
                amp.update_scale()

        # === Generator ===
        with amp.autocast(enabled=enable_amp):
            self.G.zero_grad()

            z = sample_noise(batch_size, z_dim, truncation=truncation, distribution=distribution)
            fake = self.G(z)
            d_fake = self.D(fake)

            _, g_loss = self.loss(None, d_fake)
            amp.scale_loss(g_loss).backward()
            amp.step_if_ready(self.g_opt, self.G)
            # step_if_ready skips the step after an overflow and records it until
            # update_scale. The record is empty when the loss was not scaled.
            _, stepped = amp.STATE.unscaled.get(id(self.G), (self.G, True))
            amp.update_scale()

        # The average counts optimizer steps, so a skipped one must not move it.
        if self.use_ema and stepped:
            self._update_ema()

        # One read of both unscaled losses, after all work is queued on the GPU.
        d_value, g_value = _read_scalars([d_loss.data, g_loss.data])
        return {"d_loss": d_value, "g_loss": g_value}

    def generate(self, n_images=64, z_dim=128, truncation=1.0, use_ema=True, to_img=False, enable_amp=True):
        """Generate samples from normal noise in evaluation mode, without a graph.

        The training mode of every layer of G is restored, also after an error.

        Args:
            n_images (int): Number of samples N, default 64.
            z_dim (int): Number of noise features the generator was trained with.
            truncation (float): Passed to sample_noise, which ignores it for normal noise.
            use_ema (bool): Use the averaged weights if they exist, default True.
            to_img (bool): Convert (N, C, H, W) samples to images, default False.
            enable_amp (bool): Use mixed precision when it is available.

        Returns:
            Tensor: Raw output of G. With to_img=True, uint8 images (N, H, W, C)
            equal to 255 * (clip(x, -1, 1) + 1) / 2 without the fractional part.
        """
        xp = backend.xp
        modes = [(module, module.training) for module in self.G.modules()]
        averaged = use_ema and self.G_ema is not None
        try:
            self.G.eval()
            with (backend.no_grad(), amp.autocast(enabled=enable_amp),
                  self.G_ema.average_weights(self.G) if averaged else nullcontext()):
                z = sample_noise(n_images, z_dim, truncation, distribution="normal")
                fake = self.G(z)

                if to_img:
                    fake = (ops.clip(fake, -1, 1) + 1) / 2
                    fake = (fake * 255).astype(xp.uint8)
                    fake = fake.transpose(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)

                return fake
        finally:
            for module, training in modes:
                module.training = training
