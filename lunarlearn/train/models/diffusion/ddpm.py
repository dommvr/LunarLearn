from numbers import Integral, Real

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import BaseLayer, BatchNorm2D
from lunarlearn.train.models.segmentation import UNet
from lunarlearn.core import Tensor, ops


def _steps(T):
    if isinstance(T, bool) or not isinstance(T, Integral) or T < 1:
        raise ValueError(f"T must be a positive integer, got {T!r}")
    return int(T)


def _indices(t, device):
    values = t.data if isinstance(t, Tensor) else t
    values = backend.to_device(values, device)
    xp = backend.get_array_module(values)
    return values.astype(xp.int64, copy=False)


class DiffusionSchedule:
    """Precompute a linear beta schedule and reverse posterior variances.

    Args:
        T (int): Number of steps indexed from zero (default 1000).
        beta_start (float): First noise variance (default 1e-4).
        beta_end (float): Last noise variance for T > 1 (default 0.02).

    Raises:
        ValueError: If T is not a positive integer or a beta is outside (0, 1).
    """
    def __init__(self, T=1000, beta_start=1e-4, beta_end=2e-2):
        xp = backend.xp
        self.T = T = _steps(T)
        for name, value in (("beta_start", beta_start), ("beta_end", beta_end)):
            if not isinstance(value, Real) or not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")

        self.betas = xp.linspace(beta_start, beta_end, T, dtype=backend.DTYPE)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = xp.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = xp.concatenate(
            [xp.array([1.0], dtype=backend.DTYPE), self.alphas_cumprod[:-1]],
            axis=0
        )

        self.sqrt_alphas_cumprod = xp.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = xp.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_inv_alphas = xp.sqrt(1.0 / self.alphas)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def _validate_steps(self, t):
        # Read the batch once, before integer conversion can hide fractional steps.
        values = backend.to_device(t.data if isinstance(t, Tensor) else t, "cpu")
        valid = (values >= 0) & (values < self.T) & (values == np.trunc(values))
        if not valid.all():
            raise ValueError(f"t must contain integers in [0, {self.T}), got {values[~valid][0]}")

    def _gather(self, arr, indices, x):
        """Select one coefficient per example and broadcast over all feature axes."""
        values = backend.to_device(arr, x.device)[indices]
        return values.astype(x.dtype, copy=False).reshape((x.shape[0],) + (1,) * (x.ndim - 1))

    def q_sample(self, x0: Tensor, t, noise: Tensor) -> Tensor:
        """Diffuse clean samples as sqrt(bar_alpha) * x0 + sqrt(1 - bar_alpha) * noise.

        Args:
            x0 (Tensor): Clean batch (N, ...).
            t (Tensor or array): Step indices (N,) in [0, T).
            noise (Tensor): Standard normal draws shaped like x0.

        Returns:
            Tensor: Noisy batch of the same shape.

        Raises:
            ValueError: If any step is nonintegral or outside [0, T).
        """
        self._validate_steps(t)
        return self._q_sample(x0, _indices(t, x0.device), noise)

    def _q_sample(self, x0, indices, noise):
        signal = self._gather(self.sqrt_alphas_cumprod, indices, x0)
        scale = self._gather(self.sqrt_one_minus_alphas_cumprod, indices, x0)
        return x0 * signal + noise * scale

    def p_mean_variance(self, model, x_t: Tensor, t):
        """Compute the reverse Gaussian parameters (Ho et al., 2020, Eq. 11).

        Args:
            model (callable): Noise predictor taking (x_t, t).
            x_t (Tensor): Noisy batch (N, ...).
            t (Tensor or array): Step indices (N,) in [0, T).

        Returns:
            tuple: Mean tensor shaped like x_t and posterior variance array
            shaped (N, 1, ..., 1), with one singleton per feature axis.

        Raises:
            ValueError: If any step is nonintegral or outside [0, T).
        """
        self._validate_steps(t)
        return self._p_mean_variance(model, x_t, t)

    def _p_mean_variance(self, model, x_t, t):
        eps = model(x_t, t)
        indices = _indices(t, x_t.device)
        beta = self._gather(self.betas, indices, x_t)
        inv = self._gather(self.sqrt_inv_alphas, indices, x_t)
        scale = self._gather(self.sqrt_one_minus_alphas_cumprod, indices, x_t)
        mean = (x_t - eps * (beta / scale)) * inv
        return mean, self._gather(self.posterior_variance, indices, x_t)

    def p_sample(self, model, x_t: Tensor, t) -> Tensor:
        """Draw one reverse step, returning the mean alone for rows at step zero.

        Args:
            model (callable): Noise predictor taking (x_t, t).
            x_t (Tensor): Noisy batch (N, ...).
            t (Tensor or array): Step indices (N,) in [0, T).

        Returns:
            Tensor: Previous batch with the same shape and device as x_t.

        Raises:
            ValueError: If any step is nonintegral or outside [0, T).
        """
        # p_mean_variance validates t before invoking the predictor.
        mean, var = self.p_mean_variance(model, x_t, t)
        return self._draw(x_t, _indices(t, x_t.device), mean, var)

    def _draw(self, x_t, indices, mean, var):
        xp = backend.get_array_module(x_t.data)
        active = (indices != 0).reshape(var.shape)
        noise = xp.random.randn(*x_t.shape).astype(x_t.dtype)
        return mean + noise * (xp.sqrt(var) * active)


class TimeChannel(BaseLayer):
    """Append a constant image channel with time t / max(T - 1, 1).

    Args:
        T (int): Number of diffusion steps.

    Raises:
        ValueError: If T is not a positive integer.
    """
    def __init__(self, T: int):
        super().__init__(trainable=False)
        self.T = _steps(T)

    def initialize(self, input_shape):
        """Defer spatial dimensions to the image received by forward."""
        self.output_shape = None

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Map images (B, C, H, W) and times (B,) to images (B, C+1, H, W)."""
        xp = backend.get_array_module(x.data)
        B, _, H, W = x.shape
        # The sole step of a one-step schedule has normalized time zero.
        times = t.data if isinstance(t, Tensor) else t
        normalized = backend.to_device(times, x.device).astype(x.dtype) / max(self.T - 1, 1)
        channel = xp.broadcast_to(normalized.reshape(B, 1, 1, 1), (B, 1, H, W))
        t_map = Tensor(channel, dtype=x.dtype, device=x.device)
        return ops.concatenate([x, t_map], axis=1)


class UNetEpsPredictor(Module):
    """Predict image noise with a time-conditioned U-Net and linear output.

    Args:
        in_channels (int): Image channels (default 3).
        filters (int): Initial U-Net width (default 64).
        depth (int): Number of downsampling stages (default 4).
        mode (str): Upsampling mode (default "bilinear").
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default "relu").
        T (int): Number of diffusion steps (default 1000).

    Raises:
        ValueError: For invalid U-Net options or a nonpositive or noninteger T.
    """
    def __init__(self,
                 in_channels=3,
                 filters=64,
                 depth=4,
                 mode="bilinear",
                 norm_layer=BatchNorm2D,
                 activation="relu",
                 T=1000):
        super().__init__()

        # time channel mapper
        self.time_channel = TimeChannel(T=T)

        # UNet: num_classes = in_channels, final_activation = linear
        # so output shape = (B, in_channels, H, W), no squash
        self.unet = UNet(
            num_classes=in_channels,
            filters=filters,
            depth=depth,
            mode=mode,
            norm_layer=norm_layer,
            activation=activation,
            final_activation="linear",  # important: no sigmoid/softmax
            pretrained=False
        )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Predict noise shaped like x (N, C, H, W) for time indices t (N,)."""
        x_tc = self.time_channel(x, t)
        eps = self.unet(x_tc)
        return eps


class DDPM(Module):
    """Train a noise predictor and sample with a Gaussian reverse process.

    Args:
        eps_model (Module): Maps a noisy batch (N, ...) and integer times (N,)
            to predicted noise with the same shape as the batch.
        schedule (DiffusionSchedule): Forward and reverse coefficients.
    """
    def __init__(self,
                 eps_model: Module,
                 schedule: DiffusionSchedule):
        super().__init__()
        self.eps_model = eps_model
        self.schedule = schedule

    def forward(self, x0: Tensor) -> Tensor:
        """Return scalar mean squared noise error for clean samples x0 (N, ...).

        Each example receives an independent uniform step in [0, T) and
        standard normal noise. The mean includes all batch and feature axes.
        """
        xp = backend.get_array_module(x0.data)
        B = x0.shape[0]
        T = self.schedule.T

        t_np = xp.random.randint(0, T, size=(B,), dtype=xp.int64)
        t = Tensor(t_np, dtype=xp.int64, device=x0.device)

        noise_np = xp.random.randn(*x0.shape)
        noise = Tensor(noise_np, dtype=x0.dtype, device=x0.device)

        # Internally generated indices are valid by construction, even on GPU.
        x_t = self.schedule._q_sample(x0, t_np, noise)
        eps_pred = self.eps_model(x_t, t)

        diff = eps_pred - noise
        loss = ops.mean(diff * diff)
        return loss

    def sample(self, shape) -> Tensor:
        """Draw samples by reversing the schedule in evaluation mode without gradients.

        Args:
            shape (tuple of int): Batch shape (N, ...), e.g. (N, 2) or (N, C, H, W).

        Returns:
            Tensor: Samples on the predictor's device with the requested shape.
            A predictor without weights uses the current backend.
        """
        weight = next(iter(self.eps_model.parameters()), None)
        xp = backend.xp if weight is None else backend.get_array_module(weight.data)
        device = backend.get_device() if weight is None else backend.device_of(weight.data)
        dtype = backend.DTYPE if weight is None else weight.data.dtype
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with backend.no_grad():
                x = Tensor(xp.random.randn(*shape), dtype=dtype, device=device)
                for step in reversed(range(self.schedule.T)):
                    t = Tensor(xp.full(shape[0], step, dtype=xp.int64), dtype=xp.int64, device=device)
                    # Avoid synchronizing with the host for each known step.
                    mean, var = self.schedule._p_mean_variance(self.eps_model, x, t)
                    x = self.schedule._draw(x, t.data, mean, var)
                return x
        finally:
            for module, training in modes:
                module.training = training
