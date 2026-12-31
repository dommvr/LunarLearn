import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.amp import amp
from lunarlearn.nn.layers.base_layer import _activity_penalties_paused


def vanilla(d_real, d_fake):
    real_loss = ops.binary_cross_entropy_with_logits(d_real, ops.ones_like(d_real)) if d_real is not None else 0
    fake_loss = ops.binary_cross_entropy_with_logits(d_fake, ops.zeros_like(d_fake))
    d_loss = real_loss + fake_loss
    g_loss = ops.binary_cross_entropy_with_logits(d_fake, ops.ones_like(d_fake))
    return d_loss, g_loss

def lsgan(d_real, d_fake):
    real_loss = ops.mean_squared_error(d_real, ops.ones_like(d_real)) if d_real is not None else 0
    fake_loss = ops.mean_squared_error(d_fake, ops.zeros_like(d_fake))
    d_loss = real_loss + fake_loss
    g_loss = ops.mean_squared_error(d_fake, ops.ones_like(d_fake))
    return d_loss, g_loss

def hinge(d_real, d_fake):
    real_loss = ops.mean(ops.relu(1.0 - d_real)) if d_real is not None else 0
    fake_loss = ops.mean(ops.relu(1.0 + d_fake))
    d_loss = real_loss + fake_loss
    g_loss = -ops.mean(d_fake)
    return d_loss, g_loss

def wasserstein(d_real, d_fake):
    d_loss = (ops.mean(d_fake) - ops.mean(d_real)) if d_real is not None else 0
    g_loss = ops.mean(-d_fake)
    return d_loss, g_loss

def sample_noise(
    batch_size: int,
    z_dim: int,
    truncation: float = 1.0,
    distribution: str = "normal",
    dtype=None
):
    """Draw a noise tensor of shape (batch_size, z_dim).

    Args:
        batch_size (int): Number of samples.
        z_dim (int): Number of latent features per sample.
        truncation (float): Clip and scale truncated normal noise when below 1.0.
        distribution (str): 'normal' (default), 'uniform', or 'truncated_normal'.
        dtype (dtype or None): Defaults to the backend dtype.

    Raises:
        ValueError: If distribution is unsupported.
    """
    dtype = backend.DTYPE if dtype is None else dtype
    if distribution not in {"normal", "uniform", "truncated_normal"}:
        raise ValueError("distribution must be 'normal', 'uniform', or 'truncated_normal'")

    if distribution == "normal":
        z = ops.random_normal((batch_size, z_dim), dtype=dtype)

    elif distribution == "uniform":
        z = ops.random_uniform((batch_size, z_dim), -1, 1, dtype=dtype)

    elif distribution == "truncated_normal":
        z = ops.random_normal((batch_size, z_dim), dtype=dtype)
        if truncation < 1.0:
            z = ops.clip(z, -truncation, truncation)
            z = z * truncation

    return z


# ============================================================================
# Gradient penalties
# ============================================================================

_PENALTY_MODES = ("r1", "standard")


def _input_gradient(disc, x, enable_amp):
    """Differentiate the sum of scores without accumulating into parameter gradients.

    Rows are per-sample derivatives when scores are independent. BatchNorm in
    training mode mixes samples, so each row then includes cross-sample terms.
    """
    training = backend.is_grad_enabled()
    with backend.enabled_grad(), _activity_penalties_paused(), amp.autocast(enabled=enable_amp):
        # A fresh leaf isolates the penalty from the generator and the caller's data.
        x = Tensor(x.data, requires_grad=True, dtype=x.dtype, device=x.device)
        scores = disc(x).sum()
        if not training:
            # Measurements must leave the loss scaler and pending updates alone.
            return autograd.grad(scores, x)[0]
        with amp._suspend_casting():
            # Seed each score with S/N. S alone can overflow float16 at 65536.
            scaled = amp.STATE.active or amp.STATE.loss_scaled
            if scaled:
                scores = scores / x.shape[0]
            grad, = autograd.grad(amp.scale_loss(scores), x, create_graph=True)
            # Restore the derivative of the sum in master precision before the norm.
            grad = amp.unscale(grad)
            return grad * x.shape[0] if scaled else grad


def standard_penalty(disc, real, fake, gamma=10.0, enable_amp=True):
    """Compute the WGAN-GP penalty (Gulrajani et al., 2017).

    gamma * mean_i (||dD(x_i)/dx_i||_2 - 1)**2 at random points
    x_i = eps_i * real_i + (1 - eps_i) * fake_i with eps_i ~ U(0, 1).
    Differentiate the sum of scores with respect to detached samples. This
    gives per-sample gradients for independent scores. The extra forward
    collects no activity penalties but updates buffers in training mode.
    Use disc.eval() and no_grad() for a measurement without buffer updates.

    Args:
        disc (callable): Discriminator returning one score per sample.
        real (Tensor): Real samples (N, ...) with any number of axes.
        fake (Tensor): Generated samples of the same shape.
        gamma (float): Penalty weight, default 10.0.
        enable_amp (bool): Run disc in mixed precision when it is available.

    Returns:
        Tensor: Scalar penalty differentiable in disc weights unless inside no_grad().

    Raises:
        NotImplementedError: If the input path lacks a second-order rule during training.
        ValueError: If fake is None.
    """
    if fake is None:
        raise ValueError("fake must be a batch of generated samples for the 'standard' penalty, got None")
    # One eps per sample, broadcast over all feature axes.
    eps = ops.random_uniform((real.shape[0],) + (1,) * (real.ndim - 1), low=0.0, high=1.0).data
    interp = Tensor(eps * real.data + (1 - eps) * fake.data, dtype=real.dtype, device=real.device)
    grad = _input_gradient(disc, interp, enable_amp)

    def penalty(grad):
        flat = grad.reshape(grad.shape[0], -1)  # (N, ...) -> (N, D)
        norm = ops.sqrt(ops.sum(flat ** 2, axis=1) + 1e-12)
        return ops.mean((norm - 1.0) ** 2) * gamma

    # Squares of float16 values could overflow, so keep the formula in master precision.
    return amp.dispatch_amp("gradient_penalty", penalty, grad)


def r1_penalty(disc, real, gamma=10.0, enable_amp=True):
    """Compute the R1 penalty (Mescheder et al., 2018).

    gamma / 2 * mean_i ||dD(x_i)/dx_i||_2**2 at the real samples x_i.
    Differentiate the sum of scores with respect to detached samples. This
    gives per-sample gradients for independent scores. The extra forward
    collects no activity penalties but updates buffers in training mode.
    Use disc.eval() and no_grad() for a measurement without buffer updates.

    Args:
        disc (callable): Discriminator returning one score per sample.
        real (Tensor): Real samples (N, ...) with any number of axes.
        gamma (float): Penalty weight, default 10.0.
        enable_amp (bool): Run disc in mixed precision when it is available.

    Returns:
        Tensor: Scalar penalty differentiable in disc weights unless inside no_grad().

    Raises:
        NotImplementedError: If the input path lacks a second-order rule during training.
    """
    grad = _input_gradient(disc, real, enable_amp)

    def penalty(grad):
        flat = grad.reshape(grad.shape[0], -1)  # (N, ...) -> (N, D)
        return ops.mean(ops.sum(flat ** 2, axis=1)) * (gamma / 2)

    return amp.dispatch_amp("gradient_penalty", penalty, grad)


def gradient_penalty(disc, real, fake=None, gamma=10.0, mode="r1", enable_amp=True):
    """Compute R1 on real samples or WGAN-GP on interpolated samples.

    See r1_penalty and standard_penalty for the formulas. The penalty
    differentiates through the discriminator only.

    Args:
        disc (callable): Discriminator returning one score per sample.
        real (Tensor): Real samples (N, ...).
        fake (Tensor or None): Generated samples, needed only by "standard".
        gamma (float): Penalty weight, default 10.0.
        mode (str): "r1" (default, r1_penalty) or "standard" (standard_penalty).
        enable_amp (bool): Run disc in mixed precision when it is available.

    Returns:
        Tensor: Scalar penalty, detached inside no_grad().

    Raises:
        ValueError: If mode is unknown, or if fake is None in mode "standard".
        NotImplementedError: If the input path lacks a second-order rule during training.
    """
    if mode == "standard":
        return standard_penalty(disc, real, fake, gamma, enable_amp)
    if mode == "r1":
        return r1_penalty(disc, real, gamma, enable_amp)
    raise ValueError(f"mode must be one of {_PENALTY_MODES}, got {mode!r}")
