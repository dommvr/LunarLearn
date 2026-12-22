import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops
from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer


class Noise(ActivityRegularizer):
    """
    Noise-based penalty on layer outputs for robustness and smoothness.

    Set it as ``layer.activity_regularizer``. For a training forward pass
    f(x) = A of the layer, with eps ~ N(0, sigma²) drawn from the global
    random generator of the backend (``xp.random.normal``):

        additive:    penalty = lam * mean(|A + eps|),  eps shaped like A
        consistency: penalty = lam * mean((f(x + eps) - f(x))²),  eps shaped like x

    The consistency term runs a second forward pass of the layer on the
    noisy input, so the penalty depends on the weights and pushes the layer
    towards outputs that change little under small input perturbations.
    The second pass calls ``layer.forward`` with the first positional input
    only. It repeats side effects of the forward pass, such as a new
    dropout mask or another update of running statistics.

    Args:
        lam (float): Regularization strength (default: 1e-3).
        sigma (float): Standard deviation of the noise (default: 0.1).
        mode (str): 'consistency' (default) or 'additive', case-insensitive.
        combine_mode (str): Kept for a common interface with weight
            penalties: 'override' (default) or 'additive'.

    Raises:
        ValueError: If mode is unknown.

    Example:
        >>> layer = Dense(32, activation="tanh")
        >>> layer.activity_regularizer = Noise(lam=1e-3, sigma=0.1, mode="consistency")
    """
    def __init__(self, lam=1e-3, sigma=0.1, mode="consistency", combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam
        self.sigma = sigma
        self.mode = mode.lower()
        if self.mode not in ("additive", "consistency"):
            raise ValueError(f"Noise mode must be 'additive' or 'consistency', got {mode!r}")

    def _noise_like(self, value):
        """Draw N(0, sigma²) noise with the shape, dtype and device of value."""
        data = value.data if isinstance(value, Tensor) else value
        xp = backend.get_array_module(data)
        return xp.random.normal(0.0, self.sigma, size=data.shape).astype(data.dtype)

    def activity_loss(self, output, inputs, layer):
        """Return the additive or consistency penalty for one forward pass.

        Args:
            output (Tensor): Layer output A = f(x).
            inputs (Tensor or array): Layer input x, used by 'consistency'.
            layer (BaseLayer): The layer, run again on x + eps by 'consistency'.

        Returns:
            Tensor: Scalar penalty.
        """
        if self.mode == "additive":
            return self.lam * ops.mean(ops.abs(output + self._noise_like(output)))

        # Both f(x + eps) and f(x) depend on the weights, so both pass gradients.
        noisy_output = layer.forward(ops.add(inputs, self._noise_like(inputs)))
        return self.lam * ops.mean((noisy_output - output) ** 2)
