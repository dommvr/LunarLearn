import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops
from lunarlearn.nn.layers.base_layer import _activity_penalties_paused
from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer, _master_precision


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
    Gradients flow through both passes (D-127, D-136):

    - The second pass calls ``layer.forward(x + eps, *args, **kwargs)`` with
      the remaining arguments of the original call, for example the
      ``initial_state`` of a recurrent layer.
    - During the second pass no layer collects an activity penalty, so the
      penalties of children (for example inside ``SharedBlock``,
      ``SpectralNorm`` or ``ModuleList``) count once, from the first pass.
    - Other side effects of a forward pass happen again, such as a new
      dropout mask, another update of BatchNorm running statistics or
      another power iteration of spectral normalization.
    - Under autocast the second pass uses the compute precision of the first.
      Only the formula of the penalty uses master precision (D-236).

    A call that cannot be repeated raises an error naming the layer:
    TypeError when the output of either pass is not a Tensor (for example
    ``return_state=True``), ValueError when the second pass returns another
    shape. Use ``mode="additive"`` for such layers.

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

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return the additive or consistency penalty for one forward pass.

        Args:
            output (Tensor): Layer output A = f(x).
            inputs (Tensor or array): Layer input x, used by 'consistency'.
            layer (BaseLayer): The layer, run again on x + eps by 'consistency'.
            *args, **kwargs: Remaining arguments of the layer call, repeated
                in the second pass of 'consistency' and ignored by 'additive'.

        Returns:
            Tensor: Scalar penalty.

        Raises:
            TypeError: In 'consistency', if the output of either pass is not a Tensor.
            ValueError: In 'consistency', if the second pass returns another shape.
        """
        if self.mode == "additive":
            with _master_precision(output) as output:
                return self.lam * ops.mean(ops.abs(output + self._noise_like(output)))

        self._check_repeatable(layer, output, "first")
        noisy_inputs = ops.add(inputs, self._noise_like(inputs))
        # The second pass keeps gradients, because both f(x + eps) and f(x)
        # depend on the weights. Penalties of layers inside it were already
        # collected in the first pass, so collection pauses until it returns.
        with _activity_penalties_paused():
            noisy_output = layer.forward(noisy_inputs, *args, **kwargs)
        self._check_repeatable(layer, noisy_output, "second")
        if noisy_output.shape != output.shape:
            raise ValueError(
                f"Noise(mode='consistency') cannot compare two calls of {type(layer).__name__}: "
                f"the second forward pass returned shape {tuple(noisy_output.shape)}, the first "
                f"{tuple(output.shape)}. Use Noise(mode='additive') for this layer."
            )
        with _master_precision((noisy_output, output)) as (noisy_output, output):
            return self.lam * ops.mean((noisy_output - output) ** 2)

    @staticmethod
    def _check_repeatable(layer, value, which):
        """Raise TypeError unless the output of one pass of the layer is a Tensor."""
        if not isinstance(value, Tensor):
            raise TypeError(
                f"Noise(mode='consistency') cannot repeat the call of {type(layer).__name__}: "
                f"the {which} forward pass returned {type(value).__name__}, not a Tensor. "
                "Use Noise(mode='additive') for this layer."
            )
