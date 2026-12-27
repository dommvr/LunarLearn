import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.nn.layers._normalization import _affine_normalize
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class GroupNorm(BaseLayer):
    """
    Normalize each group of channels and spatial positions per sample.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.

    Under autocast, normalization and the affine transform use backend.DTYPE
    (normally float32). The input gradient retains the input dtype.

    The layer is one normalization between two reshapes in the autograd graph.
    An activation hook on its input runs once, on the layer output.

    Parameters
    ----------
    num_groups : int
        Number of equal channel groups. Must divide the channel count C.
    epsilon : float, optional
        Constant added under the square root. Default is 1e-5.

    Raises
    ------
    ValueError
        If C is not divisible by num_groups during initialization.
    """
    def __init__(self, num_groups, epsilon=1e-5):
        super().__init__(trainable=True)
        self.num_groups = num_groups
        self.epsilon = float(epsilon)

    def initialize(self, input_shape):
        """Allocate one scale and shift per channel for shape (C, *spatial).

        Parameters
        ----------
        input_shape : tuple of int
            Input shape (C, *spatial) without the batch axis.
        """
        xp = backend.xp
        n_C = input_shape[0]
        if n_C % self.num_groups != 0:
            raise ValueError(f"num_channels ({n_C}) must be divisible by num_groups ({self.num_groups})")
        
        shape = (1, n_C, *([1] * (len(input_shape) - 1)))
        
        W = xp.ones(shape, dtype=backend.DTYPE)
        b = xp.zeros(shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.b = Parameter(b, requires_grad=True)
        self.W.unit_axes = self.b.unit_axes = ()
        self.output_shape = input_shape
        self._apply_param_settings()

    def forward(self, Z: Tensor) -> Tensor:
        """Normalize groups independently and apply per-channel scale and shift.

        Parameters
        ----------
        Z : Tensor
            Input of shape (N, C, *spatial).

        Returns
        -------
        Tensor
            Normalized activations with the same shape as Z.

        Raises
        ------
        ValueError
            If the normalized features or channels do not match the learned parameters.
        """
        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])

        shape = (1, Z.shape[1]) + (1,) * (Z.ndim - 2)
        if shape != self.W.shape:
            raise ValueError(f"{type(self).__name__} expected parameter shape {self.W.shape}, got {shape}")

        if amp.STATE.enabled:
            with amp.autocast(enabled=False):
                cast = Z.astype(backend.DTYPE, copy=False)
                cast._activation_hooks = Z._activation_hooks.copy()
                return self._normalize(cast)
        return self._normalize(Z)

    def _normalize(self, Z):
        W = self.W.to_compute()
        b = self.b.to_compute()

        G = self.num_groups
        spatial = Z.shape[2:]
        param_shape = (1, G, -1, *(1,) * len(spatial))
        # The reshapes are internal steps, so hooks see only the final result.
        with ops._suppress_activation_hooks():
            grouped = Z.reshape(Z.shape[0], G, Z.shape[1] // G, *spatial)  # (N, C, ...) -> (N, G, C/G, ...)
            Z_out, _, _ = _affine_normalize(
                grouped, W.reshape(param_shape), b.reshape(param_shape), self.epsilon,
                axis=tuple(range(2, grouped.ndim)), name="group_norm",
            )
            Z_out = Z_out.reshape(Z.shape)
        return ops._apply_activation_hooks(Z_out, Z, W, b)
