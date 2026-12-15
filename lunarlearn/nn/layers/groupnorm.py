import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class GroupNorm(BaseLayer):
    """
    Normalize each group of channels and spatial positions per sample.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.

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
        """
        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])

        W = self.W.to_compute()
        b = self.b.to_compute()

        N, n_C = Z.shape[:2]
        G = self.num_groups
        Z_reshaped = Z.reshape(N, G, n_C // G, *Z.shape[2:])
        axes = tuple(range(2, Z_reshaped.ndim))
        mean = ops.mean(Z_reshaped, axis=axes, keepdims=True)
        var = ops.var(Z_reshaped, axis=axes, keepdims=True)
        denom = ops.sqrt(var + self.epsilon)
        inv_denom = 1.0 / denom
        Z_norm_reshaped = (Z_reshaped - mean) * inv_denom
        Z_norm = Z_norm_reshaped.reshape(*Z.shape)
        Z_out = W * Z_norm + b

        return Z_out