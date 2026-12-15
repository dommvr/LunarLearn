import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops

    
class LayerNorm(BaseLayer):
    """
    Normalize each sample over the selected axes.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.

    Parameters
    ----------
    epsilon : float, optional
        Constant added under the square root. Default is 1e-5.
    axis : int, tuple of int or None, optional
        Axes of the full input, including the batch dimension in the numbering.
        The default (-1) normalizes each token independently. Use None for
        all non-batch axes.
    """
    def __init__(self, epsilon=1e-5, axis=-1):
        super().__init__(trainable=True)
        self.epsilon = float(epsilon)
        self.axis = axis

    def initialize(self, input_shape):
        """Allocate scale and shift for the full input shape, including N.

        Parameters
        ----------
        input_shape : tuple of int
            Input shape (N, ..., d), including the batch axis.
        """
        xp = backend.xp
        if self.axis is None:
            self.axis = tuple(range(1, len(input_shape)))

        axes = self.axis if isinstance(self.axis, tuple) else (self.axis,)
        # Keep singleton dimensions between and after selected axes for broadcasting.
        axes = tuple(ax if ax >= 0 else len(input_shape) + ax for ax in axes)
        param_shape = tuple(input_shape[i] if i in axes else 1 for i in range(min(axes), len(input_shape)))

        W = xp.ones(param_shape, dtype=backend.DTYPE)
        b = xp.zeros(param_shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.b = Parameter(b, requires_grad=True)
        self.output_shape = input_shape
        self._apply_param_settings()

    def forward(self, Z: Tensor) -> Tensor:
        """Normalize along the selected axes and apply scale and shift.

        Parameters
        ----------
        Z : Tensor
            Input of shape (N, ..., d).

        Returns
        -------
        Tensor
            Normalized activations with the same shape as Z.
        """
        if self.W is None or self.b is None:
            self.initialize(Z.shape)

        W = self.W.to_compute()
        b = self.b.to_compute()

        mean = ops.mean(Z, axis=self.axis, keepdims=True)
        var = ops.var(Z, axis=self.axis, keepdims=True)
        denom = ops.sqrt(var + self.epsilon)
        inv_denom = 1.0 / denom
        Z_norm = (Z - mean) * inv_denom
        Z_out = W * Z_norm + b

        return Z_out