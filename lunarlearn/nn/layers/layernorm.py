import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.nn.layers._normalization import _affine_normalize
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter

    
class LayerNorm(BaseLayer):
    """
    Normalize each sample over the selected axes.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.

    W and b have unit_axes = () so optimizers such as Ranger21 and Muon
    treat each as a vector, even with broadcast dimensions.

    Under autocast, normalization and the affine transform use backend.DTYPE
    (normally float32). The input gradient retains the input dtype.

    The layer is one operation in the autograd graph, so an activation hook on
    its input runs once, on the layer output.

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

    def _parameter_shape(self, input_shape):
        axes = self.axis if isinstance(self.axis, tuple) else (self.axis,)
        # Keep singleton dimensions between and after selected axes for broadcasting.
        axes = tuple(ax if ax >= 0 else len(input_shape) + ax for ax in axes)
        return tuple(input_shape[i] if i in axes else 1 for i in range(min(axes), len(input_shape)))

    def initialize(self, input_shape):
        """Allocate scale and shift for the selected input axes.

        Parameters
        ----------
        input_shape : tuple of int
            Input shape (N, ..., d), including the batch axis.
        """
        xp = backend.xp
        if self.axis is None:
            self.axis = tuple(range(1, len(input_shape)))

        param_shape = self._parameter_shape(input_shape)

        W = xp.ones(param_shape, dtype=backend.DTYPE)
        b = xp.zeros(param_shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.b = Parameter(b, requires_grad=True)
        self.W.unit_axes = self.b.unit_axes = ()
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

        Raises
        ------
        ValueError
            If the normalized features or channels do not match the learned parameters.
        """
        if self.W is None or self.b is None:
            self.initialize(Z.shape)

        shape = self._parameter_shape(Z.shape)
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

        Z_out, _, _ = _affine_normalize(Z, W, b, self.epsilon, axis=self.axis, name="layer_norm")
        return Z_out
