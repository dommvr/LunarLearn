import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.nn.layers._normalization import _rms_normalize
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter


class RMSNorm(BaseLayer):
    """
    Scale inputs by the reciprocal root mean square over trailing axes.

    The output is W * Z / sqrt(mean(Z**2) + epsilon).

    W has unit_axes = () so Ranger21 and Muon treat the entire scale
    as a vector for any normalize_shape.

    Under autocast, normalization and the affine transform use backend.DTYPE
    (normally float32). The input gradient retains the input dtype.

    The layer is one operation in the autograd graph, so an activation hook on
    its input runs once, on the layer output.

    Parameters
    ----------
    normalize_shape : int or tuple of int
        Trailing dimensions shared by the input and the learned scale W.
    epsilon : float, optional
        Constant added under the square root. Default is 1e-5.
    """
    def __init__(self, normalize_shape, epsilon=1e-5):
        super().__init__(trainable=True)
        self.normalize_shape = normalize_shape  # e.g. (C,) or (C, H, W)
        self.epsilon = float(epsilon)

    def initialize(self, input_shape):
        """Allocate the scale for an input shape excluding the batch axis.

        Parameters
        ----------
        input_shape : tuple of int
            Input shape (..., *normalize_shape) without the batch axis.
        """
        xp = backend.xp
        W = xp.ones(self.normalize_shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.W.unit_axes = ()
        self.output_shape = input_shape
        self._apply_param_settings()

    def forward(self, Z: Tensor) -> Tensor:
        """Normalize the trailing dimensions and apply the learned scale.

        Parameters
        ----------
        Z : Tensor
            Input of shape (..., *normalize_shape).

        Returns
        -------
        Tensor
            Normalized activations with the same shape as Z.

        Raises
        ------
        ValueError
            If the normalized features or channels do not match the learned parameters.
        """
        if self.W is None:
            self.initialize(Z.shape[1:])

        shape = Z.shape[-len(self.W.shape):]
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

        axes = tuple(range(Z.ndim - W.ndim, Z.ndim))
        return _rms_normalize(Z, W, self.epsilon, axes)
