from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.normalization.spectralnorm import SpectralNorm as SpectralParam


class SpectralNorm(BaseLayer):
    """Apply spectral normalization to the wrapped layer's weight W.

    The layer computes its usual forward pass with W / sigma(W). The
    normalization uses W.unit_axes even for lazy weights. A convolution
    uses (group, output) on axes (0, 1), or (0, 2) for transposed kernels.
    Unlike torch with dim=1 on grouped transposed convolutions, this gives
    one row per output filter across all groups. The child supplies the
    output shape, parameters, buffers and training mode.

    Parameters
    ----------
    layer : BaseLayer
        Layer with a weight W, such as Dense or Conv2D.
    n_power_iter : int, default=1
        Number of power iterations per forward pass. Must be positive.

    Raises
    ------
    ValueError
        If n_power_iter is not positive when the weight is initialized.
    """

    def __init__(self, layer, n_power_iter=1):
        super().__init__(trainable=True)
        self.layer = layer
        self.n_power_iter = n_power_iter
        layer.set_param("W", normalization=(SpectralParam, {"n_iter": n_power_iter}))
        if layer.W is not None:
            self._attach(layer.W)
            self.output_shape = layer.output_shape

    @property
    def u(self):
        """Return the child's left singular vector, or None before initialization."""
        return None if self.layer.W is None else self.layer.W.normalization.u

    def initialize(self, input_shape):
        """Initialize the child from its non-batch input shape without a forward pass."""
        self.layer.initialize(input_shape)
        self.output_shape = self.layer.output_shape

    def _attach(self, weight):
        """Attach normalization to an existing weight Parameter without a forward pass."""
        norm = SpectralParam(weight, n_iter=self.n_power_iter)
        norm._bind_layer(self.layer, "W")

    def forward(self, x):
        """Run the child once on Tensor x, preserving its input and output shapes."""
        result = self.layer(x)
        self.output_shape = self.layer.output_shape
        return result
