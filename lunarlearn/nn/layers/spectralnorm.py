from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.normalization.spectralnorm import SpectralNorm as SpectralParam


class SpectralNorm(BaseLayer):
    """Apply spectral normalization to the wrapped layer's weight W.

    The layer computes its usual forward pass with W / sigma(W). The
    normalization uses the output axis of W, including when W is created
    lazily. Parameters, buffers and training mode belong to the child layer.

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
        layer.set_param("W", normalization=(SpectralParam, {"dim": None, "n_iter": n_power_iter}))
        if layer.W is not None:
            self.initialize(layer.W)

    @property
    def u(self):
        """Return the child's left singular vector, or None before initialization."""
        return None if self.layer.W is None else self.layer.W.normalization.u

    def initialize(self, weight):
        """Attach normalization to an existing weight Parameter without a forward pass."""
        norm = SpectralParam(weight, dim=None, n_iter=self.n_power_iter)
        norm._bind_layer(self.layer, "W")

    def forward(self, x):
        """Run the child once on Tensor x, preserving its input and output shapes."""
        return self.layer(x)
