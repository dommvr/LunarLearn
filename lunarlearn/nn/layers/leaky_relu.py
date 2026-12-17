from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor
from lunarlearn.nn.activations import leaky_relu


class LeakyReLU(BaseLayer):
    """Apply x for x >= 0 and alpha * x otherwise, preserving shape.

    Parameters
    ----------
    alpha : float, default=0.01
        Slope for negative inputs.
    """

    def __init__(self, alpha=0.01):
        super().__init__(trainable=False)
        self.alpha = alpha

    def initialize(self, input_shape):
        """Record the non-batch dimensions, raising ValueError if missing."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
    
        self.output_shape = tuple(input_shape)
        if len(input_shape) == 3:
            self.n_C, self.n_H, self.n_W = input_shape

    def forward(self, Z: Tensor) -> Tensor:
        """Return the elementwise activation for a tensor of any rank."""
        A = leaky_relu(Z, alpha=self.alpha)
        return A