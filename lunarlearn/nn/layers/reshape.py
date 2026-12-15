from math import prod

from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor

class Reshape(BaseLayer):
    """Reshape the entire input tensor, including the batch axis.

    Parameters
    ----------
    *shape : int
        Target dimensions. One -1 may be inferred from the element count.
    """

    def __init__(self, *shape):
        super().__init__(trainable=False)
        self.shape = shape

    def initialize(self, input_shape):
        """Record the number of elements per sample for any input rank."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
        
        self.nodes = prod(input_shape)
        self.output_shape = (self.nodes,)

    def forward(self, A_prev: Tensor) -> Tensor:
        """Return the requested shape or raise ValueError for incompatible sizes."""
        return A_prev.reshape(*self.shape)