from math import prod

from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor

class Reshape(BaseLayer):
    """Reshape the entire input tensor, including the batch axis.

    Parameters
    ----------
    *shape : int
        Target dimensions. One -1 may be inferred from the element count.

    Attributes
    ----------
    output_shape : tuple or None
        After initialization, (-1, *dims) with nonempty fixed dims gives
        dims. A flat (-1,) or a fixed first axis gives None because the
        target does not identify a variable batch axis.
    """

    def __init__(self, *shape):
        super().__init__(trainable=False)
        self.shape = shape

    def initialize(self, input_shape):
        """Record the sample size and target dimensions for a non-batch input shape."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
        
        self.nodes = prod(input_shape)
        has_batch = len(self.shape) > 1 and self.shape[0] == -1 and -1 not in self.shape[1:]
        self.output_shape = self.shape[1:] if has_batch else None

    def forward(self, A_prev: Tensor) -> Tensor:
        """Return the requested shape or raise ValueError for incompatible sizes."""
        return A_prev.reshape(*self.shape)