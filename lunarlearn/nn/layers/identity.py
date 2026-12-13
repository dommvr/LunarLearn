from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor


class Identity(BaseLayer):
    """Pass the input tensor through unchanged, with no learnable parameters."""

    def __init__(self):
        super().__init__(trainable=False)
    
    def forward(self, x: Tensor) -> Tensor:
        """Return x itself, preserving its shape and autograd graph."""
        return x
