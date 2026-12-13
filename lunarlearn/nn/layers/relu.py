from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops


class ReLU(BaseLayer):
    """
    ReLU (Rectified Linear Unit) activation layer with autograd support.

    Applies the element-wise function ReLU(x) = max(0, x) to the input tensor.
    Its derivative is 1 for positive inputs and 0 at and below zero.

    Attributes:
        output_shape (tuple):
            Shape of the output tensor, identical to the input shape.

    """
    def __init__(self):
        
        super().__init__(trainable=False)

    def initialize(self, input_shape):
        """Record the input feature shape as the output shape.

        Args:
            input_shape (tuple[int, ...]): Input shape excluding the batch axis.

        Raises:
            ValueError: If input_shape is None.
        """
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")

        if len(input_shape) == 3:
            self.n_C, self.n_H, self.n_W = input_shape
        else:
            self.n_C, self.n_H, self.n_W = None, None, None
        self.output_shape = tuple(input_shape)

    def forward(self, Z: Tensor) -> Tensor:
        """
        Compute the forward pass of the ReLU activation layer.

        Args:
            Z (Tensor): Input tensor of any shape (N, ...).

        Returns:
            Tensor: Output tensor of the same shape as input, with ReLU applied.
        """
        return ops.relu(Z)
