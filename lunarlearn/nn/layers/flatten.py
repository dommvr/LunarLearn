from math import prod

from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor

class Flatten(BaseLayer):
    """
    Flatten all feature axes while preserving the leading batch axis.

    This layer is typically used to bridge convolutional layers with fully
    connected (Dense) layers. Reshaping is tracked by autograd so gradients
    flow correctly without a custom backward implementation.

    Attributes:
        nodes (int): 
            Total number of features per sample after flattening.
        output_shape (tuple): 
            Shape of the output tensor after flattening, excluding the batch dim.

    """
    def __init__(self):
        
        super().__init__(trainable=False)

    def initialize(self, input_shape):
        """Record the total number of features per sample.

        Args:
            input_shape (tuple[int, ...]): Input dimensions after the batch axis.

        Raises:
            ValueError: If input_shape is None.
        """
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")

        self.nodes = prod(input_shape)
        self.output_shape = (self.nodes,)

    def forward(self, A_prev: Tensor) -> Tensor:
        """
        Reshape input to two dimensions.

        Args:
            A_prev (Tensor): Input tensor of shape (N, *features).

        Returns:
            Tensor: Flattened tensor of shape (N, prod(features)).
        """
        return A_prev.reshape(A_prev.shape[0], prod(A_prev.shape[1:]))
