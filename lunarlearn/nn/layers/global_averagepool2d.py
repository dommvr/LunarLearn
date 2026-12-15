from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops


class GlobalAveragePool2D(BaseLayer):
    """
    Global Average Pooling layer for 2D feature maps.

    This layer computes the mean value across the spatial dimensions (H, W)
    for each channel, reducing (N, C, H, W) input to (N, C). It is often used
    before fully connected layers to reduce parameters and spatial dimensions.

    Attributes:
        n_C (int):
            Number of channels in the input tensor.
        output_shape (tuple):
            Output tensor shape (C,) after pooling.

    Methods:
        initialize(input_shape):
            Sets up the layer based on input shape (C, H, W).
        forward(A_prev: Tensor) -> Tensor:
            Computes the mean over spatial dimensions and returns (N, C).
    """
    def __init__(self):
        super().__init__(trainable=False)

    def initialize(self, input_shape):
        """Set output_shape to (C,) for a (C, H, W) input tuple."""
        self.input_shape = input_shape
        self.n_C, _, _ = input_shape
        self.filters = self.n_C
        self.output_shape = (self.n_C,)

    def forward(self, A_prev: Tensor) -> Tensor:
        """
        Compute global average pooling over spatial dimensions.

        Args:
            A_prev (Tensor): Input tensor of shape (N, C, H, W).

        Returns:
            Tensor: Tensor of shape (N, C) containing spatial averages.
        """
        self.initialize(A_prev.shape[1:])
        return ops.mean(A_prev, axis=(2, 3))
