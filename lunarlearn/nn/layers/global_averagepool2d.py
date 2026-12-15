from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops


class GlobalAveragePool2D(BaseLayer):
    """
    Average each spatial feature map of a (N, C, H, W) input.

    The output has shape (N, C), with y[n, c] = sum(x[n, c, :, :]) / (H * W).

    Attributes
    ----------
    n_C : int
        Number of input channels.
    output_shape : tuple
        Latest output shape (C,), excluding the batch.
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
