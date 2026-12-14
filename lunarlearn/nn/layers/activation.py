from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor
from lunarlearn.nn.activations.activations import get_activation


class Activation(BaseLayer):
    """
    Generic activation layer with autograd and mixed precision support.

    This layer applies the specified activation function to its input tensor.
    Built-in activation names are listed in `lunarlearn.nn.activations.ACTIVATIONS`.

    Args:
        activation (str, callable or None): A registered name, a function
            taking and returning a Tensor, or None for a linear activation.
            Defaults to "linear".

    Raises:
        ValueError: If activation is unsupported.

    Attributes:
        activation (str, callable or None):
            The activation specified at construction.
        output_shape (tuple):
            Output tensor shape, identical to input shape.

    """

    def __init__(self, activation: str = "linear"):
        super().__init__(trainable=False)

        try:
            self._func = get_activation(activation)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        self.activation = activation

    def initialize(self, input_shape):
        """Record the input feature shape as the output shape.

        Args:
            input_shape (tuple[int, ...]): Input shape excluding the batch axis.

        Raises:
            ValueError: If input_shape is None.
        """
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
        self.output_shape = input_shape

    def forward(self, Z: Tensor) -> Tensor:
        """
        Compute the forward pass of the activation layer.

        Args:
            Z (Tensor): Input tensor of any shape (N, ...).

        Returns:
            Tensor: Output tensor of the same shape as input with the activation applied.
        """
        return self._func(Z)
