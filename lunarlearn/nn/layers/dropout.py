import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops


class Dropout(BaseLayer):
    """
    Dropout layer with autograd support.

    During training, multiplies the input by a Bernoulli mask and scales
    the retained elements by `1 / keep_prob`. In evaluation mode or with
    `keep_prob=1`, the input values pass through unchanged.

    Args:
        keep_prob (float, optional):
            Probability of retaining each element, in (0, 1]. Defaults to
            0.8. PyTorch's dropout probability is `p = 1 - keep_prob`.

    Raises:
        ValueError: If keep_prob is outside (0, 1] or is not a float or int.

    Attributes:
        keep_prob (float):
            Probability of retaining each activation.
        output_shape (tuple):
            Same as the feature shape provided at initialization.
    """
    def __init__(self, keep_prob=0.8):

        xp = backend.xp
        # Validate keep_prob
        if not isinstance(keep_prob, (int, float)):
            raise ValueError(f"keep_prob must be a float or int, got {keep_prob!r}")
        if not (0 < keep_prob <= 1):
            raise ValueError(f"keep_prob must be in the range (0, 1], got {keep_prob}")
        
        super().__init__(trainable=False)

        self.keep_prob = xp.array(keep_prob, dtype=backend.DTYPE)
        
    def initialize(self, input_shape):
        """Record the feature shape as the output shape.

        Args:
            input_shape (tuple[int, ...]): Input shape excluding the batch axis.

        Raises:
            ValueError: If input_shape is None.
        """
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
    
        self.output_shape = input_shape

    def forward(self, A_prev: Tensor) -> Tensor:
        """Apply dropout using the current training mode.

        Args:
            A_prev (Tensor): Input of any shape.

        Returns:
            Tensor: Output of the same shape as the input.
        """
        return ops.dropout(A_prev, self.keep_prob, training=self.training)
