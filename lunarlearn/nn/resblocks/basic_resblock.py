from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D

class BasicResBlock(BaseResBlock):
    """Apply two 3x3 convolutions with an activation between them.

    Args:
        filters (int): Number of output channels.
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    activation(F(x) + S(x)) with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If a channel count or stride is not a positive integer.
    """

    def __init__(self, filters, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters=filters, strides=strides, norm_layer=norm_layer, activation=activation)
        bias = norm_layer is None
        self.conv1 = Conv2D(filters, kernel_size=3, strides=strides, padding="same", bias=bias)
        self.norm1 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(filters, kernel_size=3, strides=1, padding="same", bias=bias)
        self.norm2 = norm_layer() if norm_layer else None

    def _forward_main(self, x: Tensor) -> Tensor:
        from lunarlearn.nn.activations import get_activation
        activation = get_activation(self.activation)

        out = self.conv1(x)
        if self.norm1:
            out = self.norm1(out)
        out = activation(out)
        out = self.conv2(out)
        if self.norm2:
            out = self.norm2(out)

        return out