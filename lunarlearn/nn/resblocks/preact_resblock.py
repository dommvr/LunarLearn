from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D


class PreActResBlock(BaseResBlock):
    """Normalize and activate before each of two 3x3 convolutions.

    Args:
        filters (int): Number of output channels.
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    F(x) + S(x) without a final activation with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).
    """

    def __init__(self, filters, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters=filters, strides=strides, norm_layer=norm_layer, activation=activation)

        self.norm1 = norm_layer() if norm_layer else None
        self.conv1 = Conv2D(filters, kernel_size=3, strides=strides, padding="same")
        self.norm2 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(filters, kernel_size=3, strides=1, padding="same")

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        from lunarlearn.nn.activations import get_activation
        activation = get_activation(self.activation)

        # Create shortcut path if not built yet
        if self.shortcut is None:
            self._make_shortcut(x.shape)

        # Identity branch
        identity = self.shortcut(x)

        out = x
        if self.norm1:
            out = self.norm1(out)
        out = activation(out)
        out = self.conv1(out)
        if self.norm2:
            out = self.norm2(out)
        out = activation(out)
        out = self.conv2(out)

        # Residual fusion
        if callable(self.use_shortcut):
            out = self.use_shortcut(out, identity)
        elif self.use_shortcut:
            out += identity

        return out