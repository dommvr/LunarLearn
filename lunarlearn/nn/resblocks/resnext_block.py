from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D


class ResNeXtBlock(BaseResBlock):
    """Apply a bottleneck with a grouped 3x3 convolution.

    Args:
        filters (int): Number of output channels.
        groups (int): Number of groups dividing the inner width (default 32).
        bottleneck_ratio (int): Inner width is filters // bottleneck_ratio (default 4).
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    activation(F(x) + S(x)) with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).
    """

    def __init__(self, filters, groups=32, bottleneck_ratio=4, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters, strides=strides, norm_layer=norm_layer, activation=activation)
        mid_channels = filters // bottleneck_ratio

        self.conv1 = Conv2D(mid_channels, kernel_size=1, strides=1, padding="same")
        self.norm1 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(mid_channels, kernel_size=3, strides=strides, padding="same", groups=groups)
        self.norm2 = norm_layer() if norm_layer else None
        self.conv3 = Conv2D(filters, kernel_size=1, strides=1, padding="same")
        self.norm3 = norm_layer() if norm_layer else None

        self.shortcut = None
        self.strides = strides

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        from lunarlearn.nn.activations import get_activation

        # Create shortcut path if not built yet
        if self.shortcut is None:
            self._make_shortcut(x.shape)

        # Identity branch
        identity = self.shortcut(x)

        activation = get_activation(self.activation)

        out = self.conv1(x)
        if self.norm1:
            out = self.norm1(out)
        out = activation(out)

        out = self.conv2(out)
        if self.norm2:
            out = self.norm2(out)
        out = activation(out)

        out = self.conv3(out)
        if self.norm3:
            out = self.norm3(out)

        # Residual fusion
        if callable(self.use_shortcut):
            out = self.use_shortcut(out, identity)
        elif self.use_shortcut:
            out += identity

        # Final activation
        out = activation(out)

        return out