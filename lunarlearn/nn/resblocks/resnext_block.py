from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D


class ResNeXtBlock(BaseResBlock):
    """Apply a bottleneck with a grouped 3x3 convolution.

    For example, ResNeXtBlock(256) uses 128 inner channels in 32 groups
    of four, as in the first stage of ResNeXt-50 32x4d (Xie et al., 2017).

    Args:
        filters (int): Number of output channels.
        groups (int): Number of groups dividing the inner width (default 32).
        bottleneck_ratio (int): Inner width is filters // bottleneck_ratio (default 2).
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    activation(F(x) + S(x)) with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If a size, ratio or group count is not a positive integer,
            or the inner width is zero or not divisible by groups.
    """

    def __init__(self, filters, groups=32, bottleneck_ratio=2, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters, strides=strides, norm_layer=norm_layer, activation=activation)
        self._positive_int("groups", groups)
        self._positive_int("bottleneck_ratio", bottleneck_ratio)
        mid_channels = filters // bottleneck_ratio
        if mid_channels == 0:
            raise ValueError(f"bottleneck_ratio must be at most filters ({filters}), got {bottleneck_ratio}")
        if mid_channels % groups:
            raise ValueError(f"groups must divide the inner width ({mid_channels}), got {groups}")

        bias = norm_layer is None
        self.conv1 = Conv2D(mid_channels, kernel_size=1, strides=1, padding="same", bias=bias)
        self.norm1 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(mid_channels, kernel_size=3, strides=strides, padding="same", groups=groups, bias=bias)
        self.norm2 = norm_layer() if norm_layer else None
        self.conv3 = Conv2D(filters, kernel_size=1, strides=1, padding="same", bias=bias)
        self.norm3 = norm_layer() if norm_layer else None

        self.shortcut = None
        self.strides = strides

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        from lunarlearn.nn.activations import get_activation

        identity = self._shortcut_output(x)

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