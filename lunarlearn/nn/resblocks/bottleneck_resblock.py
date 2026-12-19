from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D

class BottleneckResBlock(BaseResBlock):
    """Apply a ResNet v1.5 (torchvision) bottleneck with stride on the 3x3 convolution.

    Args:
        filters (int): Number of inner channels.
        expansion (int): Output width multiplier (default 4).
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    activation(F(x) + S(x)) with shape
    (N, filters * expansion, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If filters, expansion or strides is not a positive integer.
    """

    def __init__(self, filters, strides=1, norm_layer=BatchNorm2D, activation="relu", expansion=4):
        self._positive_int("filters", filters)
        self._positive_int("expansion", expansion)
        self.expansion = expansion
        expanded = filters * expansion
        super().__init__(expanded, strides=strides, norm_layer=norm_layer, activation=activation)

        reduced = filters

        bias = norm_layer is None
        self.conv1 = Conv2D(reduced, kernel_size=1, strides=1, bias=bias)
        self.norm1 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(reduced, kernel_size=3, strides=strides, padding="same", bias=bias)
        self.norm2 = norm_layer() if norm_layer else None
        self.conv3 = Conv2D(expanded, kernel_size=1, strides=1, bias=bias)
        self.norm3 = norm_layer() if norm_layer else None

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
        out = activation(out)
        out = self.conv3(out)
        if self.norm3:
            out = self.norm3(out)

        return out