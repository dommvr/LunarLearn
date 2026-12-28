from numbers import Integral

from lunarlearn.nn.layers import BaseLayer, Dense, ReLU, Conv2D, BatchNorm2D, GlobalAveragePool2D
from lunarlearn.nn.resblocks import BaseResBlock
from lunarlearn.core import Tensor, ops
from lunarlearn.nn import Module, ModuleList

class SEBlock(BaseLayer):
    """Scale each channel by a gate computed from all channels (Hu et al., 2018).

    With m the spatial mean of x, the output is
    x * sigmoid(W2 relu(W1 m + b1) + b2), of the same shape (N, C, H, W).

    Args:
        channels (int): Number of channels C of the input and output.
        hidden (int): Width of the hidden layer.

    Raises:
        ValueError: If channels or hidden is not a positive integer.
    """

    def __init__(self, channels, hidden):
        super().__init__(trainable=True)
        self.fc1 = Dense(hidden, activation="relu")
        self.fc2 = Dense(channels, activation="sigmoid")

    def forward(self, x: Tensor) -> Tensor:
        """Return x of shape (N, C, H, W) with rescaled channels."""
        w = ops.mean(x, axis=(2, 3))             # (N, C)
        w = self.fc2(self.fc1(w))                # (N, C)
        return x * w.reshape(*w.shape, 1, 1)     # (N, C, 1, 1) broadcast over H and W
    

class RegNetBlock(BaseResBlock):
    """Apply the Y block of RegNet: 1x1, grouped 3x3, SE and 1x1 convolutions.

    All convolutions have the output width, without a bottleneck, and are followed
    by batch normalization instead of a bias. The gate works on the output of the
    3x3 convolution, and its hidden layer has a quarter of the block's input
    channels (Radosavovic et al., 2020). S(x) is x, or a normalized 1x1
    projection if the shapes differ.

    Args:
        out_channels (int): Number of output channels.
        group_width (int): Channels per group of the 3x3 convolution.
        strides (int): Stride of the 3x3 convolution (default 1).

    For input (N, C, H, W), the output is relu(F(x) + S(x)) with shape
    (N, out_channels, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If an argument is not a positive integer or group_width does
            not divide out_channels.
    """

    def __init__(self, out_channels, group_width, strides=1):
        super().__init__(out_channels, strides=strides, norm_layer=BatchNorm2D)
        self._positive_int("group_width", group_width)
        if out_channels % group_width:
            raise ValueError(f"group_width must divide out_channels ({out_channels}), got {group_width}")

        self.conv1 = Conv2D(out_channels, kernel_size=1, bias=False)
        self.norm1 = BatchNorm2D()
        self.conv2 = Conv2D(out_channels, kernel_size=3, strides=strides, padding=1,
                            groups=out_channels // group_width, bias=False)
        self.norm2 = BatchNorm2D()
        self.se = None  # Its width depends on the input channels.
        self.conv3 = Conv2D(out_channels, kernel_size=1, bias=False)
        self.norm3 = BatchNorm2D()

    def initialize(self, input_shape):
        """Create the gate and the shortcut for an input of shape (C, H, W).

        A state loaded before the first forward is applied to both.
        """
        # The reference rounds C / 4. Keep at least one unit for tiny inputs.
        self.se = SEBlock(self.filters, max(1, round(0.25 * input_shape[0])))
        if not self.training:
            self.se.eval()
        # Also restores the pending state, so the gate has to exist by now.
        self._make_shortcut((None, *input_shape))

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        if self.shortcut is None:
            self.initialize(x.shape[1:])
        return super().forward(x)

    def _forward_main(self, x: Tensor) -> Tensor:
        out = ops.relu(self.norm1(self.conv1(x)))
        out = ops.relu(self.norm2(self.conv2(out)))
        out = self.se(out)
        return self.norm3(self.conv3(out))
    

class RegNet(Module):
    """Classify images with a RegNetY network (Radosavovic et al., 2020).

    A 3x3 convolution with stride 2 and 32 channels, batch normalization and
    ReLU are followed by stages of RegNetBlock. Stage i has depths[i] blocks
    with widths[i] channels, and its first block halves the resolution. Global
    average pooling and a dense layer give the logits.

    Args:
        depths (list[int] or tuple[int, ...]): Number of blocks in each stage.
        widths (list[int] or tuple[int, ...]): Number of channels in each stage.
        group_width (int): Channels per group of the 3x3 convolutions. Divides every width.
        n_classes (int): Number of output logits (default 1000).
        pretrained (bool): Not available yet (default False).

    Input has shape (N, C, H, W) and output (N, n_classes). The output holds
    raw logits, without softmax.

    Raises:
        NotImplementedError: If pretrained is True.
        ValueError: If depths and widths are not equally long, nonempty sequences
            of positive integers, or group_width or n_classes is invalid.
    """

    def __init__(self, depths, widths, group_width, n_classes=1000, pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        for name, values in (("depths", depths), ("widths", widths)):
            if (not isinstance(values, (list, tuple)) or not values
                    or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in values)):
                raise ValueError(f"{name} must contain positive integers, got {values!r}")
        if len(depths) != len(widths):
            raise ValueError(f"depths and widths must have equal lengths, got {depths!r} and {widths!r}")

        super().__init__()

        # Stem
        self.stem = ModuleList([
            Conv2D(32, kernel_size=3, strides=2, padding=1, bias=False),
            BatchNorm2D(),
            ReLU()
        ])

        self.trunk = ModuleList()
        for depth, out_channels in zip(depths, widths, strict=True):
            # Only the first block of a stage halves the resolution.
            self.trunk.append(ModuleList([
                RegNetBlock(out_channels, group_width, strides=2 if j == 0 else 1)
                for j in range(depth)
            ]))

        self.head = ModuleList([GlobalAveragePool2D(),
                                Dense(n_classes)])

    def forward(self, x: Tensor) -> Tensor:
        """Map images of shape (N, C, H, W) to logits of shape (N, n_classes)."""
        x = self.stem(x)
        x = self.trunk(x)
        out = self.head(x)
        return out


class RegNetY16GF(RegNet):
    """RegNetY-16GF as in torchvision: 83,590,140 parameters for 1000 classes.

    Stages have 2, 4, 11 and 1 blocks with 224, 448, 1232 and 3024 channels in
    groups of 112. See RegNet for the arguments and shapes.
    """

    def __init__(self, n_classes=1000, pretrained=False):
        super().__init__([2, 4, 11, 1], [224, 448, 1232, 3024], group_width=112,
                         n_classes=n_classes, pretrained=pretrained)
