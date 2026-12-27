from numbers import Integral

from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import Conv2D, BatchNorm2D, ReLU, MaxPool2D, GlobalAveragePool2D, Dense, Flatten
from lunarlearn.nn.resblocks import (
    BaseResBlock, BasicResBlock, BottleneckResBlock, PreActResBlock, ResNeXtBlock,
)
from lunarlearn.core import Tensor

class ResNet(Module):
    """Classify images with four stages of residual blocks (He et al., 2015).

    The stem halves the resolution twice: a 7x7 convolution with stride 2,
    batch normalization, ReLU and 3x3 max pooling with stride 2. Stage
    i = 0, 1, 2, 3 stacks layers[i] blocks computing activation(F(x) + S(x)),
    and the first block of stages 1-3 halves the resolution again. Global
    average pooling and a dense layer give the logits.

    Widths follow torchvision for BasicResBlock, BottleneckResBlock and
    ResNeXtBlock. Stage i has width * 2**i inner channels in the first two, and
    a bottleneck outputs four times as many. ResNeXtBlock takes its output width
    as filters, so its stages use 4 * width * 2**i, with half as many channels
    in the grouped convolution (Xie et al., 2017). Bottlenecks downsample in the
    3x3 convolution (ResNet v1.5), not in the first 1x1 as in the publication.

    Args:
        block (type): Subclass of BaseResBlock.
        layers (list[int] or tuple[int, ...]): Number of blocks in each of the four stages.
        num_classes (int): Number of output logits.
        stem (bool): Use the stem. With False the image goes straight to the
            first stage, which suits small images such as 32x32.
        groups (int or None): Groups of the 3x3 convolutions of ResNeXtBlock.
            None (default) keeps the default of the block.
        pretrained (bool): Not available yet (default False).
        zero_init_residual (bool): Start with a zero scale in the last
            normalization of every residual branch, so that F(x) = 0 and each
            block initially passes on its shortcut (Goyal et al., 2017). Default False.
        width (int): Number of stem channels and base width of the stages (default 64).

    Input has shape (N, C, H, W) and output (N, num_classes). The output holds
    raw logits, without softmax.

    Raises:
        NotImplementedError: If pretrained is True.
        ValueError: If block is not a residual block, layers does not hold four
            positive integers, a size is not a positive integer, groups is used
            with another block or does not divide the inner width, or
            zero_init_residual is used with a pre-activation block.
    """

    def __init__(self, block, layers, num_classes, stem, groups=None, pretrained=False,
                 zero_init_residual=False, width=64):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        if not isinstance(block, type) or not issubclass(block, BaseResBlock):
            raise ValueError(f"block must be a subclass of BaseResBlock, got {block!r}")
        if (not isinstance(layers, (list, tuple)) or len(layers) != 4
                or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in layers)):
            raise ValueError(f"layers must contain four positive integers, got {layers!r}")
        if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
            raise ValueError(f"width must be a positive integer, got {width!r}")
        if groups is not None and not issubclass(block, ResNeXtBlock):
            raise ValueError(f"groups requires ResNeXtBlock, got groups={groups!r} with {block.__name__}")
        if zero_init_residual and issubclass(block, PreActResBlock):
            # The last normalization feeds ReLU and a convolution. Zeros there would
            # block the gradient of the whole branch instead of only its output.
            raise ValueError(f"zero_init_residual requires a post-activation block, got {block.__name__}")

        super().__init__()
        self.groups = groups
        self.stem = ModuleList([Conv2D(width, kernel_size=7, strides=2, padding=3, bias=False),
                                BatchNorm2D(),
                                ReLU(),
                                MaxPool2D(pool_size=3, strides=2, padding=1)]) if stem else None

        # ResNeXtBlock counts output channels, the other blocks inner ones.
        filters = 4 * width if issubclass(block, ResNeXtBlock) else width
        self.layer1 = self._make_layer(block, layers[0], filters, strides=1)
        self.layer2 = self._make_layer(block, layers[1], 2 * filters, strides=2)
        self.layer3 = self._make_layer(block, layers[2], 4 * filters, strides=2)
        self.layer4 = self._make_layer(block, layers[3], 8 * filters, strides=2)

        self.head = ModuleList([GlobalAveragePool2D(),
                                Flatten(),
                                Dense(num_classes)])

        if zero_init_residual:
            self._zero_init_residual()

    def _make_layer(self, block, num_blocks, filters, strides):
        if self.groups is not None:
            blocks = [block(filters=filters, strides=strides if n == 0 else 1, groups=self.groups) for n in range(num_blocks)]
        else:
            blocks = [block(filters=filters, strides=strides if n == 0 else 1) for n in range(num_blocks)]
        return ModuleList(blocks)
    
    def _zero_init_residual(self):
        for m in self.modules():
            if isinstance(m, BaseResBlock):
                # Bottlenecks end with norm3. Their norm2 is inside the branch.
                norm = m.norm3 if hasattr(m, "norm3") else m.norm2
                # The scale is created with the first input, but its size is known already.
                norm.initialize((m.filters, 1, 1))
                norm.W.data[...] = 0
    
    def forward(self, x: Tensor) -> Tensor:
        """Map images of shape (N, C, H, W) to logits of shape (N, num_classes)."""
        if self.stem is not None:
            x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        out = self.head(x)
        return out
    

class ResNet18(ResNet):
    """ResNet with 2, 2, 2, 2 basic blocks: 11,689,512 parameters for 1000 classes.

    See ResNet for the arguments and shapes.
    """

    def __init__(self, num_classes=1000, stem=True, pretrained=False, zero_init_residual=False):
        super().__init__(BasicResBlock, [2, 2, 2, 2], num_classes=num_classes, stem=stem, pretrained=pretrained,
                         zero_init_residual=zero_init_residual)


class ResNet34(ResNet):
    """ResNet with 3, 4, 6, 3 basic blocks: 21,797,672 parameters for 1000 classes.

    See ResNet for the arguments and shapes.
    """

    def __init__(self, num_classes=1000, stem=True, pretrained=False, zero_init_residual=False):
        super().__init__(BasicResBlock, [3, 4, 6, 3], num_classes=num_classes, stem=stem, pretrained=pretrained,
                         zero_init_residual=zero_init_residual)


class ResNet50(ResNet):
    """ResNet v1.5 with 3, 4, 6, 3 bottlenecks: 25,557,032 parameters for 1000 classes.

    See ResNet for the arguments and shapes.
    """

    def __init__(self, num_classes=1000, stem=True, pretrained=False, zero_init_residual=False):
        super().__init__(BottleneckResBlock, [3, 4, 6, 3], num_classes=num_classes, stem=stem, pretrained=pretrained,
                         zero_init_residual=zero_init_residual)


class ResNeXt50(ResNet):
    """ResNeXt-50 32x4d (Xie et al., 2017): 25,028,904 parameters for 1000 classes.

    The 3x3 convolutions have 128, 256, 512 and 1024 channels in 32 groups and
    the stages output 256, 512, 1024 and 2048 channels. Another number of groups
    keeps these widths. See ResNet for the arguments and shapes.
    """

    def __init__(self, num_classes=1000, stem=True, groups=32, pretrained=False, zero_init_residual=False):
        super().__init__(ResNeXtBlock, [3, 4, 6, 3], num_classes=num_classes, stem=stem, groups=groups,
                         pretrained=pretrained, zero_init_residual=zero_init_residual)
