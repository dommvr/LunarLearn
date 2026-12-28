from lunarlearn.core.backend import backend
from lunarlearn.nn.activations.activations import get_activation
from lunarlearn.train.models.segmentation.unet import DoubleConv, DownBlock, _output_activation, _positive
from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, BatchNorm2D, Conv2D
from lunarlearn.core import Tensor, ops


def _input_size(x, depth):
    if x.ndim != 4 or min(x.shape[2:]) < 2**depth:
        raise ValueError(f"Expected (N, C, H, W) with height and width at least {2**depth}, got {x.shape}")
    return x.shape[2:]


def _resize(x, size):
    """Match the target pixel centers with bilinear interpolation (align_corners=True)."""
    height, width = x.shape[2:]
    if (height, width) == size:
        return x
    scale = size[0] // height
    if (height * scale, width * scale) == size:
        return ops.upsample(x, scale_factor=scale, mode="bilinear")

    # ops.upsample only accepts one integer scale. For other ratios interpolate
    # one axis at a time. Tensor indexing accumulates gradients at repeated indices.
    xp = backend.get_array_module(x.data)
    for axis, length in enumerate(size, start=2):
        source = x.shape[axis]
        if source == length:
            continue
        position = xp.linspace(0, source - 1, length, dtype=xp.float64)
        left = position.astype(xp.int64)
        right = xp.minimum(left + 1, source - 1)
        shape = [1] * 4
        shape[axis] = length
        weight = Tensor((position - left).reshape(shape), dtype=x.dtype, device=x.device)
        a = x[:, :, left, :] if axis == 2 else x[:, :, :, left]
        b = x[:, :, right, :] if axis == 2 else x[:, :, :, right]
        x = a * (1 - weight) + b * weight
    return x


class ASPPConv(BaseLayer):
    """Convolve at spacing dilation, then normalize and activate.

    Args:
        filters (int): Positive output width.
        kernel_size (int): 1 for a projection or 3 for a spatial branch.
        dilation (int): Positive distance between kernel samples.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').

    Raises:
        ValueError: For invalid convolution dimensions or an unknown activation.
    """

    def __init__(self, filters, kernel_size, dilation, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(trainable=True)
        padding = 0 if kernel_size == 1 else dilation

        self.conv = Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False
        )
        self.norm = norm_layer()
        self.activation = get_activation(activation)

    def forward(self, x: Tensor):
        """Map (N, C, H, W) to (N, filters, H, W) with a 1x1 or 3x3 kernel."""
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class ASPP(BaseLayer):
    """Atrous spatial pyramid pooling with image context (Chen et al., 2017).

    Concatenate a pointwise projection, one 3x3 branch per rate and a
    projected global mean. A final pointwise convolution mixes their channels.

    Args:
        filters (int): Positive width of each branch and of the projection.
        atrous_rates (sequence of int): Positive spacings (default (6, 12, 18)).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').

    Raises:
        ValueError: For invalid widths, missing or invalid rates or an
            unknown activation.
    """
    def __init__(self, filters, atrous_rates=(6, 12, 18), norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(trainable=True)
        self.branches = ModuleList()

        self.branches.append(
            ASPPConv(filters, kernel_size=1, dilation=1,
                     norm_layer=norm_layer, activation=activation)
        )

        if not isinstance(atrous_rates, (list, tuple)) or not atrous_rates:
            raise ValueError(f"atrous_rates must be a nonempty sequence of positive integers, got {atrous_rates!r}")
        for r in atrous_rates:
            r = _positive(r, "atrous_rates")
            self.branches.append(
                ASPPConv(filters, kernel_size=3, dilation=r,
                         norm_layer=norm_layer, activation=activation)
            )

        self.image_pool = ASPPConv(filters, 1, 1, norm_layer, activation)
        self.project_conv = Conv2D(filters, kernel_size=1, bias=False)
        self.project_norm = norm_layer()
        self.project_act = get_activation(activation)

    def forward(self, x: Tensor):
        """Map (N, C, H, W) to (N, filters, H, W). BatchNorm training needs N > 1."""
        outs = []
        for branch in self.branches:
            outs.append(branch(x))

        # A spatially constant feature map needs no interpolation.
        pooled = self.image_pool(x.mean(axis=(2, 3), keepdims=True))
        outs.append(ops.expand(pooled, outs[0].shape))
        x = ops.concatenate(outs, axis=1)

        x = self.project_conv(x)
        x = self.project_norm(x)
        x = self.project_act(x)
        return x


class DeepLabV3(Module):
    """Segment images with DeepLabV3 (Chen et al., 2017).

    Classify the 4 * filters channels of the ASPP output at stride 2**depth.
    This variant uses the padded U-Net encoder and ordinary convolutions.
    Bilinear interpolation aligns corners and restores the exact input size.

    Args:
        num_classes (int): Logits per pixel (default 21 for Pascal VOC).
        filters (int): Initial encoder width (default 64).
        depth (int): Number of pooling steps (default 4).
        atrous_rates (sequence of int): ASPP spacings (default (6, 12, 18)).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').
        final_activation (str, callable or None): None returns raw logits
            (default). 'softmax' normalizes over classes on axis 1.
        pretrained (bool): Pretrained weights are unavailable (default False).

    Raises:
        ValueError: For invalid sizes, rates or unknown activation names.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 num_classes=21,
                 filters=64,
                 depth=4,
                 atrous_rates=(6, 12, 18),
                 norm_layer=BatchNorm2D,
                 activation="relu",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        super().__init__()
        num_classes = _positive(num_classes, "num_classes")
        filters = _positive(filters, "filters")
        depth = _positive(depth, "depth")

        self.encoder = ModuleList([
            DownBlock(filters * (2 ** i), norm_layer=norm_layer, activation=activation) for i in range(depth)
        ])

        bottleneck_filters = filters * (2 ** depth)
        self.bottleneck = DoubleConv(bottleneck_filters, norm_layer=norm_layer, activation=activation)

        self.aspp = ASPP(
            filters=4 * filters,
            atrous_rates=atrous_rates,
            norm_layer=norm_layer,
            activation=activation
        )

        self.final_conv = Conv2D(filters=num_classes, kernel_size=1, strides=1)
        self.final_act = _output_activation(final_activation)

    def forward(self, x: Tensor):
        """Map (N, C, H, W) to (N, num_classes, H, W).

        Raises:
            ValueError: For invalid input dimensions or a single image in
                training mode with BatchNorm on the global mean.
        """
        input_size = _input_size(x, len(self.encoder))
        for block in self.encoder:
            x, _ = block(x)

        x = self.bottleneck(x)
        x = self.aspp(x)
        x = self.final_conv(x)

        return self.final_act(_resize(x, input_size))


class DeepLabV3Plus(Module):
    """Segment images with a DeepLabV3+ decoder (Chen et al., 2018).

    Interpolate ASPP features to the quarter-resolution encoder map,
    concatenate its projected features and refine with two 3x3 convolutions.
    ASPP and the decoder use 4 * filters channels (256 by default).
    This variant uses the padded U-Net encoder and ordinary convolutions.
    Bilinear interpolation aligns corners and restores the exact input size.

    Args:
        num_classes (int): Logits per pixel (default 21 for Pascal VOC).
        filters (int): Initial encoder width (default 64).
        depth (int): Number of pooling steps (default 4, minimum 2).
        atrous_rates (sequence of int): ASPP spacings (default (6, 12, 18)).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').
        final_activation (str, callable or None): None returns raw logits
            (default). 'softmax' normalizes over classes on axis 1.
        low_level_filters (int or None): Skip projection width. None (default)
            scales 48 channels by filters / 64, rounding down and clipping to [1, 48].
        pretrained (bool): Pretrained weights are unavailable (default False).

    Raises:
        ValueError: For invalid sizes, rates or unknown activation names.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 num_classes=21,
                 filters=64,
                 depth=4,
                 atrous_rates=(6, 12, 18),
                 norm_layer=BatchNorm2D,
                 activation="relu",
                 final_activation=None,
                 low_level_filters=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        super().__init__()
        num_classes = _positive(num_classes, "num_classes")
        filters = _positive(filters, "filters")
        depth = _positive(depth, "depth")

        if depth < 2:
            raise ValueError(f"depth must be at least 2 for quarter-resolution features, got {depth}")
        if low_level_filters is None:
            low_level_filters = max(1, min(48, 3 * filters // 4))
        low_level_filters = _positive(low_level_filters, "low_level_filters")
        self.num_classes = num_classes
        self.depth = depth

        self.encoder = ModuleList([
            DownBlock(filters * (2 ** i), norm_layer=norm_layer, activation=activation)
            for i in range(depth)
        ])

        bottleneck_filters = filters * (2 ** depth)
        self.bottleneck = DoubleConv(bottleneck_filters,
                                     norm_layer=norm_layer,
                                     activation=activation)

        self.aspp = ASPP(filters=4 * filters,
                         atrous_rates=atrous_rates,
                         norm_layer=norm_layer,
                         activation=activation)

        self.low_level_conv = Conv2D(low_level_filters, kernel_size=1, bias=False)
        self.low_level_norm = norm_layer()
        self.low_level_act = get_activation(activation)

        self.decoder_conv1 = Conv2D(4 * filters, kernel_size=3, padding=1, bias=False)
        self.decoder_norm1 = norm_layer()
        self.decoder_act1 = get_activation(activation)

        self.decoder_conv2 = Conv2D(4 * filters, kernel_size=3, padding=1, bias=False)
        self.decoder_norm2 = norm_layer()
        self.decoder_act2 = get_activation(activation)

        # Final classifier (on decoder output)
        self.final_conv = Conv2D(filters=num_classes,
                                 kernel_size=1,
                                 strides=1)

        self.final_act = _output_activation(final_activation)

    def forward(self, x: Tensor):
        """Map (N, C, H, W) to (N, num_classes, H, W).

        Raises:
            ValueError: For invalid input dimensions or a single image in
                training mode with BatchNorm on the global mean.
        """
        input_size = _input_size(x, len(self.encoder))

        # The third skip has passed through two pools. With just two
        # stages their pooled output already has the desired resolution.
        for idx, block in enumerate(self.encoder):
            x, skip = block(x)
            if idx == 2:
                low_level = skip
        if self.depth == 2:
            low_level = x

        x = self.bottleneck(x)
        x = self.aspp(x)
        x = _resize(x, low_level.shape[2:])

        low = self.low_level_conv(low_level)
        low = self.low_level_norm(low)
        low = self.low_level_act(low)

        # ----- Concatenate & decoder -----
        x = ops.concatenate([x, low], axis=1)

        x = self.decoder_conv1(x)
        x = self.decoder_norm1(x)
        x = self.decoder_act1(x)

        x = self.decoder_conv2(x)
        x = self.decoder_norm2(x)
        x = self.decoder_act2(x)

        # ----- Final classifier & upsample to input size -----
        x = self.final_conv(x)

        return self.final_act(_resize(x, input_size))
