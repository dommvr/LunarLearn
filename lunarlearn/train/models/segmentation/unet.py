from functools import partial
from numbers import Integral

from lunarlearn.nn.activations.activations import get_activation, softmax
from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Conv2D, BatchNorm2D, Conv2DTranspose, MaxPool2D, Activation
from lunarlearn.core import ops


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _output_activation(name):
    """For NCHW tensors, normalize classes separately at every pixel."""
    activation = get_activation(name)
    return partial(activation, axis=1) if activation is softmax else activation


class DoubleConv(BaseLayer):
    """Apply two padded 3x3 convolutions, each followed by normalization and activation.

    Args:
        filters (int): Positive output width of both convolutions.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Elementwise function (default 'relu').

    Raises:
        ValueError: For an invalid width or unknown activation name.
    """

    def __init__(self, filters, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(trainable=True)
        self.conv1 = Conv2D(filters, kernel_size=3, padding=1, bias=False)
        self.norm1 = norm_layer()
        self.conv2 = Conv2D(filters, kernel_size=3, padding=1, bias=False)
        self.norm2 = norm_layer()

        self.activation = get_activation(activation)

    def forward(self, x):
        """Map (N, C, H, W) to (N, filters, H, W)."""
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.norm2(x)
        out = self.activation(x)
        return out


class DownBlock(BaseLayer):
    """Apply DoubleConv and halve both spatial axes by 2x2 max pooling.

    Args:
        filters (int): Positive skip and output width.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').

    Raises:
        ValueError: For an invalid width or unknown activation name.
    """

    def __init__(self, filters, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(trainable=True)
        self.doubleconv = DoubleConv(filters, norm_layer, activation)
        self.pool = MaxPool2D(pool_size=2, strides=2)

    def forward(self, x):
        """Return pooled (N, F, H//2, W//2) and full (N, F, H, W) maps for NCHW input."""
        skip = self.doubleconv(x)
        out = self.pool(skip)
        return out, skip


class UpBlock(BaseLayer):
    """Double the resolution, concatenate the matching skip and apply DoubleConv.

    Args:
        filters (int): Positive skip and output width F.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').
        mode (str): 'bilinear' (default) followed by a normalized 3x3
            convolution or 'transpose' ('transposed') for a learned 2x2 up-convolution.

    Raises:
        ValueError: For an invalid width, mode or activation name.
    """

    def __init__(self, filters, norm_layer=BatchNorm2D, activation="relu", mode="bilinear"):
        super().__init__(trainable=True)
        if mode not in ("bilinear", "transpose", "transposed"):
            raise ValueError(f"mode must be 'bilinear', 'transpose' or 'transposed', got {mode!r}")
        self.bilinear = ModuleList([
            Conv2D(filters, kernel_size=3, padding=1, bias=False),
            norm_layer(),
            Activation(activation)
        ]) if mode == "bilinear" else None
        self.convtrans = Conv2DTranspose(filters, kernel_size=2, strides=2) if mode != "bilinear" else None
        self.doubleconv = DoubleConv(filters, norm_layer, activation)

    def forward(self, x, skip):
        """Fuse x (N, 2F, H, W) with skip (N, F, 2H, 2W) and return a map shaped like skip."""
        if self.convtrans is not None:
            x = self.convtrans(x)
        else:
            x = ops.upsample(x, scale_factor=2, mode="bilinear")
            x = self.bilinear(x)
        x = ops.concatenate([x, skip], axis=1)
        out = self.doubleconv(x)
        return out


class UNet(Module):
    """Segment images with U-Net (Ronneberger et al., 2015).

    Level i has filters * 2**i channels, with i from 0 to depth at the
    bottleneck and back to 0. Padded convolutions preserve the image borders,
    so the encoder features need no cropping. This variant adds normalization
    and omits the bias before each normalization.

    Args:
        num_classes (int): Number of logits per pixel (default 2). Use 1
            with BinaryCrossEntropyWithLogits for a binary mask.
        filters (int): Initial channel count (default 64).
        depth (int): Number of pooling steps (default 4).
        mode (str): 'transpose' (default, also 'transposed') or 'bilinear'.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str or callable): Hidden activation (default 'relu').
        final_activation (str, callable or None): None returns raw logits
            (default). 'softmax' normalizes over classes on axis 1.
        pretrained (bool): Pretrained weights are unavailable (default False).

    Raises:
        ValueError: For nonpositive or noninteger sizes, an invalid mode or
            an unknown activation name.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self, num_classes=2, filters=64, depth=4, mode="transpose", norm_layer=BatchNorm2D,
                 activation="relu", final_activation=None, pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        super().__init__()
        num_classes = _positive(num_classes, "num_classes")
        filters = _positive(filters, "filters")
        depth = _positive(depth, "depth")
        widths = [filters * 2**i for i in range(depth)]
        self.encoder = ModuleList([DownBlock(c, norm_layer, activation) for c in widths])
        self.bottleneck = DoubleConv(filters * 2**depth, norm_layer, activation)
        self.decoder = ModuleList([UpBlock(c, norm_layer, activation, mode) for c in reversed(widths)])
        self.final_conv = Conv2D(num_classes, kernel_size=1)

        self.final_activation = _output_activation(final_activation)

    def forward(self, x):
        """Map (N, C, H, W) to (N, num_classes, H, W).

        Raises:
            ValueError: Unless images are NCHW and both spatial dimensions
                are positive multiples of 2**depth.
        """
        step = 2 ** len(self.encoder)
        if x.ndim != 4:
            raise ValueError(f"Expected (N, C, H, W), got {x.shape}")
        h, w = x.shape[2:]
        if h < step or w < step or h % step or w % step:
            def nearest(n):
                lower = max(step, n // step * step)
                return str(lower) if n <= lower else f"{lower} or {lower + step}"

            raise ValueError(f"Height and width must be multiples of {step}, got {h} x {w}. "
                             f"Use height {nearest(h)} and width {nearest(w)}.")
        skips = []
        for block in self.encoder:
            x, skip = block(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for block, skip in zip(self.decoder, reversed(skips), strict=True):
            x = block(x, skip)

        x = self.final_conv(x)
        out = self.final_activation(x)
        return out
