from numbers import Integral

from lunarlearn.core.tensor.utils import _to_tuple
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.conv_nd import Conv2D
from lunarlearn.nn.layers.conv_transpose_nd import Conv2DTranspose
from lunarlearn.core import Tensor


class DepthwiseSeparableConv2DTranspose(BaseLayer):
    """
    Upsample each channel independently and mix channels with a 1x1 convolution.

    Each stage computes activation(norm(conv(x))) with optional normalization.
    Input shape is (N, C, H, W). The depthwise Conv2DTranspose determines the
    spatial size of the output (N, filters, H_out, W_out).

    Parameters
    ----------
    filters : int
        Number of pointwise output channels.
    kernel_size : int or pair of int
        Depthwise kernel size.
    strides : int or pair of int, default=1
        Depthwise stride.
    padding : int, pair of int or 'same', default=0
        Depthwise crop as defined by ConvTransposeND.
    activation : str, callable or None, default='linear'
        Activation after each stage.
    w_init : str or callable, default='auto'
        Initializer for both linear convolutions.
    uniform : bool, default=False
        Use uniform sampling when supported.
    gain : float, default=1
        Initial weight multiplier.
    norm_layer : callable or None, default=None
        Factory for a separate normalization layer per stage.
    bias : bool, default=True
        Learn a bias in each convolution.

    Attributes
    ----------
    output_shape : tuple
        Latest pointwise shape (filters, H_out, W_out).

    Raises
    ------
    ValueError
        If filters, kernel size, stride or padding is invalid.
    """
    def __init__(
        self,
        filters,
        kernel_size,
        strides=1,
        padding=0,
        activation="linear",
        w_init="auto",
        uniform=False,
        gain=1,
        norm_layer=None,
        bias=True
    ):
        super().__init__(trainable=True)

        if isinstance(filters, bool) or not isinstance(filters, Integral) or filters <= 0:
            raise ValueError(f"filters must be a positive integer, got {filters!r}")
        self.filters = int(filters)
        self.kernel_size = _to_tuple(kernel_size, 2, name="kernel_size", minimum=1)
        self.strides = _to_tuple(strides, 2, name="strides", minimum=1)
        if isinstance(padding, str) and padding == "same":
            self.padding = padding
        else:
            widths = _to_tuple(padding, 2, name="padding", minimum=0)
            self.padding = widths[0] if isinstance(padding, Integral) else widths
        self.activation = activation
        self.w_init = w_init
        self.uniform = uniform
        self.gain = gain
        self.norm_layer = norm_layer
        self.bias = bias

        # These will be initialized on first forward call
        self.depthwise = None
        self.pointwise = None
        self.norm1 = None
        self.norm2 = None

    def initialize(self, input_shape):
        """Build both stages for an input shape (C, H, W) without the batch."""
        in_channels = input_shape[0]

        # Depthwise: groups = in_channels
        self.depthwise = Conv2DTranspose(
            filters=in_channels,  # same number of channels in depthwise
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            activation="linear",
            w_init=self.w_init,
            uniform=self.uniform,
            gain=self.gain,
            groups=in_channels,
            bias=self.bias
        )

        self.depthwise.initialize(input_shape)

        # Optional norm after depthwise
        self.norm1 = self.norm_layer() if self.norm_layer else None

        # Pointwise: 1x1 conv to mix channels
        self.pointwise = Conv2D(
            filters=self.filters,
            kernel_size=1,
            strides=1,
            padding="same",
            activation="linear",
            w_init=self.w_init,
            uniform=self.uniform,
            gain=self.gain,
            bias=self.bias
        )

        # Optional norm after pointwise
        self.norm2 = self.norm_layer() if self.norm_layer else None

        self.output_shape = (self.filters, *self.depthwise.out_spatial)

    def forward(self, X: Tensor) -> Tensor:
        """Map X of shape (N, C, H, W) to (N, filters, H_out, W_out)."""
        from lunarlearn.nn.activations.activations import get_activation

        # Lazy init on first pass
        if self.depthwise is None or self.pointwise is None:
            self.initialize(X.shape[1:])

        activation = get_activation(self.activation)

        # Users can configure both stages between initialize and first use.
        # Only pointwise still applies its settings lazily on that first call.
        if self.pointwise.W is None:
            self.depthwise._apply_param_settings()

        # Depthwise step
        out = self.depthwise(X)
        if self.norm1:
            out = self.norm1(out)
        out = activation(out)

        # Pointwise step
        out = self.pointwise(out)
        self.output_shape = out.shape[1:]
        if self.norm2:
            out = self.norm2(out)
        out = activation(out)

        return out
