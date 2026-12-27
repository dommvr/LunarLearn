import math
from numbers import Real

from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Conv2D, BatchNorm2D, GlobalAveragePool2D, Dense, Dropout
from lunarlearn.core import Tensor

class InvertedResidual(BaseLayer):
    """Apply a MobileNetV2 linear bottleneck (Sandler et al., 2018).

    The pointwise expansion and depthwise filter use an activation. The
    projection stays linear. Return F(x) + x for matching shapes and F(x)
    otherwise. Shape (N, C, H, W) becomes (N, out_channels, ceil(H/s), ceil(W/s)).

    Args:
        in_channels (int): Input width C.
        out_channels (int): Projection width.
        strides (int): Spatial stride s, 1 (default) or 2.
        expand_ratio (int): Channel multiplier (default 6).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str): Hidden activation (default "relu6").

    Raises:
        ValueError: For invalid strides or filter counts.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 strides=1,
                 expand_ratio=6,
                 norm_layer=BatchNorm2D,
                 activation="relu6"):
        from lunarlearn.nn.activations import get_activation
        super().__init__(trainable=True)

        if strides not in (1, 2):
            raise ValueError(f"strides must be 1 or 2, got {strides!r}")
        hidden_dim = int(in_channels * expand_ratio)
        self.use_residual = (strides == 1 and in_channels == out_channels)

        self.activation = get_activation(activation)

        # 1x1 pointwise conv (expansion)
        if expand_ratio != 1:
            self.pw_conv1 = Conv2D(filters=hidden_dim,
                                   kernel_size=1,
                                   strides=1,
                                   padding=0,
                                   bias=False)
            self.pw_norm1 = norm_layer()
        else:
            self.pw_conv1 = None
            self.pw_norm1 = None
            hidden_dim = in_channels  # to be explicit

        # 3x3 depthwise conv
        self.dw_conv = Conv2D(filters=hidden_dim,
                              kernel_size=3,
                              strides=strides,
                              padding=1,
                              groups=hidden_dim,
                              bias=False)
        self.dw_norm = norm_layer()

        # 1x1 pointwise linear (projection)
        self.pw_conv2 = Conv2D(filters=out_channels,
                               kernel_size=1,
                               strides=1,
                               padding=0,
                               bias=False)
        self.pw_norm2 = norm_layer()

    def forward(self, x: Tensor) -> Tensor:
        """Project the NCHW input and add the shortcut if shapes match."""
        identity = x

        # expansion
        if self.pw_conv1 is not None:
            x = self.pw_conv1(x)
            x = self.pw_norm1(x)
            x = self.activation(x)

        # depthwise
        x = self.dw_conv(x)
        x = self.dw_norm(x)
        x = self.activation(x)

        # projection
        x = self.pw_conv2(x)
        x = self.pw_norm2(x)

        # residual
        if self.use_residual:
            x = x + identity

        return x


class MobileNetV2(Module):
    """Classify images with MobileNetV2 (Sandler et al., 2018).

    Inverted residual blocks feed a pointwise convolution, global mean
    and linear head. Widths round to multiples of eight. Input shape
    (N, C, H, W) maps to (N, num_classes).

    Args:
        num_classes (int): Number of scores per image (default 1000).
        width_mult (float): Positive width multiplier (default 1).
        dropout_keep (float): Retention before the classifier (default 0.8,
            corresponding to a dropout probability of 0.2).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str): Hidden activation (default "relu6").
        final_activation (str or None): Output activation (default None for logits).
        pretrained (bool): Request pretrained weights (default False).

    Raises:
        ValueError: For invalid width, class count or retention probability.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 num_classes=1000,
                 width_mult=1.0,
                 dropout_keep=0.8,
                 norm_layer=BatchNorm2D,
                 activation="relu6",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        if not isinstance(width_mult, Real) or not math.isfinite(width_mult) or width_mult <= 0:
            raise ValueError(f"width_mult must be a positive finite number, got {width_mult!r}")

        def _make_divisible(v, divisor=8, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return int(new_v)

        inverted_residual_cfg = [
            # t,  c,   n, s
            [1,  16,  1, 1],
            [6,  24,  2, 2],
            [6,  32,  3, 2],
            [6,  64,  4, 2],
            [6,  96,  3, 1],
            [6, 160,  3, 2],
            [6, 320,  1, 1],
        ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = _make_divisible(1280 * max(1.0, width_mult), 8)

        self.activation = get_activation(activation)

        # Stem: conv + BN + act
        self.stem_conv = Conv2D(filters=input_channel,
                                kernel_size=3,
                                strides=2,
                                padding=1,
                                bias=False)
        self.stem_norm = norm_layer()

        # Inverted residual blocks
        self.blocks = ModuleList()
        in_c = input_channel
        for t, c, n, s in inverted_residual_cfg:
            out_c = _make_divisible(c * width_mult, 8)
            for i in range(n):
                strides = s if i == 0 else 1
                self.blocks.append(
                    InvertedResidual(
                        in_channels=in_c,
                        out_channels=out_c,
                        strides=strides,
                        expand_ratio=t,
                        norm_layer=norm_layer,
                        activation=activation,
                    )
                )
                in_c = out_c

        # Head
        self.head_conv = Conv2D(filters=last_channel,
                                kernel_size=1,
                                strides=1,
                                padding=0,
                                bias=False)
        self.head_norm = norm_layer()
        self.head_act = get_activation(activation)

        self.global_pool = GlobalAveragePool2D()
        self.dropout = Dropout(keep_prob=dropout_keep)
        self.fc = Dense(num_classes)

        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor) -> Tensor:
        """Return (N, num_classes) scores for a batch of NCHW images."""
        # Stem
        x = self.stem_conv(x)
        x = self.stem_norm(x)
        x = self.activation(x)

        # Inverted residual stack
        x = self.blocks(x)

        # Head
        x = self.head_conv(x)
        x = self.head_norm(x)
        x = self.head_act(x)

        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.fc(x)
        out = self.final_act(x)
        return out


class MobileNetV2_0_5(MobileNetV2):
    """Half-width MobileNetV2. See MobileNetV2 for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=0.5,
                         pretrained=pretrained,
                         **kwargs)


class MobileNetV2_1_0(MobileNetV2):
    """Full-width MobileNetV2. See MobileNetV2 for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.0,
                         pretrained=pretrained,
                         **kwargs)
