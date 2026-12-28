import math
from numbers import Real

from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Conv2D, GlobalAveragePool2D, Dense, BatchNorm2D, Dropout, DropPath
from lunarlearn.core import Tensor



class SEBlock(BaseLayer):
    """Rescale channels with squeeze and excitation (Hu et al., 2018).

    For spatial mean m, return x * sigmoid(W2 activation(W1 m + b1) + b2).
    Input and output have shape (N, in_channels, H, W).

    Args:
        in_channels (int): Channels of the gated tensor.
        se_ratio (float): Fraction retained by the hidden layer (default 0.25).
        activation (str): Hidden activation (default "swish").
        reduction_channels (int or None): Width before expansion in MBConv.
            Defaults to in_channels for a standalone gate.

    Raises:
        ValueError: If in_channels is not a positive integer.
    """

    def __init__(self, in_channels, se_ratio=0.25, activation="swish", *, reduction_channels=None):
        super().__init__(trainable=True)
        if reduction_channels is None:
            reduction_channels = in_channels
        reduce = max(1, int(reduction_channels * se_ratio))

        self.pool = GlobalAveragePool2D()
        self.fc1 = Dense(nodes=reduce, activation=activation)
        self.fc2 = Dense(nodes=in_channels, activation="sigmoid")

    def forward(self, x: Tensor):
        """Scale each NCHW feature map by its sample's channel gate."""
        s = self.pool(x)
        s = self.fc1(s)
        s = self.fc2(s)
        s = s.reshape(s.shape[0], s.shape[1], 1, 1)
        out = x * s
        return out
    

class MBConv(BaseLayer):
    """Apply an EfficientNet mobile inverted bottleneck (Tan and Le, 2019).

    Expand channels, filter them independently, apply SE and project linearly.
    For matching shapes return x + DropPath(F(x)), otherwise return F(x).
    Input (N, C, H, W) maps to (N, out_channels, ceil(H/s), ceil(W/s)).

    Args:
        in_channels (int): Input width C.
        out_channels (int): Projection width.
        kernel_size (int): Depthwise filter size (default 3).
        strides (int): Spatial stride s, 1 (default) or 2.
        expand_ratio (int): Channel multiplier (default 6).
        se_ratio (float): SE hidden width as a fraction of C (default 0.25).
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str): Nonlinearity (default "swish").
        keep_prob_dp (float): Residual survival probability (default 1).

    Raises:
        ValueError: For invalid strides, filter sizes or survival probability.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 strides=1,
                 expand_ratio=6,
                 se_ratio=0.25,
                 norm_layer=BatchNorm2D,
                 activation="swish",
                 keep_prob_dp=1.0):
        from lunarlearn.nn.activations import get_activation
        super().__init__(trainable=True)

        if strides not in (1, 2):
            raise ValueError(f"strides must be 1 or 2, got {strides!r}")
        self.use_residual = (strides == 1 and in_channels == out_channels)

        self.activation = get_activation(activation)

        mid_channels = in_channels * expand_ratio

        if expand_ratio != 1:
            self.expand_conv = Conv2D(filters=mid_channels,
                                      kernel_size=1,
                                      strides=1,
                                      padding=0,
                                      bias=False)
            self.expand_norm = norm_layer()
        else:
            self.expand_conv = None
            self.expand_norm = None

        self.dw_conv = Conv2D(filters=mid_channels,
                              kernel_size=kernel_size,
                              strides=strides,
                              padding="same",
                              groups=mid_channels,
                              bias=False)
        self.dw_norm = norm_layer()

        # Gate all expanded channels. Use the original width for the reduction
        # because dividing se_ratio by the expansion can lose a unit to rounding.
        self.se = SEBlock(in_channels=mid_channels,
                          reduction_channels=in_channels,
                          se_ratio=se_ratio,
                          activation=activation)
        
        self.project_conv = Conv2D(filters=out_channels,
                                   kernel_size=1,
                                   strides=1,
                                   padding=0,
                                   bias=False)
        self.project_norm = norm_layer()

        self.drop_path = DropPath(keep_prob_dp)

    def forward(self, x: Tensor):
        """Return the projected NCHW features with a shortcut when shapes match."""
        identity = x

        if self.expand_conv is not None:
            x = self.expand_conv(x)
            x = self.expand_norm(x)
            x = self.activation(x)

        x = self.dw_conv(x)
        x = self.dw_norm(x)
        x = self.activation(x)

        x = self.se(x)

        x = self.project_conv(x)
        x = self.project_norm(x)

        if self.use_residual:
            x = self.drop_path(x)
            x = x + identity
        return x
    

class EfficientNet(Module):
    """Classify images with EfficientNet (Tan and Le, 2019).

    Scale the B0 widths to multiples of eight and repeat each stage
    ceil(depth_mult * repeats) times. Global average pooling and a linear
    classifier map (N, C, H, W) to (N, num_classes). All variants use the
    same default dropout and accept variable image sizes.

    Args:
        num_classes (int): Output width (default 1000).
        width_mult (float): Channel multiplier (default 1).
        depth_mult (float): Repeat multiplier (default 1).
        keep_prob (float): Classifier dropout retention (default 0.8).
        keep_prob_dp (float): Final survival probability in a linear schedule
            starting at 1 (default 0.8). Only shortcuts use stochastic depth.
        norm_layer (callable): Normalization factory (default BatchNorm2D).
        activation (str): Hidden activation (default "swish").
        final_activation (str or None): Output activation (default None for logits).
        pretrained (bool): Request pretrained weights (default False).

    Raises:
        ValueError: For nonpositive sizes, invalid multipliers or probabilities.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 num_classes=1000,
                 width_mult=1.0,
                 depth_mult=1.0,
                 keep_prob=0.8,
                 keep_prob_dp=0.8,
                 norm_layer=BatchNorm2D,
                 activation="swish",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        for name, value in (("width_mult", width_mult), ("depth_mult", depth_mult)):
            if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        if not isinstance(keep_prob_dp, Real) or not 0 < keep_prob_dp <= 1:
            raise ValueError(f"keep_prob_dp must be in (0, 1], got {keep_prob_dp!r}")

        def round_filters(filters, width_mult=width_mult, depth_divisor=8, min_depth=None):
            filters *= width_mult
            min_depth = min_depth or depth_divisor
            new_filters = max(min_depth,
                            int(filters + depth_divisor / 2) // depth_divisor * depth_divisor)
            # avoid going down by >10%
            if new_filters < 0.9 * filters:
                new_filters += depth_divisor
            return int(new_filters)

        def round_repeats(repeats):
            return math.ceil(repeats * depth_mult)
        
        # ----- MBConv configuration (EfficientNet-B0) -----
        # (expansion, kernel, out_c, num_blocks, stride)
        blocks_cfg = [
            (1, 3, 16, 1, 1),
            (6, 3, 24, 2, 2),
            (6, 5, 40, 2, 2),
            (6, 3, 80, 3, 2),
            (6, 5, 112, 3, 1),
            (6, 5, 192, 4, 2),
            (6, 3, 320, 1, 1),
        ]
        
        total_blocks = sum(round_repeats(n) for (_, _, _, n, _) in blocks_cfg)
        block_idx = 0
        
        # ----- Stem -----
        out_channels = round_filters(32)
        self.stem_conv = Conv2D(filters=out_channels,
                                kernel_size=3,
                                strides=2,
                                padding=1,
                                bias=False)
        self.stem_norm = norm_layer()
        self.activation = get_activation(activation)

        in_channels = out_channels

        self.blocks = ModuleList()
        for (exp, k, c, n, s) in blocks_cfg:
            out_c = round_filters(c)
            repeats = round_repeats(n)

            for i in range(repeats):
                stride = s if i == 0 else 1

                # linear schedule from keep_prob=1.0 -> keep_prob_dp
                if keep_prob_dp < 1.0:
                    # drop_connect_rate for last block = 1 - keep_prob_dp
                    drop_rate_max = 1.0 - keep_prob_dp
                    drop_rate = drop_rate_max * block_idx / max(1, total_blocks - 1)
                    keep_prob_block = 1.0 - drop_rate
                else:
                    keep_prob_block = 1.0

                self.blocks.append(
                    MBConv(in_channels=in_channels,
                           out_channels=out_c,
                           kernel_size=k,
                           strides=stride,
                           expand_ratio=exp,
                           se_ratio=0.25,
                           norm_layer=norm_layer,
                           activation=activation,
                           keep_prob_dp=keep_prob_block)
                )

                in_channels = out_c
                block_idx += 1

        # ----- Head -----
        head_channels = round_filters(1280)
        self.head_conv = Conv2D(filters=head_channels,
                                kernel_size=1,
                                strides=1,
                                padding=0,
                                bias=False)
        self.head_norm = norm_layer()

        self.global_pool = GlobalAveragePool2D()
        self.dropout = Dropout(keep_prob)
        self.fc = Dense(num_classes)

        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor):
        """Return (N, num_classes) scores for a batch of NCHW images."""
        x = self.stem_conv(x)
        x = self.stem_norm(x)
        x = self.activation(x)

        x = self.blocks(x)

        x = self.head_conv(x)
        x = self.head_norm(x)
        x = self.activation(x)

        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.fc(x)
        out = self.final_act(x)
        return out
    

class EfficientNetB0(EfficientNet):
    """EfficientNet-B0 with width 1 and depth 1. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.0,
                         depth_mult=1.0,
                         pretrained=pretrained,
                         **kwargs)
        

class EfficientNetB1(EfficientNet):
    """EfficientNet-B1 with width 1 and depth 1.1. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.0,
                         depth_mult=1.1,
                         pretrained=pretrained,
                         **kwargs)


class EfficientNetB2(EfficientNet):
    """EfficientNet-B2 with width 1.1 and depth 1.2. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.1,
                         depth_mult=1.2,
                         pretrained=pretrained,
                         **kwargs)


class EfficientNetB3(EfficientNet):
    """EfficientNet-B3 with width 1.2 and depth 1.4. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.2,
                         depth_mult=1.4,
                         pretrained=pretrained,
                         **kwargs)
        

class EfficientNetB4(EfficientNet):
    """EfficientNet-B4 with width 1.4 and depth 1.8. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.4,
                         depth_mult=1.8,
                         pretrained=pretrained,
                         **kwargs)
        

class EfficientNetB5(EfficientNet):
    """EfficientNet-B5 with width 1.6 and depth 2.2. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.6,
                         depth_mult=2.2,
                         pretrained=pretrained,
                         **kwargs)
        

class EfficientNetB6(EfficientNet):
    """EfficientNet-B6 with width 1.8 and depth 2.6. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=1.8,
                         depth_mult=2.6,
                         pretrained=pretrained,
                         **kwargs)
        

class EfficientNetB7(EfficientNet):
    """EfficientNet-B7 with width 2 and depth 3.1. See EfficientNet for options and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes,
                         width_mult=2.0,
                         depth_mult=3.1,
                         pretrained=pretrained,
                         **kwargs)
