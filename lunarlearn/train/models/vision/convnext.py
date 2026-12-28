from numbers import Integral, Real

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Conv2D, LayerNorm, DropPath, Dense, Dropout, GlobalAveragePool2D
from lunarlearn.core import Tensor, Parameter



class ConvNeXtBlock(BaseLayer):
    """Apply a residual ConvNeXt block (Liu et al., 2022).

    A depthwise 7x7 filter and channel normalization feed two pointwise
    projections with a 4x expansion. Return x + DropPath(gamma * F(x)).
    LayerScale has one weight per channel, broadcast across batch and space.

    Args:
        dim (int): Channel count in the input and output (N, dim, H, W).
        layer_scale_init_value (float or None): Initial gamma (default 1e-6).
            None or a nonpositive value disables scaling.
        keep_prob (float): Residual branch survival probability (default 1).
        activation (str): Hidden activation (default "gelu", tanh approximation).

    Raises:
        ValueError: For an invalid channel count or survival probability.
    """

    def __init__(self,
                 dim,
                 layer_scale_init_value=1e-06,
                 keep_prob=1.0,
                 activation="gelu"):
        xp = backend.xp
        from lunarlearn.nn.activations import get_activation
        super().__init__(trainable=True)

        self.activation = get_activation(activation)

        # Depthwise 7x7 conv
        self.dw_conv = Conv2D(filters=dim,
                              kernel_size=7,
                              strides=1,
                              padding="same",
                              groups=dim,
                              bias=True)
        self.dw_norm = LayerNorm(epsilon=1e-6, axis=(1,))

        # Pointwise conv "MLP": dim -> 4*dim -> dim
        self.pw_conv1 = Conv2D(filters=4 * dim,
                               kernel_size=1,
                               strides=1,
                               padding=0,
                               bias=True)
        self.pw_conv2 = Conv2D(filters=dim,
                               kernel_size=1,
                               strides=1,
                               padding=0,
                               bias=True)
        
        # LayerScale gamma
        if layer_scale_init_value is not None and layer_scale_init_value > 0.0:
            gamma = layer_scale_init_value * xp.ones((1, dim, 1, 1), dtype=backend.DTYPE)
            self.gamma = Parameter(gamma, requires_grad=True)
            # Broadcast axes do not turn the channel vector into a matrix (D-111).
            self.gamma.unit_axes = ()
        else:
            self.gamma = None

        self.drop_path = DropPath(keep_prob)

    def forward(self, x: Tensor) -> Tensor:
        """Return an NCHW tensor of the same shape as x."""
        identity = x

        # Depthwise
        x = self.dw_conv(x)
        x = self.dw_norm(x)

        # MLP
        x = self.pw_conv1(x)
        x = self.activation(x)
        x = self.pw_conv2(x)

        # LayerScale
        if self.gamma is not None:
            gamma = self.gamma.to_compute()
            x = gamma * x

        # DropPath + residual
        x = self.drop_path(x)
        out = identity + x
        return out
    

class ConvNeXtDownsample(BaseLayer):
    """Normalize channels and halve spatial resolution (Liu et al., 2022).

    Args:
        out_channels (int): Filters in the 2x2 stride-2 projection.

    Raises:
        ValueError: If out_channels is not a positive integer.
    """

    def __init__(self, out_channels):
        super().__init__(trainable=True)

        self.norm = LayerNorm(epsilon=1e-6, axis=(1,))
        self.conv = Conv2D(filters=out_channels,
                           kernel_size=2,
                           strides=2,
                           padding=0,
                           bias=True)
        
    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, out_channels, H // 2, W // 2)."""
        x = self.norm(x)
        x = self.conv(x)
        return x
    
class ConvNeXt(Module):
    """Classify images with four ConvNeXt stages (Liu et al., 2022).

    The stem uses nonoverlapping 4x4 patches. Three stride-2 projections
    give a total stride of 32. This head normalizes each location before
    global averaging and applies dropout before the linear classifier.
    Input (N, C, H, W) with H, W >= 32 maps to (N, num_classes).

    Args:
        in_channels (int): Nominal input width (default 3). The lazy stem
            infers its actual width from the first input.
        num_classes (int): Output width (default 1000).
        depths (sequence of int): Blocks per stage (default (3, 3, 9, 3)).
        dims (sequence of int): Widths (default (96, 192, 384, 768)).
        keep_prob_dp (float): Final survival probability (default 1).
            Survival decreases linearly from 1 across all blocks.
        layer_scale_init_value (float or None): Initial scale (default 1e-6).
            None or a nonpositive value disables LayerScale.
        activation (str): Hidden activation (default "gelu").
        head_keep_prob (float): Classifier dropout retention (default 0.8).
        final_activation (str or None): Output activation (default None for logits).
        pretrained (bool): Request pretrained weights (default False).

    Raises:
        ValueError: For invalid sizes, stage configurations or probabilities.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 in_channels=3,
                 num_classes=1000,
                 depths=(3, 3, 9, 3),
                 dims=(96, 192, 384, 768),
                 keep_prob_dp=1.0,
                 layer_scale_init_value=1e-6,
                 activation="gelu",
                 head_keep_prob=0.8,
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        for name, values in (("depths", depths), ("dims", dims)):
            if not isinstance(values, (tuple, list)) or len(values) != 4 or any(
                not isinstance(v, Integral) or isinstance(v, bool) or v <= 0 for v in values
            ):
                raise ValueError(f"{name} must contain four positive integers, got {values!r}")
        if not isinstance(keep_prob_dp, Real) or not 0 < keep_prob_dp <= 1:
            raise ValueError(f"keep_prob_dp must be in (0, 1], got {keep_prob_dp!r}")

        self.stem = ModuleList([
            Conv2D(filters=dims[0],
                   kernel_size=4,
                   strides=4,
                   padding=0,
                   bias=True),
            LayerNorm(epsilon=1e-6, axis=(1,))
        ])

        # ----- Stages (stacks of ConvNeXtBlock) -----
        self.stages = ModuleList()
        total_blocks = sum(depths)
        block_idx = 0

        for stage_idx in range(4):
            stage_blocks = ModuleList()
            dim = dims[stage_idx]
            depth = depths[stage_idx]

            for _ in range(depth):
                if keep_prob_dp < 1.0:
                    drop_rate_max = 1.0 - keep_prob_dp
                    drop_rate = drop_rate_max * block_idx / max(1, total_blocks - 1)
                    keep_prob_block = 1.0 - drop_rate
                else:
                    keep_prob_block = 1.0

                stage_blocks.append(
                    ConvNeXtBlock(
                        dim=dim,
                        layer_scale_init_value=layer_scale_init_value,
                        keep_prob=keep_prob_block,
                        activation=activation
                    )
                )
                block_idx += 1

            self.stages.append(stage_blocks)
            if stage_idx < 3:
                self.stages.append(ConvNeXtDownsample(dims[stage_idx + 1]))

        # ----- Head -----
        self.head_norm = LayerNorm(epsilon=1e-6, axis=(1,))
        self.global_pool = GlobalAveragePool2D()
        self.dropout = Dropout(keep_prob=head_keep_prob)
        self.fc = Dense(num_classes)

        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor) -> Tensor:
        """Return (N, num_classes) scores for a batch of NCHW images."""
        x = self.stem(x)
        x = self.stages(x)

        x = self.head_norm(x)
        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.fc(x)
        out = self.final_act(x)
        return out


class ConvNeXtTiny(ConvNeXt):
    """ConvNeXt-Tiny with depths (3, 3, 9, 3) and initial width 96.

    See ConvNeXt for arguments and shapes.
    """

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(
            num_classes=num_classes,
            depths=(3, 3, 9, 3),
            dims=(96, 192, 384, 768),
            keep_prob_dp=0.9,
            layer_scale_init_value=1e-6,
            pretrained=pretrained,
            **kwargs
        )


class ConvNeXtSmall(ConvNeXt):
    """ConvNeXt-Small with depths (3, 3, 27, 3) and initial width 96.

    See ConvNeXt for arguments and shapes.
    """

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(
            num_classes=num_classes,
            depths=(3, 3, 27, 3),
            dims=(96, 192, 384, 768),
            keep_prob_dp=0.9,
            layer_scale_init_value=1e-6,
            pretrained=pretrained,
            **kwargs
        )


class ConvNeXtBase(ConvNeXt):
    """ConvNeXt-Base with depths (3, 3, 27, 3) and initial width 128.

    See ConvNeXt for arguments and shapes.
    """

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(
            num_classes=num_classes,
            depths=(3, 3, 27, 3),
            dims=(128, 256, 512, 1024),
            keep_prob_dp=0.9,
            layer_scale_init_value=1e-6,
            pretrained=pretrained,
            **kwargs
        )


class ConvNeXtLarge(ConvNeXt):
    """ConvNeXt-Large with depths (3, 3, 27, 3) and initial width 192.

    See ConvNeXt for arguments and shapes.
    """

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(
            num_classes=num_classes,
            depths=(3, 3, 27, 3),
            dims=(192, 384, 768, 1536),
            keep_prob_dp=0.8,
            layer_scale_init_value=1e-6,
            pretrained=pretrained,
            **kwargs
        )


class ConvNeXtXLarge(ConvNeXt):
    """ConvNeXt-XLarge with depths (3, 3, 27, 3) and initial width 256.

    See ConvNeXt for arguments and shapes.
    """

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(
            num_classes=num_classes,
            depths=(3, 3, 27, 3),
            dims=(256, 512, 1024, 2048),
            keep_prob_dp=0.7,
            layer_scale_init_value=1e-6,
            pretrained=pretrained,
            **kwargs
        )