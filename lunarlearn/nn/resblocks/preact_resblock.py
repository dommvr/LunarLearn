from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D


class PreActResBlock(BaseResBlock):
    """Normalize and activate before each of two 3x3 convolutions.

    He et al. (2016), Identity Mappings in Deep Residual Networks, appendix.
    Let P_i = activation(norm_i). The output is conv2(P_2(conv1(P_1(x)))) + S.
    S is x for equal shapes or a bare 1x1 projection of P_1(x).

    Args:
        filters (int): Number of output channels.
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory before each activation
            (default BatchNorm2D). With None, P_i is just the activation.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    F(x) + S(x) without a final activation with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If a channel count or stride is not a positive integer.
    """

    _normalize_projection = False

    def __init__(self, filters, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters=filters, strides=strides, norm_layer=norm_layer, activation=activation)

        self.norm1 = norm_layer() if norm_layer else None
        bias = norm_layer is None
        self.conv1 = Conv2D(filters, kernel_size=3, strides=strides, padding="same", bias=bias)
        self.norm2 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(filters, kernel_size=3, strides=1, padding="same", bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, sharing P_1(x) with any projection."""
        from lunarlearn.nn.activations import get_activation
        activation = get_activation(self.activation)

        first = activation(self.norm1(x) if self.norm1 is not None else x)
        identity = self._shortcut_output(x, first)

        out = self.conv1(first)
        if self.norm2:
            out = self.norm2(out)
        out = activation(out)
        out = self.conv2(out)

        # Residual fusion
        if callable(self.use_shortcut):
            out = self.use_shortcut(out, identity)
        elif self.use_shortcut:
            out += identity

        return out