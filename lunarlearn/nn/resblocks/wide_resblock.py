from lunarlearn.nn.resblocks.preact_resblock import PreActResBlock
from lunarlearn.nn.layers import BatchNorm2D


class WideResBlock(PreActResBlock):
    """Widen the two 3x3 convolutions of a pre-activation WRN block.

    Following Zagoruyko and Komodakis (2016), Wide Residual Networks,
    reference function block (without dropout), let P_i = activation(norm_i).
    The output is conv2(P_2(conv1(P_1(x)))) + S, where S is x for equal
    shapes or a bare 1x1 projection of P_1(x). There is no final activation.

    Args:
        filters (int): Base number of filters for the block.
        widen_factor (int): Factor to widen the number of filters (default: 2).
        strides (int): Stride of the first convolution (default 1).
        norm_layer (callable or None): Normalization factory (default BatchNorm2D) or None to disable.
        activation (str or callable): Activation function (default: "relu").

    For input (N, C, H, W), the output shape is
    (N, filters * widen_factor, ceil(H / strides), ceil(W / strides)).

    Raises:
        ValueError: If filters, widen_factor or strides is not a positive integer.
    """
    def __init__(self, filters, widen_factor=2, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        self._positive_int("filters", filters)
        self._positive_int("widen_factor", widen_factor)
        super().__init__(filters * widen_factor, strides=strides, norm_layer=norm_layer, activation=activation)
