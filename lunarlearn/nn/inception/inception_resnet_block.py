from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.inception.inception import _ResidualInception
from lunarlearn.nn.layers import BatchNorm2D, Conv2D


class InceptionResNetBlock(_ResidualInception):
    """Compute activation(x + scale * expand(concat(branches(x)))).

    Input and output have shape (N, C, H, W). This adapts Inception-ResNet-A
    (Szegedy et al., Inception-v4, Inception-ResNet and the Impact of Residual
    Connections on Learning, 2017, Figs. 10 and 16). The third path uses one
    5x5 convolution in place of two consecutive 3x3 convolutions.

    Parameters
    ----------
    f_1x1 : int
        Output channels of the direct 1x1 path.
    f_3x3_reduce, f_3x3 : int
        Channels after the 1x1 reduction and the 3x3 convolution.
    f_5x5_reduce, f_5x5 : int
        Channels after the 1x1 reduction and the 5x5 convolution.
    scale : float, default 0.1
        Multiplier for the projected residual.
    norm_layer : callable or None, default BatchNorm2D
        Normalization factory after each branch convolution. None disables
        normalization and enables convolution biases.
    activation : str, callable or None, default "relu"
        Activation after each branch stage and after addition. None disables both.

    Attributes
    ----------
    branches : list of ModuleList
        Parallel paths in concatenation order.
    expand : Conv2D or None
        Created on first use. A biased 1x1 convolution maps the concatenated
        channels to C without normalization or activation.
    """

    def __init__(
        self,
        f_1x1,
        f_3x3_reduce,
        f_3x3,
        f_5x5_reduce,
        f_5x5,
        scale=0.1,
        norm_layer=BatchNorm2D,
        activation="relu"
    ):
        bias = norm_layer is None
        branches = []

        # Branch 1: 1×1 conv
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_1x1, kernel_size=1, padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 2: 1×1 -> 3×3
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_3x3_reduce, kernel_size=1, padding="same", bias=bias),
                Conv2D(f_3x3, kernel_size=3, padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 3: 1×1 -> 5×5
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_5x5_reduce, kernel_size=1, padding="same", bias=bias),
                Conv2D(f_5x5, kernel_size=5, padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        super().__init__(*branches)
        self.norm_layer = norm_layer
        self.activation = activation
        self.scale = scale
        self.expand = None
