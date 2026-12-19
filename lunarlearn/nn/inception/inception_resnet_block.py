from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.inception.inception import _ResidualInception
from lunarlearn.nn.layers import BatchNorm2D, Conv2D


class InceptionResNetBlock(_ResidualInception):
    """Apply activation(shortcut(x) + scale * concatenated branches).

    Integer f_1x1 and f_3x3 set branch output widths, and f_3x3_reduce
    sets the width before the 3x3 convolution. The 5x5 branch uses
    f_5x5 and f_5x5_reduce analogously.
    For (N, C, H, W) input the output preserves N, H and W. A 1x1
    shortcut matches C to the sum of branch widths if needed. The
    residual scale (float) defaults to 0.1.

    norm_layer (factory, default BatchNorm2D) and activation (name or
    callable, default "relu") follow each branch convolution. Pass None
    to omit the corresponding operation.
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
        branches = []

        # Branch 1: 1×1 conv
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_1x1, kernel_size=1, padding="same")
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 2: 1×1 -> 3×3
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_3x3_reduce, kernel_size=1, padding="same"),
                Conv2D(f_3x3, kernel_size=3, padding="same")
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 3: 1×1 -> 5×5
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_5x5_reduce, kernel_size=1, padding="same"),
                Conv2D(f_5x5, kernel_size=5, padding="same")
            ], norm_layer=norm_layer, activation=activation))
        )

        super().__init__(*branches)
        self.norm_layer = norm_layer
        self.activation = activation
        self.scale = scale
        self.shortcut = None
