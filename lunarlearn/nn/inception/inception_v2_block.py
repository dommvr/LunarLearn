from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.inception.inception import Inception
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, MaxPool2D, AveragePool2D

class InceptionV2Block(Inception):
    """Concatenate four spatially aligned branches along the channel axis.

    The integer f_1x1 and f_pool_proj set the direct and pooled widths.
    The f_3x3 and f_5x5 families specify integer widths for reduction,
    horizontal and vertical convolutions, respectively. pool_type selects
    max pooling ("max", default) or average pooling. Input (N, C, H, W)
    becomes (N, f_1x1 + f_3x3_2 + f_5x5_2 + f_pool_proj, H, W).

    norm_layer (factory, default BatchNorm2D) and activation (name or
    callable, default "relu") follow each branch convolution. Pass None
    to omit the corresponding operation.
    """

    def __init__(
        self,
        f_1x1,
        f_3x3_reduce,
        f_3x3_1,
        f_3x3_2,
        f_5x5_reduce,
        f_5x5_1,
        f_5x5_2,
        f_pool_proj,
        pool_type="max",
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

        # Branch 2: 1×1 -> (1×3) -> (3×1)
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_3x3_reduce, kernel_size=1, padding="same"),
                Conv2D(f_3x3_1, kernel_size=(1, 3), padding="same"),
                Conv2D(f_3x3_2, kernel_size=(3, 1), padding="same")
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 3: 1×1 -> (1×5) -> (5×1)
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_5x5_reduce, kernel_size=1, padding="same"),
                Conv2D(f_5x5_1, kernel_size=(1, 5), padding="same"),
                Conv2D(f_5x5_2, kernel_size=(5, 1), padding="same")
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 4: Pool -> 1×1
        pool_layer = MaxPool2D(pool_size=3, strides=1, padding="same") if pool_type == "max" \
                     else AveragePool2D(pool_size=3, strides=1, padding="same")
        pool_branch_layers = [pool_layer]
        pool_branch_layers.extend(self._make_conv_layers([
            Conv2D(f_pool_proj, kernel_size=1, padding="same")
        ], norm_layer=norm_layer, activation=activation))
        branches.append(ModuleList(pool_branch_layers))

        super().__init__(*branches)
        self.norm_layer = norm_layer
        self.activation = activation
