from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.inception.inception import Inception
from lunarlearn.nn.layers import BatchNorm2D, Conv2D, MaxPool2D, AveragePool2D

class InceptionV2Block(Inception):
    """Return concat(path_1x1(x), path_3(x), path_5(x), pool_path(x)).

    Input (N, C, H, W) produces output
    (N, f_1x1 + f_3x3_2 + f_5x5_2 + f_pool_proj, H, W).
    This simplifies Szegedy et al., Rethinking the Inception Architecture
    for Computer Vision (2016, Fig. 6). It uses 1x3 then 3x1 and 1x5 then
    5x1 in separate paths in place of single and repeated 7-wide pairs.
    Max pooling, the default of the pooling path, is a deviation as well:
    Inception-v3 and torchvision average there, which pool_type="avg" selects.

    Parameters
    ----------
    f_1x1 : int
        Output channels of the direct 1x1 path.
    f_3x3_reduce, f_3x3_1, f_3x3_2 : int
        Channels after the 1x1, 1x3 and 3x1 convolutions.
    f_5x5_reduce, f_5x5_1, f_5x5_2 : int
        Channels after the 1x1, 1x5 and 5x1 convolutions.
    f_pool_proj : int
        Output channels of the 1x1 convolution after pooling.
    pool_type : {"max", "avg"}, default "max"
        Pooling operation with a 3x3 window and unit stride.
    norm_layer : callable or None, default BatchNorm2D
        Normalization factory after each branch convolution. None disables
        normalization and enables convolution biases.
    activation : str, callable or None, default "relu"
        Activation after each branch stage. None disables activation.

    Attributes
    ----------
    branches : list of ModuleList
        Direct, two factorized and pooling paths, in that order.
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
        bias = norm_layer is None
        branches = []

        # Branch 1: 1×1 conv
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_1x1, kernel_size=1, padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 2: 1×1 -> (1×3) -> (3×1)
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_3x3_reduce, kernel_size=1, padding="same", bias=bias),
                Conv2D(f_3x3_1, kernel_size=(1, 3), padding="same", bias=bias),
                Conv2D(f_3x3_2, kernel_size=(3, 1), padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 3: 1×1 -> (1×5) -> (5×1)
        branches.append(
            ModuleList(self._make_conv_layers([
                Conv2D(f_5x5_reduce, kernel_size=1, padding="same", bias=bias),
                Conv2D(f_5x5_1, kernel_size=(1, 5), padding="same", bias=bias),
                Conv2D(f_5x5_2, kernel_size=(5, 1), padding="same", bias=bias)
            ], norm_layer=norm_layer, activation=activation))
        )

        # Branch 4: Pool -> 1×1
        pool_layer = MaxPool2D(pool_size=3, strides=1, padding="same") if pool_type == "max" \
                     else AveragePool2D(pool_size=3, strides=1, padding="same")
        pool_branch_layers = [pool_layer]
        pool_branch_layers.extend(self._make_conv_layers([
            Conv2D(f_pool_proj, kernel_size=1, padding="same", bias=bias)
        ], norm_layer=norm_layer, activation=activation))
        branches.append(ModuleList(pool_branch_layers))

        super().__init__(*branches)
        self.norm_layer = norm_layer
        self.activation = activation
