from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.inception.inception import Inception
from lunarlearn.nn.layers import Conv2D, MaxPool2D, AveragePool2D, BatchNorm2D


class InceptionV1Block(Inception):
    """Return concat(path_1x1(x), path_3x3(x), path_5x5(x), pool_path(x)).

    For (N, C, H, W) input and axis=1, output shape is
    (N, f_1x1 + f_3x3 + f_5x5 + f_pool_proj, H, W). The paths follow
    GoogLeNet (Szegedy et al., Going Deeper with Convolutions, 2015,
    Table 1). This variant adds batch normalization by default.

    Parameters
    ----------
    f_1x1 : int
        Output channels of the direct 1x1 path.
    f_3x3_reduce, f_3x3 : int
        Channels after the 1x1 reduction and the 3x3 convolution.
    f_5x5_reduce, f_5x5 : int
        Channels after the 1x1 reduction and the 5x5 convolution.
    f_pool_proj : int
        Output channels of the 1x1 convolution after pooling.
    pool_type : {"max", "avg"}, default "max"
        Pooling operation with a 3x3 window and unit stride.
    norm_layer : callable or None, default BatchNorm2D
        Normalization factory after each branch convolution. None disables
        normalization and enables convolution biases.
    activation : str, callable or None, default "relu"
        Activation after each branch stage. None disables activation.
    bias : bool or None, default None
        Override all convolution biases. None enables them only when
        norm_layer is None.
    axis : int, default 1
        Concatenation axis. All other dimensions must agree.
    kernel_5x5 : int, default 5
        Kernel size of the second convolution in the 5x5 path, with "same"
        padding. The publication uses 5. torchvision uses 3 by mistake and
        keeps it so that its pretrained weights still load.

    Attributes
    ----------
    branches : list of ModuleList
        Direct, 3x3, 5x5 and pooling paths, in that order.
    """

    def __init__(
        self,
        f_1x1: int,
        f_3x3_reduce: int, f_3x3: int,
        f_5x5_reduce: int, f_5x5: int,
        f_pool_proj: int,
        pool_type: str = "max",
        norm_layer=BatchNorm2D,
        activation: str = "relu",
        bias=None,
        axis=1,
        *,
        kernel_5x5=5
    ):
        if bias is None:
            bias = norm_layer is None
        branches = []

        # Branch 1: 1x1 conv
        branches.append(ModuleList(self._make_conv_layers([
            Conv2D(filters=f_1x1, kernel_size=1, padding="same", bias=bias)
        ], norm_layer=norm_layer, activation=activation)))

        # Branch 2: 1x1 -> 3x3
        branches.append(ModuleList(self._make_conv_layers([
            Conv2D(filters=f_3x3_reduce, kernel_size=1, padding="same", bias=bias),
            Conv2D(filters=f_3x3, kernel_size=3, padding="same", bias=bias)
        ], norm_layer=norm_layer, activation=activation)))

        # Branch 3: 1x1 -> 5x5 (3x3 in torchvision)
        branches.append(ModuleList(self._make_conv_layers([
            Conv2D(filters=f_5x5_reduce, kernel_size=1, padding="same", bias=bias),
            Conv2D(filters=f_5x5, kernel_size=kernel_5x5, padding="same", bias=bias)
        ], norm_layer=norm_layer, activation=activation)))

        # Branch 4: Pool -> 1x1
        pool_layer = MaxPool2D(pool_size=3, strides=1, padding="same") if pool_type == "max" \
                    else AveragePool2D(pool_size=3, strides=1, padding="same")
        pool_branch_layers = [pool_layer]
        pool_branch_layers.extend(self._make_conv_layers([
            Conv2D(filters=f_pool_proj, kernel_size=1, padding="same", bias=bias)
        ], norm_layer=norm_layer, activation=activation))
        branches.append(ModuleList(pool_branch_layers))

        super().__init__(*branches, axis=axis)
