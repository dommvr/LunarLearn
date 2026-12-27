from functools import partial

from lunarlearn.nn import Module
from lunarlearn.nn.layers import BaseLayer, Conv2D, MaxPool2D, GlobalAveragePool2D, Dropout, Dense, BatchNorm2D
from lunarlearn.nn.inception import InceptionV1Block
from lunarlearn.core import Tensor

# torchvision uses this epsilon in GoogLeNet instead of the usual 1e-5.
_BATCH_NORM = partial(BatchNorm2D, epsilon=1e-3)


class ConvBlock(BaseLayer):
    """Compute activation(norm(conv(x))) for (N, C, H, W) input.

    Parameters
    ----------
    filters : int
        Output channels.
    kernel_size, strides, padding : int, tuple or str
        Options of Conv2D. Defaults are strides=1 and padding=0.
    norm_layer : callable or None, default None
        Normalization factory. None skips normalization.
    activation : str, callable or None, default "relu"
        Function applied last. None leaves the values unchanged.
    bias : bool or None, default None
        Bias of the convolution. None enables it only without normalization,
        because the normalization subtracts the mean and adds its own offset.
    """

    def __init__(self,
                 filters,
                 kernel_size,
                 strides=1,
                 padding=0,
                 norm_layer=None,
                 activation="relu",
                 bias=None):
        from lunarlearn.nn.activations import get_activation
        super().__init__(trainable=True)

        if bias is None:
            bias = norm_layer is None
        self.conv = Conv2D(filters=filters,
                           kernel_size=kernel_size,
                           strides=strides,
                           padding=padding,
                           bias=bias)
        self.norm = norm_layer() if norm_layer is not None else None
        self.activation = get_activation(activation)

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, filters, H_out, W_out)."""
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        out = self.activation(x)
        return out


class GoogLeNet(Module):
    """Classify images with nine Inception blocks (Szegedy et al., 2015).

    The stem applies a 7x7 convolution with stride 2, max pooling, 1x1 and 3x3
    convolutions and max pooling. Stages 3, 4 and 5 stack 2, 5 and 2 blocks
    with max pooling between the stages, so the resolution drops 32 times in
    total. Global average pooling, dropout and a dense layer give the logits.
    With 1000 classes the model has 6,624,904 parameters.

    The layout equals torchvision.models.googlenet with aux_logits=False, which
    differs from the publication (Going Deeper with Convolutions, Table 1):

    - Batch normalization follows every convolution. It replaces the local
      response normalization of the stem.
    - The "5x5" path of the blocks has 3x3 kernels, a known mistake that
      torchvision keeps for its pretrained weights.
    - The pooling before stage 5 has a 2x2 window instead of 3x3.
    - Dropout removes 20% of the features instead of 40%.
    - There are no auxiliary classifiers.

    All four pooling layers use stride 2 without padding and ceil_mode=True.
    A side of n cells shrinks to floor(n / 2) in the 3x3 layers and to
    ceil(n / 2) in the 2x2 layer, e.g. 224 -> 112 -> 56 -> 28 -> 14 -> 7.

    Args:
        num_classes (int): Number of output logits (default 1000).
        norm_layer (callable or None): Normalization factory of all convolutions.
            The default is BatchNorm2D with epsilon=1e-3. None disables
            normalization and enables the biases of the convolutions.
        keep_prob (float): Probability of keeping a feature before the dense layer (default 0.8).
        activation (str, callable or None): Activation after every convolution (default "relu").
        final_activation (str, callable or None): Function applied to the
            logits. None (default) returns raw logits.
        pretrained (bool): Not available yet (default False).

    Input has shape (N, C, H, W) with H, W >= 15 and output (N, num_classes).

    Raises:
        NotImplementedError: If pretrained is True.
        ValueError: If num_classes is not a positive integer, keep_prob is
            outside (0, 1] or an image is too small for the pooling layers.
    """

    def __init__(self,
                 num_classes=1000,
                 norm_layer=_BATCH_NORM,
                 keep_prob=0.8,
                 activation="relu",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        self.conv1 = ConvBlock(filters=64,
                               kernel_size=7,
                               strides=2,
                               padding=3,
                               norm_layer=norm_layer,
                               activation=activation)
        self.pool1 = MaxPool2D(pool_size=3, strides=2, ceil_mode=True)

        self.conv2a = ConvBlock(filters=64,
                                kernel_size=1,
                                strides=1,
                                padding=0,
                                norm_layer=norm_layer,
                                activation=activation)
        self.conv2b = ConvBlock(filters=192,
                                kernel_size=3,
                                strides=1,
                                padding=1,
                                norm_layer=norm_layer,
                                activation=activation)
        self.pool2 = MaxPool2D(pool_size=3, strides=2, ceil_mode=True)

        self.inception3a = InceptionV1Block(f_1x1=64,
                                            f_3x3_reduce=96,
                                            f_3x3=128,
                                            f_5x5_reduce=16,
                                            f_5x5=32,
                                            f_pool_proj=32,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception3b = InceptionV1Block(f_1x1=128,
                                            f_3x3_reduce=128,
                                            f_3x3=192,
                                            f_5x5_reduce=32,
                                            f_5x5=96,
                                            f_pool_proj=64,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.pool3 = MaxPool2D(pool_size=3, strides=2, ceil_mode=True)

        self.inception4a = InceptionV1Block(f_1x1=192,
                                            f_3x3_reduce=96,
                                            f_3x3=208,
                                            f_5x5_reduce=16,
                                            f_5x5=48,
                                            f_pool_proj=64,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception4b = InceptionV1Block(f_1x1=160,
                                            f_3x3_reduce=112,
                                            f_3x3=224,
                                            f_5x5_reduce=24,
                                            f_5x5=64,
                                            f_pool_proj=64,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception4c = InceptionV1Block(f_1x1=128,
                                            f_3x3_reduce=128,
                                            f_3x3=256,
                                            f_5x5_reduce=24,
                                            f_5x5=64,
                                            f_pool_proj=64,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception4d = InceptionV1Block(f_1x1=112,
                                            f_3x3_reduce=144,
                                            f_3x3=288,
                                            f_5x5_reduce=32,
                                            f_5x5=64,
                                            f_pool_proj=64,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception4e = InceptionV1Block(f_1x1=256,
                                            f_3x3_reduce=160,
                                            f_3x3=320,
                                            f_5x5_reduce=32,
                                            f_5x5=128,
                                            f_pool_proj=128,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.pool4 = MaxPool2D(pool_size=2, strides=2, ceil_mode=True)

        self.inception5a = InceptionV1Block(f_1x1=256,
                                            f_3x3_reduce=160,
                                            f_3x3=320,
                                            f_5x5_reduce=32,
                                            f_5x5=128,
                                            f_pool_proj=128,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)
        self.inception5b = InceptionV1Block(f_1x1=384,
                                            f_3x3_reduce=192,
                                            f_3x3=384,
                                            f_5x5_reduce=48,
                                            f_5x5=128,
                                            f_pool_proj=128,
                                            norm_layer=norm_layer,
                                            activation=activation,
                                            kernel_5x5=3)

        self.global_pool = GlobalAveragePool2D()
        self.dropout = Dropout(keep_prob)
        self.fc = Dense(num_classes)
        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor) -> Tensor:
        """Map images of shape (N, C, H, W) to logits of shape (N, num_classes)."""
        x = self.conv1(x)
        x = self.pool1(x)

        x = self.conv2a(x)
        x = self.conv2b(x)
        x = self.pool2(x)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.pool3(x)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.pool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)

        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.fc(x)
        out = self.final_act(x)
        return out
