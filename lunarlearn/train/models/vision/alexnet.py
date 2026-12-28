from lunarlearn.nn import Module
from lunarlearn.nn.layers import BaseLayer, BatchNorm2D, Conv2D, MaxPool2D, Flatten, Dense
from lunarlearn.core import Tensor


class ConvBlock(BaseLayer):
    """Apply an AlexNet convolution, activation and optional max pooling.

    Args:
        filters (int): Output channels.
        kernel_size (int): Side length of the kernel.
        strides (int): Convolution stride.
        padding (int): Pixels added to each side.
        groups (int): Independent convolution groups (default 1).
        use_norm (bool): Replace bias with BatchNorm (default True).
        activation (str): Activation after the convolution (default "relu").
        use_pool (bool): Apply a 3x3 stride-2 max pool (default True).

    Raises:
        ValueError: For invalid convolution settings or activation.
    """

    def __init__(self,
                 filters,
                 kernel_size,
                 strides,
                 padding,
                 groups=1,
                 use_norm=True,
                 activation="relu",
                 use_pool=True):
        from lunarlearn.nn.activations import get_activation
        super().__init__(trainable=True)
        self.conv = Conv2D(filters=filters,
                           kernel_size=kernel_size,
                           strides=strides,
                           padding=padding,
                           groups=groups,
                           bias=not use_norm)
        self.norm = BatchNorm2D() if use_norm else None
        self.activation = get_activation(activation)
        self.pool = MaxPool2D(pool_size=3, strides=2) if use_pool else None

    def forward(self, x: Tensor):
        """Return NCHW features with the requested number of filters."""
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        x = self.activation(x)
        if self.pool is not None:
            x = self.pool(x)
        return x


class AlexNet(Module):
    """Classify images with the grouped AlexNet of Krizhevsky et al. (2012).

    Convolutions 2, 4 and 5 use two groups, as in the original two-GPU
    design. With RGB images of size 224x224 and 1000 classes this gives
    60,965,224 parameters. The torchvision variant uses different widths
    and ungrouped convolutions (61,100,840 parameters). Local response
    normalization is omitted. Batch normalization is optional.

    The input (N, C, H, W) maps to (N, num_classes). Three 3x3 stride-2
    pools follow convolutions 1, 2 and 5. The first dense layer takes the
    flattened final map (256x6x6 at 224x224), fixing its size on first use.

    Args:
        num_classes (int): Output width (default 1000).
        use_norm (bool): Replace convolution biases with BatchNorm (default False).
        keep_prob (float): Dropout retention in both hidden dense layers (default 0.5).
        activation (str): Hidden activation (default "relu").
        final_activation (str or None): Output activation (default None for logits).
        pretrained (bool): Request pretrained weights (default False).

    Raises:
        ValueError: For an invalid class count, keep_prob or activation.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 num_classes=1000,
                 use_norm=False,
                 keep_prob=0.5,
                 activation="relu",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        self.block1 = ConvBlock(filters=96,
                                kernel_size=11,
                                strides=4,
                                padding=2,
                                use_norm=use_norm,
                                activation=activation,
                                use_pool=True)
        
        self.block2 = ConvBlock(filters=256,
                                kernel_size=5,
                                strides=1,
                                padding=2,
                                groups=2,
                                use_norm=use_norm,
                                activation=activation,
                                use_pool=True)
        
        self.block3 = ConvBlock(filters=384,
                                kernel_size=3,
                                strides=1,
                                padding=1,
                                use_norm=use_norm,
                                activation=activation,
                                use_pool=False)
        
        self.block4 = ConvBlock(filters=384,
                                kernel_size=3,
                                strides=1,
                                padding=1,
                                groups=2,
                                use_norm=use_norm,
                                activation=activation,
                                use_pool=False)
        
        self.block5 = ConvBlock(filters=256,
                                kernel_size=3,
                                strides=1,
                                padding=1,
                                groups=2,
                                use_norm=use_norm,
                                activation=activation,
                                use_pool=True)
        
        self.flatten = Flatten()

        self.fc1 = Dense(nodes=4096,
                         activation=activation,
                         keep_prob=keep_prob)
        
        self.fc2 = Dense(nodes=4096,
                         activation=activation,
                         keep_prob=keep_prob)
        
        self.fc3 = Dense(num_classes)
        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor):
        """Return (N, num_classes) scores for NCHW images of at least 63x63."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        out = self.final_act(x)
        return out
