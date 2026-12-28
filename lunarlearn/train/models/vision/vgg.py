from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import BaseLayer, Conv2D, MaxPool2D, Activation, BatchNorm2D, Flatten, Dense
from lunarlearn.core import Tensor


_VGG_CONFIGS = {
    # VGG11 (A)
    "VGG11": [64, "M",
              128, "M",
              256, 256, "M",
              512, 512, "M",
              512, 512, "M"],

    # VGG13 (B)
    "VGG13": [64, 64, "M",
              128, 128, "M",
              256, 256, "M",
              512, 512, "M",
              512, 512, "M"],

    # VGG16 (D)
    "VGG16": [64, 64, "M",
              128, 128, "M",
              256, 256, 256, "M",
              512, 512, 512, "M",
              512, 512, 512, "M"],

    # VGG19 (E)
    "VGG19": [64, 64, "M",
              128, 128, "M",
              256, 256, 256, 256, "M",
              512, 512, 512, 512, "M",
              512, 512, 512, 512, "M"],
}


class VGGBlock(BaseLayer):
    """Apply padded 3x3 convolutions and 2x2 max pooling (Simonyan and Zisserman, 2015).

    Args:
        out_channels (int): Width of every convolution.
        num_convs (int): Number of convolutions.
        use_norm (bool): Use BatchNorm in place of bias (default False).
        activation (str): Activation after each convolution (default "relu").

    Raises:
        ValueError: For invalid filters or activation.
    """

    def __init__(self,
                 out_channels,
                 num_convs,
                 use_norm=False,
                 activation="relu"):
        super().__init__(trainable=True)

        self.layers = ModuleList()

        for _ in range(num_convs):
            conv = Conv2D(filters=out_channels,
                          kernel_size=3,
                          strides=1,
                          padding=1,
                          bias=not use_norm)
            self.layers.append(conv)
            if use_norm:
                self.layers.append(BatchNorm2D())
            self.layers.append(Activation(activation))

        self.pool = MaxPool2D(pool_size=2, strides=2)

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, C, H, W) to (N, out_channels, H // 2, W // 2)."""
        x = self.layers(x)
        x = self.pool(x)
        return x
    

class VGG(Module):
    """Classify images with VGG (Simonyan and Zisserman, 2015).

    Five pooling stages and three dense layers map (N, C, H, W) to
    (N, num_classes). The first dense layer takes 512 * (H // 32) * (W // 32)
    features, so keep that size fixed after initialization. At 224x224 the
    flattened map is 512x7x7. There is no adaptive resizing.

    Args:
        arch (str): VGG11, VGG13, VGG16 (default) or VGG19.
        num_classes (int): Output width (default 1000).
        use_norm (bool): Replace convolution biases with BatchNorm (default False).
        fc_hidden (int): Width of both hidden dense layers (default 4096).
        keep_prob (float): Hidden dropout retention (default 0.5).
        activation (str): Hidden activation (default "relu").
        final_activation (str or None): Output activation (default None for logits).
        pretrained (bool): Request pretrained weights (default False).

    Raises:
        ValueError: For an unknown architecture, invalid sizes or keep_prob.
        NotImplementedError: If pretrained is True.
    """

    def __init__(self,
                 arch="VGG16",
                 num_classes=1000,
                 use_norm=False,
                 fc_hidden=4096,
                 keep_prob=0.5,
                 activation="relu",
                 final_activation=None,
                 pretrained=False):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")

        from lunarlearn.nn.activations import get_activation
        super().__init__()

        if arch not in _VGG_CONFIGS:
            raise ValueError(f"Unknown VGG architecture '{arch}'. "
                             f"Expected one of: {list(_VGG_CONFIGS.keys())}")

        cfg = _VGG_CONFIGS[arch]

        # ----- Features (conv blocks + pooling) -----
        self.features = self._make_features(cfg,
                                            use_norm=use_norm,
                                            activation=activation)

        self.flatten = Flatten()

        # ----- Classifier -----
        # Classic VGG: 4096 -> 4096 -> num_classes
        # fc_hidden is a parameter in case you want to shrink it
        self.fc1 = Dense(nodes=fc_hidden,
                         activation=activation,
                         keep_prob=keep_prob)
        self.fc2 = Dense(nodes=fc_hidden,
                         activation=activation,
                         keep_prob=keep_prob)
        self.fc3 = Dense(nodes=num_classes)

        self.final_act = get_activation(final_activation)

    def _make_features(self, cfg, use_norm, activation):
        layers = ModuleList()

        i = 0
        while i < len(cfg):
            if cfg[i] == "M":
                # This should never be first, but just in case
                layers.append(MaxPool2D(pool_size=2, strides=2))
                i += 1
                continue

            # count how many consecutive convs with same out_channels before next "M"
            out_channels = cfg[i]
            num_convs = 1
            j = i + 1
            while j < len(cfg) and cfg[j] == out_channels:
                num_convs += 1
                j += 1
            # if next is "M", block ends there
            # build a block with num_convs convolutions then a pool
            block = VGGBlock(out_channels=out_channels,
                             num_convs=num_convs,
                             use_norm=use_norm,
                             activation=activation)
            layers.append(block)

            # skip the conv entries we just consumed
            # and skip the "M" that follows (pool is inside the block)
            i = j
            if i < len(cfg) and cfg[i] == "M":
                i += 1

        return layers
    
    def forward(self, x: Tensor) -> Tensor:
        """Return (N, num_classes) scores for NCHW images of at least 32x32."""
        x = self.features(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        out = self.final_act(x)
        return out
    

class VGG11(VGG):
    """VGG-11 (configuration A). See VGG for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(arch="VGG11",
                         num_classes=num_classes,
                         pretrained=pretrained,
                         **kwargs)


class VGG13(VGG):
    """VGG-13 (configuration B). See VGG for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(arch="VGG13",
                         num_classes=num_classes,
                         pretrained=pretrained,
                         **kwargs)


class VGG16(VGG):
    """VGG-16 (configuration D). See VGG for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(arch="VGG16",
                         num_classes=num_classes,
                         pretrained=pretrained,
                         **kwargs)


class VGG19(VGG):
    """VGG-19 (configuration E). See VGG for arguments and shapes."""

    def __init__(self, num_classes=1000, pretrained=False, **kwargs):
        super().__init__(arch="VGG19",
                         num_classes=num_classes,
                         pretrained=pretrained,
                         **kwargs)