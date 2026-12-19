from lunarlearn.nn.resblocks.base_resblock import BaseResBlock
from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Conv2D, BatchNorm2D, Dense, GlobalAveragePool2D


class SEResBlock(BaseResBlock):
    """Gate each residual channel using a sigmoid of the pooled features.

    Args:
        filters (int): Number of output channels.
        reduction (int): Hidden width is filters // reduction (default 16).
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default BatchNorm2D). None disables normalization.
        activation (str or callable): Activation function (default "relu").

    For input (N, C, H, W), the default output is
    activation(gate(F(x)) * F(x) + S(x)) with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).
    """

    def __init__(self, filters, reduction=16, strides=1, norm_layer=BatchNorm2D, activation="relu"):
        super().__init__(filters, strides=strides, norm_layer=norm_layer, activation=activation)
        self.conv1 = Conv2D(filters, kernel_size=3, strides=strides, padding="same")
        self.norm1 = norm_layer() if norm_layer else None
        self.conv2 = Conv2D(filters, kernel_size=3, strides=1, padding="same")
        self.norm2 = norm_layer() if norm_layer else None

        # --- SE attention layers ---
        self.global_pool = GlobalAveragePool2D()
        self.fc1 = Dense(filters // reduction, activation="relu")
        self.fc2 = Dense(filters, activation="sigmoid")

        self.shortcut = None

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        from lunarlearn.nn.activations import get_activation

        # Create shortcut path if not built yet
        if self.shortcut is None:
            self._make_shortcut(x.shape)

        # Identity branch
        identity = self.shortcut(x)

        activation = get_activation(self.activation)

        out = self.conv1(x)
        if self.norm1:
            out = self.norm1(out)
        out = activation(out)

        out = self.conv2(out)
        if self.norm2:
            out = self.norm2(out)

        # Squeeze & Excitation
        se = self.global_pool(out)                # (B, C)
        se = self.fc1(se)                         # (B, C//r)
        se = self.fc2(se)                         # (B, C)
        se = se.reshape(out.shape[0], out.shape[1], 1, 1)  # (B, C, 1, 1)
        out = out * se                            # channel reweighting

        # Residual fusion
        if callable(self.use_shortcut):
            out = self.use_shortcut(out, identity)
        elif self.use_shortcut:
            out += identity

        # Final activation
        out = activation(out)

        return out