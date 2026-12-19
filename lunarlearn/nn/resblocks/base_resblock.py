from lunarlearn.nn.layers import BaseLayer
from lunarlearn.nn.module import Module
from lunarlearn.core import Tensor

class BaseResBlock(BaseLayer):
    """Combine a residual path F(x) with a shortcut S(x).

    Args:
        filters (int): Number of output channels.
        strides (int): Spatial stride (default 1).
        norm_layer (callable or None): Normalization factory for the main path
            and 1x1 projection (default None). None disables normalization.
        activation (str or callable): Activation function (default "relu").
        use_shortcut (bool or callable): Add S(x) by default, omit it if False,
            or combine the two paths with a custom function.

    For input (N, C, H, W), the default output is
    activation(F(x) + S(x)) with shape
    (N, filters, ceil(H / strides), ceil(W / strides)).
    """

    expansion = 1

    def __init__(self, filters, strides=1, norm_layer=None, activation="relu", use_shortcut=True):
        super().__init__(trainable=True)
        self.filters = filters
        self.strides = strides
        self.norm_layer = norm_layer
        self.activation = activation

        self.main_path = []
        self.shortcut = None
        self.use_shortcut = use_shortcut

    def _make_shortcut(self, input_shape):
        from lunarlearn.nn.container import Sequential
        from lunarlearn.nn.layers import Conv2D

        in_channels = input_shape[1]
        out_channels = self.filters

        if in_channels != out_channels or self.strides != 1:
            projection = Conv2D(filters=out_channels, kernel_size=1, strides=self.strides)
            self.shortcut = Sequential(projection, self.norm_layer()) if self.norm_layer else projection
        else:
            self.shortcut = lambda x: x

        # The projection did not exist when the checkpoint or mode was set.
        self.apply_pending_state_if_any()
        if isinstance(self.shortcut, Module):
            if self.training:
                self.shortcut.train()
            else:
                self.shortcut.eval()

    def forward(self, x: Tensor) -> Tensor:
        """Map an NCHW tensor to the block output, projecting x when shapes differ."""
        from lunarlearn.nn.activations import get_activation

        # Create shortcut path if not built yet
        if self.shortcut is None:
            self._make_shortcut(x.shape)

        # Identity branch
        identity = self.shortcut(x)

        # Main path
        out = self._forward_main(x)

        # Residual fusion
        if callable(self.use_shortcut):
            out = self.use_shortcut(out, identity)
        elif self.use_shortcut:
            out += identity

        # Final activation
        activation = get_activation(self.activation)
        out = activation(out)

        return out
        
    def _forward_main(self, x: Tensor) -> Tensor:
        raise NotImplementedError