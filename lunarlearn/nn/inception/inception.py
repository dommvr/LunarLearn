from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.layers import BaseLayer
from lunarlearn.core import Tensor, ops


class Inception(BaseLayer):
    """Run parallel branches on the same input and concatenate their outputs.

    Each positional branch is a module or a sequence of layers. Output
    dimensions must agree except along axis (int, default 1 for NCHW).
    """

    def __init__(self, *branches, axis=1):
        super().__init__(trainable=True)
        self.branches = []
        for b in branches:
            if isinstance(b, (list, tuple)):
                self.branches.append(ModuleList(b))
            else:
                self.branches.append(b)
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        """Return the concatenated tensor with widths summed along axis."""
        out = [branch(x) for branch in self.branches]
        out = ops.concatenate(out, axis=self.axis)

        return out
    
    def _make_conv_layers(self, layers, norm_layer=None, activation="relu"):
        from lunarlearn.nn.layers import Activation
        seq = []
        for layer in layers:
            seq.append(layer)
            if norm_layer is not None:
                seq.append(norm_layer())
            if activation:
                seq.append(Activation(activation))

        return seq


class _ResidualInception(Inception):
    """Add a scaled branch output to an identity or projected shortcut."""

    def forward(self, x: Tensor) -> Tensor:
        """Return activation(shortcut(x) + scale * branches(x)) in NCHW order."""
        from lunarlearn.nn.activations import get_activation
        from lunarlearn.nn.layers import Conv2D

        out = super().forward(x)
        shortcut = x
        if x.shape[1] != out.shape[1]:
            if self.shortcut is None:
                self.shortcut = Conv2D(out.shape[1], kernel_size=1)
                # The input width was unknown when the checkpoint was loaded.
                self.apply_pending_state_if_any()
                if not self.training:
                    self.shortcut.eval()
            shortcut = self.shortcut(x)

        return get_activation(self.activation)(shortcut + self.scale * out)
