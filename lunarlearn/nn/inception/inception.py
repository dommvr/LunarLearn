from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.layers import BaseLayer
from lunarlearn.core import Tensor, ops


class Inception(BaseLayer):
    """Apply parallel branches and return concat(branch_1(x), ..., branch_k(x)).

    This generalizes the channel concatenation in GoogLeNet (Szegedy et al.,
    Going Deeper with Convolutions, 2015). For branch outputs (N, C_i, H, W)
    and axis=1 the result has shape (N, sum(C_i), H, W).

    Parameters
    ----------
    *branches : Module or sequence of Module
        Each branch receives the same input x. Sequences run in order.
    axis : int, default 1
        Concatenation dimension. Other output dimensions must match.

    Attributes
    ----------
    branches : list of Module
        Parallel paths in concatenation order.
    axis : int
        Dimension along which branch sizes add up.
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
    """Compute activation(x + scale * expand(concat(branches(x)))).

    Input and output have shape (N, C, H, W). The identity path and linear
    projection follow Inception-ResNet-A (Szegedy et al., Inception-v4,
    Inception-ResNet and the Impact of Residual Connections on Learning, 2017).

    Parameters
    ----------
    *branches : Module or sequence of Module
        Parallel paths preserving N, H and W.
    axis : int, default 1
        Channel axis for concatenation in NCHW order.

    Attributes
    ----------
    scale : float
        Multiplier applied after projection, including its bias.
    activation : str, callable or None
        Function applied after addition. None leaves the sum unchanged.
    expand : Conv2D or None
        Created on first use. A biased 1x1 convolution maps the concatenated
        channels to C without normalization or activation.
    """

    def initialize(self, input_shape):
        """Create the linear projection to C channels for (N, C, H, W) input."""
        from lunarlearn.nn.layers import Conv2D

        self.expand = Conv2D(input_shape[1], kernel_size=1, bias=True)
        if not self.training:
            self.expand.eval()

    def forward(self, x: Tensor) -> Tensor:
        """Return activation(x + scale * expand(concat(branches(x)))) in NCHW order."""
        from lunarlearn.nn.activations import get_activation

        if self.expand is None:
            self.initialize(x.shape)
        residual = self.expand(super().forward(x))
        return get_activation(self.activation)(x + self.scale * residual)
