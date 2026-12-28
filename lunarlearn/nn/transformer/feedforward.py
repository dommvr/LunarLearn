from lunarlearn.nn.layers import BaseLayer, Dense, Activation, Dropout
from lunarlearn.core import Tensor


class FeedForward(BaseLayer):
    """Apply a position-wise network and output dropout.

    Parameters
    ----------
    layer1_nodes, layer2_nodes : int
        Hidden and output widths. SwiGLU uses the hidden width for both
        the gate and the value projection.
    activation : str or callable, default="relu"
        Hidden activation for the two affine layers. With "swiglu",
        compute (swish(x W1) * (x W3)) W2 without biases (Shazeer, 2020).
    keep_prob : float, default=0.9
        Output dropout keep probability during training.
    ff_activation : str or callable or None, default=None
        Override activation using the same keyword as Transformer.

    Raises
    ------
    ValueError
        For invalid widths, activation or keep probability.
    """

    def __init__(self, layer1_nodes, layer2_nodes, activation="relu", keep_prob=0.9, *, ff_activation=None):
        super().__init__(trainable=True)
        if ff_activation is not None:
            activation = ff_activation
        gated = activation == "swiglu"
        self.dense1 = Dense(nodes=layer1_nodes, bias=not gated)
        self.dense2 = Dense(nodes=layer2_nodes, bias=not gated)
        self.dense3 = Dense(nodes=layer1_nodes, bias=False) if gated else None
        self.activation = Activation("swish" if gated else activation)
        self.dropout = Dropout(keep_prob)

    def forward(self, x: Tensor) -> Tensor:
        """Map (..., input_width) to (..., layer2_nodes) independently per token."""
        out = self.activation(self.dense1(x))
        if self.dense3 is not None:
            out = out * self.dense3(x)
        out = self.dense2(out)
        out = self.dropout(out)

        return out