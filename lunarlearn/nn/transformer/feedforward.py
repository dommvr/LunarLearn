from lunarlearn.nn.layers import BaseLayer, Dense, Activation, Dropout
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import kernels
from lunarlearn.nn.activations.activations import _swish_composite, swish


def _swiglu_composite(a, b):
    return _swish_composite(a) * b


def _swiglu(a, b):
    if a.shape != b.shape or not kernels.usable(a.data, b.data, allow_half=True):
        return _swiglu_composite(a, b)
    return ops.dispatch_amp("swiglu", _swiglu_impl, a, b, sources=(a, b))


def _swiglu_impl(a, b, *, sources):
    half = a.dtype.name == "float16"
    out = Tensor._from_result(kernels.swiglu(a.data, b.data))
    out.is_leaf = False
    out.grad_fn = "swiglu"

    def _backward(grad):
        gate, value = sources
        ga, gb = kernels.swiglu(gate.data, value.data, grad)
        if gate.requires_grad:
            gate._accumulate_grad(ga)
        if value.requires_grad:
            value._accumulate_grad(gb)

    def replay(gate, value):
        from lunarlearn.amp.amp import _suspend_casting

        # Keep both the sigmoid product and the gate multiplication in float32.
        if half:
            with _suspend_casting():
                return _swiglu_composite(gate.to(dtype="float32"), value.to(dtype="float32"))
        return _swiglu_composite(gate, value)

    return ops._record_fusion(out, _backward, replay, *sources)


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
        With GPU fusion, activation hooks on both projections run once
        each, on the gated product.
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
        a = self.dense1(x)
        if (self.dense3 is not None and type(self.activation) is Activation
                and self.activation._func is swish and self.activation.activity_regularizer is None
                and kernels.usable(a.data, allow_half=True)):
            b = self.dense3(x)
            if self.activation._initialized:
                out = _swiglu(a, b)
            else:
                # The kernel replaces the call of self.activation, so finish its first
                # call here as BaseLayer.__call__ does. Otherwise it stays uninitialized.
                out = self.activation._run_with_pending_state(_swiglu, a, b)
        else:
            out = self.activation(a)
            if self.dense3 is not None:
                out = out * self.dense3(x)
        out = self.dense2(out)
        out = self.dropout(out)

        return out
