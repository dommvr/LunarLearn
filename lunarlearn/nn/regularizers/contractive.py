from lunarlearn.amp import amp
from lunarlearn.core import Tensor
from lunarlearn.core.tensor.utils import ensure_tensor
from lunarlearn.nn.layers.base_layer import _activity_penalties_paused
from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer
from lunarlearn.nn.regularizers.jacobian import _jacobian_norm


class Contractive(ActivityRegularizer):
    """
    Contractive penalty, as in contractive autoencoders (Rifai et al., 2011).

    Set it as ``layer.activity_regularizer``. It makes the layer output
    A = f(x) insensitive to small changes of the layer input x. For a batch
    of N samples:

        penalty = lam * (1/N) * sum_n ||dA_n/dx_n||_F²

    The paper sums the reconstruction error and the penalty over samples. Here
    both are batch means, so lam keeps its meaning. For a sigmoid Dense layer
    the norm is sum_j (A_nj (1 - A_nj))² sum_i W_ji². The derivative is
    computed by autograd, so any differentiable layer works.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        combine_mode (str): Kept for a common interface with weight
            penalties: 'override' (default) or 'additive'.

    Notes:
        - If the input requires a gradient, as in every layer after the first
          trained one, the penalty uses the graph of the output. Its gradient
          then also reaches the layers that computed x.
        - Otherwise, for example on raw data, the penalty repeats
          ``layer.forward`` with the same arguments on a tracked copy of x.
          Side effects happen again, such as a new dropout mask or another
          update of BatchNorm statistics. Penalties of child layers count once.
          To avoid the second pass, set ``x.requires_grad = True`` before it.
        - The cost is one backward pass with a graph per element of A_n.
        - Each A_n must depend only on x_n. BatchNorm in training mode mixes
          samples and gives a wrong penalty (see ``Jacobian``).
        - A layer inside ``checkpoint`` raises RuntimeError, because a segment
          cannot contain a gradient with a graph. Set the penalty on the
          ``CheckpointBlock`` instead.

    Reference:
        Rifai et al., "Contractive Auto-Encoders: Explicit Invariance During
        Feature Extraction", ICML 2011.

    Example:
        >>> encoder = Dense(64, activation="sigmoid")
        >>> encoder.activity_regularizer = Contractive(lam=1e-3)
    """
    def __init__(self, lam=1e-4, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.lam = lam

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return the contractive penalty for one forward pass.

        Args:
            output (Tensor): Layer output A = f(x) of shape (N, ...).
            inputs (Tensor or array): Floating-point layer input x of shape (N, ...).
            layer (BaseLayer): The layer, run again if x does not require a gradient.
            *args, **kwargs: Remaining arguments of the layer call, repeated in
                the second pass and treated as constants.

        Returns:
            Tensor: Scalar penalty in at least the master precision.

        Raises:
            TypeError: If the output is not a Tensor or the input is not floating point.
            RuntimeError: Inside checkpoint, or if the output does not depend on the input.
        """
        name = type(layer).__name__
        if not isinstance(output, Tensor):
            raise TypeError(
                f"Contractive needs one output Tensor, but {name} returned {type(output).__name__}."
            )
        inputs = ensure_tensor(inputs)
        if inputs.dtype.kind != "f":
            raise TypeError(
                f"Contractive differentiates {name} with respect to its input, "
                f"which must be floating point, got {inputs.dtype}."
            )
        if not inputs.requires_grad:
            # The graph of the output treats x as a constant, so it cannot give dA/dx.
            # Only a new copy tracks gradients. The caller's tensor stays unchanged.
            inputs = inputs.detach().requires_grad_()
            with _activity_penalties_paused():
                output = layer.forward(inputs, *args, **kwargs)
        with amp._suspend_casting():
            return self.lam * _jacobian_norm(output, inputs)
