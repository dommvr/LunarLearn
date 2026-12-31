from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer


def _jacobian_norm(outputs, inputs, num_samples=None):
    """Return the batch mean of ||dy_n/dx_n||_F², differentiable w.r.t. inputs and weights.

    Each output element k takes one backward pass for the whole batch: y_nk depends only
    on x_n, so the gradient of sum_n y_nk with respect to x_n is the row dy_nk/dx_n.

    Args:
        outputs (Tensor): y of shape (N, ...), computed from inputs with gradients enabled.
        inputs (Tensor): x of shape (N, ...) with requires_grad=True.
        num_samples (int, optional): Number of output elements drawn without replacement.
            The sum over them is scaled by D / num_samples. None uses all D elements.

    Returns:
        Tensor: Scalar in at least the master precision.
    """
    outputs = outputs.reshape(outputs.shape[0], -1)  # (N, ...) -> (N, D)
    batch_size, out_dim = outputs.shape
    xp = backend.get_array_module(outputs.data)
    columns, scale = range(out_dim), 1.0 / batch_size
    if num_samples is not None and out_dim > num_samples:
        # An element is drawn with probability num_samples / D. Dividing by it
        # makes the expected value equal to the full squared norm.
        columns = backend.to_device(xp.random.choice(out_dim, num_samples, replace=False), "cpu").tolist()
        scale *= out_dim / num_samples

    total = 0.0
    for k in columns:
        seed = xp.zeros_like(outputs.data)
        seed[:, k] = 1
        row, = autograd.grad(outputs, inputs, grad_outputs=seed, create_graph=True)
        # A float16 row under AMP would overflow in the square for |dy/dx| > 255.
        row = row.astype(xp.promote_types(row.dtype, backend.DTYPE), copy=False)
        total = total + ops.sum(row ** 2)
    return total * scale


class Jacobian(BaseRegularizer):
    """
    Penalize the Jacobian of the model output with respect to the model input.

    This encourages smoother mappings and robustness to input perturbations.
    For a batch of N samples x_n with outputs y_n = f(x_n) of any shape:

        penalty = lam * (1/N) * sum_n ||dy_n/dx_n||_F²

    Set it as the global penalty, ``trainer.regularization(Jacobian())``. The
    model must keep its last input and output as ``model.last_input`` and
    ``model.last_output``, and the input must have ``requires_grad=True`` before
    the forward pass. The gradient reaches the weights through the derivative,
    also under AMP and through ``CheckpointBlock``.

    Args:
        lam (float): Regularization strength (default: 1e-3).
        num_samples (int, optional): Use only this many random output elements
            per call. Their sum is scaled by D / num_samples, so the expected
            penalty is unchanged. Default None uses all D elements of y_n.
        combine_mode (str): Base regularizer mode (default: 'override'). This
            model-level term does not apply local weight penalties.

    Raises:
        ValueError: If num_samples is not a positive integer.

    Notes:
        - The cost is one backward pass with a graph per output element, so
          use num_samples for wide outputs.
        - Each y_n must depend only on x_n. BatchNorm in training mode mixes
          samples, so the penalty is wrong: d(sum_n y_nk)/dx_n also contains the
          other outputs, and right after BatchNorm this sum is constant, which
          gives a penalty of zero. Use LayerNorm or GroupNorm instead.
        - The stored pair is a part of ``model.state_dict()``. Delete both
          attributes before saving the model.
        - ``Contractive`` as ``activity_regularizer`` of a ``ModuleList`` gives
          the same penalty for the whole model without a stored pair.

    Example:
        >>> class Net(Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.body = Sequential(Dense(16, activation="tanh"), Dense(3))
        ...     def forward(self, x):
        ...         self.last_input, self.last_output = x, self.body(x)
        ...         return self.last_output
        >>> trainer = Trainer(Net(), optimizer, loss_fn)
        >>> trainer.register_hook("on_batch_start", lambda trainer, X, **logs: X.requires_grad_())
        >>> trainer.regularization(Jacobian(lam=1e-3))
    """

    def __init__(self, lam=1e-3, num_samples=None, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        if num_samples is not None and (not isinstance(num_samples, Integral) or num_samples < 1):
            raise ValueError(f"num_samples must be a positive integer or None, got {num_samples!r}")
        self.lam = lam
        self.num_samples = num_samples

    def loss(self, param):
        """Raise TypeError: the penalty depends on the whole model, not on one weight."""
        raise TypeError(
            "Jacobian penalizes a model, not single weights. Pass it to "
            "Trainer.regularization() on its own, not as layer.regularizer or in a sum of penalties."
        )

    def _model_loss(self, model):
        """Return the scalar penalty for the pair kept by the last forward pass.

        Raises:
            ValueError: If the pair is missing or was computed without gradients.
        """
        x = getattr(model, "last_input", None)
        y = getattr(model, "last_output", None)
        if not (isinstance(x, Tensor) and isinstance(y, Tensor)):
            raise ValueError(
                "Jacobian requires the Tensors model.last_input and model.last_output. "
                "Store both in the forward pass of the model."
            )
        if not (x.requires_grad and y.requires_grad):
            raise ValueError(
                "Jacobian requires gradients of model.last_output with respect to model.last_input. "
                "Set requires_grad=True on the input before the forward pass and do not use no_grad()."
            )
        return self.lam * _jacobian_norm(y, x, self.num_samples)
