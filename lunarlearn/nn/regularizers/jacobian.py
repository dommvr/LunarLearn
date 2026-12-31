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

    Trainer tracks a private copy of the floating-point input X and uses the
    predictions from the same forward pass. X must be one Tensor or array of
    shape (N, ...), not a tuple, list or dict. A direct call
    ``Jacobian()(model)`` uses ``model.last_input`` and ``model.last_output``
    instead. For that call the input must have ``requires_grad=True`` before
    the forward pass. The gradient reaches the weights through the derivative,
    also under AMP and through ``CheckpointBlock``.

    Args:
        lam (float): Regularization strength (default: 1e-3).
        num_samples (int, optional): Use only this many random output elements
            per call. Their sum is scaled by D / num_samples, so the expected
            penalty is unchanged. Default None uses all D elements of y_n.
        combine_mode (str): How Trainer combines the local weight penalties
            of layers and parameters: 'override' (default) lets a parameter
            penalty replace that of its layer, 'additive' sums both. The
            Jacobian term itself counts once per batch in either mode.

    Raises:
        ValueError: If num_samples is not a positive integer.

    Notes:
        - Trainer adds ``layer.regularizer`` and ``param.regularizer`` once per
          weight next to this term. Direct calls and ``batch_loss`` return only
          the Jacobian term.
        - The cost is one backward pass with a graph per output element, so
          use num_samples for wide outputs.
        - Each y_n must depend only on x_n. BatchNorm in training mode mixes
          samples, so the penalty is wrong: d(sum_n y_nk)/dx_n also contains the
          other outputs, and right after BatchNorm this sum is constant, which
          gives a penalty of zero. Use LayerNorm or GroupNorm instead.
        - If you store the pair for a direct call, assign both attributes in
          forward. They need no declaration in ``__init__`` and no cleanup,
          because ``model.state_dict()`` omits them.

    Example:
        >>> trainer.regularization(Jacobian(lam=1e-3))
        >>> trainer.train(train_loader)
    """

    needs_batch = True
    needs_input_grad = True

    def __init__(self, lam=1e-3, num_samples=None, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        if num_samples is not None and (not isinstance(num_samples, Integral) or num_samples < 1):
            raise ValueError(f"num_samples must be a positive integer or None, got {num_samples!r}")
        self.lam = lam
        self.num_samples = num_samples

    def loss(self, param):
        """Raise TypeError: the penalty depends on the whole model, not on one weight."""
        raise TypeError("Jacobian needs a batch. Use Trainer.regularization() instead of layer.regularizer.")

    def batch_loss(self, model, X, y, preds, loss_fn):
        """Return the scalar Jacobian penalty for preds (N, ...) from tracked X (N, ...).

        Targets and the loss function are unused. A disconnected input raises RuntimeError.
        """
        return self.lam * _jacobian_norm(preds, X, self.num_samples)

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
