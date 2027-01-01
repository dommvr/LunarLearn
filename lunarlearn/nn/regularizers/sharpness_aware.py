from lunarlearn.amp import amp
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _trainable_params


class SharpnessAware(BaseRegularizer):
    """
    Penalize the squared gradient norm of the current batch's main loss.

    For trainable parameters θ, g = ∇θ L and H = ∇²θ L, the penalty is
    lam * ||g||². Its gradient is 2 * lam * H g by the chain rule.
    This proxy for sensitivity to weight perturbations uses the original
    weights throughout. SAM (Foret et al., ICLR 2021) evaluates a perturbed
    model instead.

    Trainer differentiates the main loss before adding auxiliary losses or
    penalties. Each microbatch has its own g, independent of accumulated
    gradients and the AMP loss scale. Frozen weights are excluded.

    Trainer also adds ``layer.regularizer`` and ``param.regularizer`` once
    per weight. They do not enter g. A parameter penalty replaces that of its
    layer, unless ``combine_mode`` is set to 'additive'. Direct calls and
    ``batch_loss`` return only the sharpness term.

    Args:
        lam (float): Penalty strength (default 1e-4).
        with_layer (bool): Include layer information to skip frozen layers
            (default True). Use False for models without layer metadata.
        detach (bool): True (default) computes the same batch value without
            a gradient, leaving weight updates unchanged. False differentiates
            the penalty through g and requires second-order support.

    Example:
        >>> trainer.regularization(SharpnessAware(lam=1e-3, detach=False))
    """

    needs_batch = True

    def __init__(self, lam: float = 1e-4, with_layer: bool = True, detach: bool = True):
        super().__init__()
        self.lam = lam
        self.with_layer = with_layer
        self.detach = detach

    def loss(self, param):
        """Raise TypeError because one weight cannot supply the batch loss."""
        raise TypeError("SharpnessAware needs a batch. Use Trainer.regularization().")

    def _penalty(self, gradients):
        """Sum squared norms, treating unused parameters as zero."""
        total = None
        for g in gradients:
            if g is None:
                continue
            gn = ops.sum(g * g)
            total = gn if total is None else (total + gn)

        if total is None:
            return Tensor(0.0)

        return total * self.lam

    def batch_loss(self, model, X, y, preds, loss_fn):
        """Return the scalar penalty on loss_fn(preds, y) for model(X).

        X and y are the batch inputs and targets, preds the predictions
        (N, ...). The main graph stays alive for Trainer's final backward.
        Unsupported differentiable backward rules raise NotImplementedError
        when detach=False.
        """
        with amp._suspend_casting():
            params = _trainable_params(model, self.with_layer)
            if not params:
                return Tensor(0.0)
            loss = loss_fn(preds, y)
            # Scale before backward to protect small half-precision gradients.
            # Remove S before squaring, otherwise the penalty grows by S².
            grads = autograd.grad(
                amp.scale_loss(loss), params, retain_graph=True,
                create_graph=not self.detach, allow_unused=True,
            )
            return self._penalty(amp.unscale(g) for g in grads if g is not None)

    def __call__(self, model):
        """Return a scalar from model parameters' stored gradients after backward.

        The stored arrays may include several batches and carry no graph,
        so the result is detached for both settings of detach.
        """
        with amp._suspend_casting():
            params = _trainable_params(model, self.with_layer)
            return self._penalty(p.grad for p in params)
