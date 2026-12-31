from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.core import Tensor, autograd, ops
from lunarlearn.nn.layers.base_layer import _activity_penalties_paused
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer


class HessianTrace(BaseRegularizer):
    """
    Penalize the trace of the Hessian of the loss, estimated by Hutchinson's method.

    A small trace of H = d²L/dθ² means a flat minimum. For a random vector v with
    independent entries ±1, E[v_i v_j] is 1 for i = j and 0 otherwise, so
    E[v·(H v)] = tr(H). The penalty averages m probes:

        penalty = lam * (1/m) * sum_k v_k·(H v_k)

    The product H v is the gradient of g·v, where g = dL/dθ, so H itself is never
    built. The variance of one probe is 2 * sum_{i≠j} H_ij², and the error falls as
    1/sqrt(m). The estimate can be negative when the Hessian has negative eigenvalues.

    θ contains the trainable parameters. Parameters with ``frozen`` or
    ``requires_grad=False`` and parameters of frozen layers are constants.

    Args:
        lam (float): Regularization strength (default: 1e-4).
        epsilon (float): Unused, kept for compatibility. The product H v is
            exact and needs no finite-difference step.
        probes (int): Number m of random vectors per call (default: 1).
        with_layer (bool): Read parameters together with their layers, which is
            needed to skip frozen layers. Defaults to True. Use False for models
            whose ``parameters()`` cannot return layers.

    Raises:
        ValueError: If probes is not a positive integer.

    Notes:
        - Trainer uses the main predictions of the current forward pass.
          Only a direct call with (model, loss_fn, X, y) repeats the forward
          in master precision, including dropout and BatchNorm updates.
        - The gradient of the penalty needs third derivatives of the loss. Each
          probe adds a graph of the gradient and one of its product to memory.
        - It leaves the weights, their gradients and activity penalties unchanged.

    Reference:
        Hutchinson, "A stochastic estimator of the trace of the influence matrix for
        Laplacian smoothing splines", Communications in Statistics, 1989.

    Example:
        >>> trainer.regularization(HessianTrace(lam=1e-3, probes=4))
        >>> trainer.train(train_loader)
    """
    needs_batch = True

    def __init__(self, lam: float = 1e-4, epsilon: float = 1e-3, probes: int = 1, with_layer: bool = True):
        super().__init__()
        if not isinstance(probes, Integral) or probes < 1:
            raise ValueError(f"probes must be a positive integer, got {probes!r}")
        self.lam = lam
        self.epsilon = epsilon
        self.probes = probes
        self.with_layer = with_layer

    def loss(self, param):
        """Raise TypeError: the penalty depends on the loss of the whole model."""
        raise TypeError(
            "HessianTrace needs a batch. Use Trainer.regularization() or reg(model, loss_fn, X, y)."
        )

    def _trainable_params(self, model):
        """Return the parameters θ that the optimizer updates."""
        params = []
        for p in model.parameters(with_layer=self.with_layer):
            layer = p.get("layer") if isinstance(p, dict) else None
            p = p["param"] if isinstance(p, dict) else p
            if p.requires_grad and not getattr(p, "frozen", False) and not getattr(layer, "frozen", False):
                params.append(p)
        return params

    def _sample_probe_like_params(self, params):
        """Draw one array of independent ±1 entries (Rademacher) per parameter."""
        vs = []
        for p in params:
            xp = backend.get_array_module(p.data)
            signs = xp.random.choice(xp.array([-1.0, 1.0]), size=p.shape)
            vs.append(Tensor(signs, dtype=p.data.dtype))
        return vs

    def __call__(self, model, loss_fn=None, X=None, y=None):
        """
        Return lam * (1/m) * sum_k v_k·(H v_k) for the loss of one batch.

        Unlike weight penalties, this needs the loss itself, so it recomputes
        ``loss_fn(model(X), y)``.

        Args:
            model (Module): Model whose trainable parameters form θ.
            loss_fn (callable): Scalar loss, called as loss_fn(preds, y).
            X: Model input of the batch.
            y: Targets of the batch.

        Returns:
            Tensor: Scalar penalty to add to the main loss, differentiable
            with respect to the weights.

        Raises:
            ValueError: If loss_fn, X or y is missing.
            NotImplementedError: If the model uses an operation without a
                differentiable backward.
        """
        if loss_fn is None or X is None or y is None:
            raise ValueError(
                "HessianTrace requires (loss_fn, X, y). "
                "Call as: reg(model, loss_fn, X, y)."
            )

        # This pass repeats the batch, so its activity penalties would count twice.
        with amp._suspend_casting(), _activity_penalties_paused():
            return self.batch_loss(model, X, y, model(X), loss_fn)

    def batch_loss(self, model, X, y, preds, loss_fn):
        """Estimate the scalar trace penalty for loss_fn(preds, y) on batch X.

        preds contains the main predictions (N, ...) of model(X). The
        Hessian is taken over trainable parameters of model only.
        """
        with amp._suspend_casting():
            loss = loss_fn(preds, y)
            params = self._trainable_params(model)  # after the forward pass created lazy weights
            acc = Tensor(0.0, dtype=loss.dtype, device=loss.device)
            if not params:
                return acc
            grads = autograd.grad(loss, params, create_graph=True, allow_unused=True)
            # A gradient that is missing or constant in θ has a zero row and column in H.
            used = [(p, g) for p, g in zip(params, grads, strict=True) if g is not None and g.requires_grad]
            if not used:
                return acc
            params, grads = zip(*used, strict=True)

            for _ in range(self.probes):
                vs = self._sample_probe_like_params(params)
                # d(g·v)/dθ = H v, because v does not depend on θ.
                projection = sum(ops.sum(g * v) for g, v in zip(grads, vs, strict=True))
                products = autograd.grad(projection, params, create_graph=True, allow_unused=True)
                for v, product in zip(vs, products, strict=True):
                    if product is not None:
                        acc = acc + ops.sum(v * product)
            return self.lam * acc / self.probes
