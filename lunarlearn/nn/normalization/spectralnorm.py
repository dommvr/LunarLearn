from math import prod

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core import Tensor, Parameter, ops
from .weightnorm import _unit_axes


class SpectralNorm(Stateful):
    """Divide a weight W by an estimate of its largest singular value.

    Args:
        param (Parameter): Weight to normalize, of shape (*dims).
        dim (int, tuple of int or None): Unit axes in the desired order.
            None (default) uses param.unit_axes, falling back to axis 0 for
            unmarked weights. An empty tuple treats the tensor as one unit.
        n_iter (int): Power iterations per forward pass (default 1).
        epsilon (float): Lower bound for divisors (default 1e-12).

    Power iteration estimates the left and right singular vectors of the
    matrix M with one row per unit and all remaining axes flattened.
    Only M in sigma = u.T @ M @ v participates in differentiation. The saved u is a non-trainable buffer.
    Evaluation and no_grad() use temporary estimates without updating it.

    Dense uses axis 0 (1 for transposed weights). Convolutions use axes
    (0, 1) of (groups, out_per_group, in_per_group, *kernel). Transposed
    convolutions swap the channel axes and use (0, 2). Each output filter
    has its own unit, whereas torch with dim=1 on grouped transposed
    kernels shares a unit across groups at each output index.

    Raises:
        ValueError: If dim is invalid or n_iter or epsilon is not positive.
    """

    def __init__(self, param: Parameter, dim=None, n_iter=1, epsilon=1e-12):
        units = _unit_axes(param, dim)
        if n_iter < 1:
            raise ValueError(f"n_iter must be positive, got {n_iter}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        self.param = param
        self.dim = units[0] if len(units) == 1 else units
        self.n_iter = n_iter
        self.epsilon = epsilon
        self._layer = None

        W = param.master
        self.W_shape = W.shape
        self._order = units + tuple(i for i in range(len(W.shape)) if i not in units)
        self._rows = prod(W.shape[i] for i in units)

        xp = backend.get_array_module(W.data)
        u = xp.random.randn(self._rows, 1)
        u /= xp.maximum(xp.linalg.norm(u), epsilon)
        self.u = Tensor(u, dtype=W.dtype, device=W.device)
        param.normalization = self

    def _bind_layer(self, layer, name):
        self._layer = layer

    def state_dict(self):
        """Return a snapshot of the left singular vector."""
        return {"u_data": self.u.data.copy()}

    def load_state_dict(self, state):
        """Copy the saved vector from a state dict to the buffer's device."""
        if "u_data" in state:
            self.u.load_state_dict({"data": state["u_data"]})

    def _plan_load(self, plan, state, prefix):
        """Validate the singular vector before the parent module writes its weight."""
        plan.unexpected.extend(prefix + key for key in state if key != "u_data")
        if "u_data" in state:
            plan.tensor(self.u, {"data": state["u_data"]}, prefix + "u")
        else:
            plan.missing.append(prefix + "u_data")

    def __call__(self, W: Tensor) -> Tensor:
        """Return W / sigma with the same shape as the input weight tensor W."""
        xp = backend.get_array_module(W.data)
        # Each row contains all incoming weights of one output unit.
        ordered = ops.transpose(W, axes=self._order) if self._order != tuple(range(len(W.shape))) else W
        matrix = ordered.reshape(self._rows, -1)
        u = self.u.data

        # Iterate on arrays so neither vector acquires a gradient history.
        for _ in range(self.n_iter):
            v = matrix.data.T @ u
            v /= xp.maximum(xp.linalg.norm(v), self.epsilon)
            u = matrix.data @ v
            u /= xp.maximum(xp.linalg.norm(u), self.epsilon)

        if backend.is_grad_enabled() and (self._layer is None or self._layer.training):
            self.u.data[...] = u

        # Each forward owns its constants, even when another forward updates u
        # before backward. Differentiating sigma contributes d(sigma)/dM = u v.T.
        left = Tensor(u, dtype=W.dtype, device=W.device)
        right = Tensor(v, dtype=W.dtype, device=W.device)
        sigma = ops.squeeze(left.T @ matrix @ right)
        return W / ops.maximum(sigma, self.epsilon)
