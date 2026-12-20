import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core import Tensor, Parameter, ops


class SpectralNorm(Stateful):
    """Divide a weight W by an estimate of its largest singular value.

    Args:
        param (Parameter): Weight to normalize, of shape (*dims).
        dim (int or None): Output axis (default 0). Use 1 for grouped convolutions
            with shape (groups, out, in, *kernel). None uses the last unit axis.
        n_iter (int): Power iterations per forward pass (default 1).
        epsilon (float): Lower bound for divisors (default 1e-12).

    Power iteration estimates the left and right singular vectors of the
    matrix M with shape (dims[dim], -1). Only M in sigma = u.T @ M @ v
    participates in differentiation. The saved u is a non-trainable buffer.
    Evaluation and no_grad() use temporary estimates without updating it.

    Raises:
        ValueError: If dim is invalid or n_iter or epsilon is not positive.
    """

    def __init__(self, param: Parameter, dim=0, n_iter=1, epsilon=1e-12):
        ndim = len(param.shape)
        if dim is None:
            dim = param.unit_axes[-1] if param.unit_axes else 0
        if not -ndim <= dim < ndim:
            raise ValueError(f"dim must index a weight of shape {param.shape}, got {dim}")
        if n_iter < 1:
            raise ValueError(f"n_iter must be positive, got {n_iter}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        self.param = param
        self.dim = dim % ndim
        self.n_iter = n_iter
        self.epsilon = epsilon
        self._layer = None

        W = param.master
        self.W_shape = W.shape
        self._order = (self.dim,) + tuple(i for i in range(ndim) if i != self.dim)

        xp = backend.get_array_module(W.data)
        u = xp.random.randn(W.shape[self.dim], 1)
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
            self.u.data[...] = backend.to_device(state["u_data"], self.u.device)

    def __call__(self, W: Tensor) -> Tensor:
        """Return W / sigma with the same shape as the input weight tensor W."""
        xp = backend.get_array_module(W.data)
        # (groups, out, in, *kernel) -> (out, groups * in * kernel_size)
        ordered = ops.transpose(W, axes=self._order) if self.dim else W
        matrix = ordered.reshape(W.shape[self.dim], -1)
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
