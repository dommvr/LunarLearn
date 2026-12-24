import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Shampoo(BaseOptimizer):
    """Precondition the gradient along its k axes of length greater than one.

    A bias of shape (F, 1) with F > 1 has k = 1. For ConvND weights
    with G = 1, the group axis is ignored, as is any other singleton
    axis. Scalars and all-singleton tensors use the graft step directly.

    Each unfolding G contributes G @ G.T to a cumulative Gram matrix
    initialized with epsilon * I. Apply its power -1/(2k) along that
    axis, then match the direction's norm to an SGD or Adam step.

    Args:
        learning_rate (float): Base rate. Defaults to 0.001.
        beta (float): Adam momentum retention. Defaults to 0.9.
        epsilon (float): Ridge and denominator offset. Defaults to 1e-12.
        update_freq (int): Local steps between root refreshes (default
            10). Use identity until the first refresh.
        graft (str): Source of step length, "adam" (default) or "sgd".
        beta2 (float): Adam variance retention. Defaults to 0.999.
    """

    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-12,
                 update_freq=10, graft="adam", beta2=0.999):
        super().__init__(learning_rate)
        # Python numbers: beta**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta = float(beta)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.update_freq = update_freq
        self.graft = graft
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Store a Gram matrix and inverse root per non-singleton axis, a count and optional Adam moments."""
        data = param.data
        xp = backend.get_array_module(data)
        shape = data.shape
        axes = [axis for axis, size in enumerate(shape) if size > 1]
        state = {
            "step": 0,
            "preconds": [
                self.epsilon * xp.eye(shape[i], dtype=backend.DTYPE) for i in axes
            ],
            "invs": [xp.eye(shape[i], dtype=backend.DTYPE) for i in axes],
        }
        if self.graft == "adam":
            state.update({
                "m": xp.zeros_like(data, dtype=backend.DTYPE),
                "v": xp.zeros_like(data, dtype=backend.DTYPE),
            })
        return state

    def step(self, params):
        """Update parameters in place after any enabled weight decay.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from Module.parameters(with_layer=True).
        """
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad.astype(backend.DTYPE, copy=False)
            data = param.data
            xp = backend.get_array_module(data)
            lr = self._get_lr(param, layer)
            shape = data.shape
            axes = [axis for axis, size in enumerate(shape) if size > 1]
            rank = len(axes)

            # Initialize state
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)

            state = self.state[param]

            state["step"] += 1
            t = state["step"]
            for index, mode in enumerate(axes):
                gram = state["preconds"][index]
                rows = xp.moveaxis(grad, mode, 0).reshape(shape[mode], -1)
                gram += rows @ rows.T
                if t % self.update_freq == 0:
                    # Use master precision even under autocast. Roundoff can
                    # erase the ridge in numerically singular Gram matrices.
                    values, basis = xp.linalg.eigh(gram)
                    powers = xp.maximum(values, self.epsilon) ** (-0.5 / rank)
                    state["invs"][index] = (basis * powers) @ basis.T

            # Apply preconditioning
            g_pre = grad
            for index, mode in enumerate(axes):
                inv_root = state["invs"][index]
                g_pre = xp.tensordot(inv_root, g_pre, axes=[[1], [mode]])
                g_pre = xp.moveaxis(g_pre, 0, mode)

            # Grafting
            if self.graft == "sgd":
                graft_step = grad  # the gradient array itself, so it must not change below
            elif self.graft == "adam":
                state["m"] *= self.beta
                state["m"] += (1 - self.beta) * grad
                state["v"] *= self.beta2
                state["v"] += (1 - self.beta2) * (grad * grad)
                denom = xp.sqrt(state["v"])
                denom /= math.sqrt(1 - self.beta2 ** t)  # sqrt(v / c2) = sqrt(v) / sqrt(c2)
                denom += self.epsilon
                graft_step = state["m"] / (1 - self.beta ** t)
                graft_step /= denom
            else:
                raise ValueError(f"Unknown graft type: {self.graft}")

            # Without a preconditioned direction, keep the signed graft
            # (Adam momentum can persist even when the gradient is zero).
            if axes:
                graft_norm = xp.linalg.norm(graft_step)
                shampoo_norm = xp.linalg.norm(g_pre) + self.epsilon
                scaled_update = g_pre * (graft_norm / shampoo_norm)
            else:
                scaled_update = graft_step

            # Apply update
            self._apply_weight_decay(param, layer, lr)
            data -= lr * scaled_update