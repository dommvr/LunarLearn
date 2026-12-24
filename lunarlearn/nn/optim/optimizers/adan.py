import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Adan(BaseOptimizer):
    """Apply Adan with decoupled weight decay (Xie et al., sail-sg/Adan).

    Betas retain history (one minus the paper's betas). Average g, its
    difference d (zero on the first update), and (g + beta2*d)^2.
    Subtract lr * (m_hat + beta2*d_hat) / (sqrt(s_hat) + epsilon).

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    This matches the authors' no_prox=True decay, multiplying the old
    weights by 1 - lr*weight_decay before the update. Their default
    divides by 1 + lr*weight_decay after the update. Bias correction
    counts updates per parameter instead of using group['step'].

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): Gradient retention. Defaults to 0.98.
        beta2 (float): Difference retention. Defaults to 0.92.
        beta3 (float): Squared gradient retention. Defaults to 0.99.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.0.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.98, beta2=0.92,
                 beta3=0.99, epsilon=1e-8, weight_decay=0.0):
        super().__init__(learning_rate)
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.beta3 = float(beta3)
        self.epsilon = float(epsilon)
        self.enable_weight_decay = True
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start three moments and a count, seeding the previous gradient so the first difference is zero."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "step": 0,
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "d": xp.zeros_like(data, dtype=backend.DTYPE),
            "s": xp.zeros_like(data, dtype=backend.DTYPE),
            "prev_grad": grad.copy(),
        }

    def step(self, params):
        """Update parameters, applying enabled decay first.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.

        Raises:
            KeyError: If an existing parameter state lacks its update count.
        """
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            xp = backend.get_array_module(data)
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            state["step"] += 1
            step = state["step"]
            delta_g = grad - state["prev_grad"]
            # In-place updates keep all buffers and never store the gradient array itself
            state["m"] *= self.beta1
            state["m"] += (1 - self.beta1) * grad
            state["d"] *= self.beta2
            state["d"] += (1 - self.beta2) * delta_g
            extrapolated = grad + self.beta2 * delta_g
            state["s"] *= self.beta3
            state["s"] += (1 - self.beta3) * (extrapolated * extrapolated)
            correction1 = 1 - self.beta1 ** step
            correction2 = 1 - self.beta2 ** step
            correction3 = 1 - self.beta3 ** step
            # The corrections divide numbers instead of arrays: beta2 * d_hat = (beta2 / c2) * d
            update = state["m"] / correction1
            update += (self.beta2 / correction2) * state["d"]
            denom = xp.sqrt(state["s"])
            denom /= math.sqrt(correction3)  # sqrt(s / c3) = sqrt(s) / sqrt(c3)
            denom += self.epsilon
            update /= denom
            state["prev_grad"][...] = grad
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
