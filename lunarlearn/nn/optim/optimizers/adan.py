import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Adan(BaseOptimizer):
    """Apply Adan with decoupled weight decay (Xie et al., sail-sg/Adan).

    Betas retain history (one minus the paper's betas). Average g, its
    difference d (zero on the first update), and (g + beta2*d)^2.
    Subtract lr * (m_hat + beta2*d_hat) / (sqrt(s_hat) + epsilon).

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
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.beta3 = xp.array(beta3, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.enable_weight_decay = True
        self.weight_decay = xp.array(weight_decay, dtype=backend.DTYPE)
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
        xp = backend.xp
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            state["step"] += 1
            step = state["step"]
            delta_g = grad - state["prev_grad"]
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad
            state["d"] = self.beta2 * state["d"] + (1 - self.beta2) * delta_g
            extrapolated = grad + self.beta2 * delta_g
            state["s"] = self.beta3 * state["s"] + (1 - self.beta3) * extrapolated ** 2
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            d_hat = state["d"] / (1 - xp.power(self.beta2, step))
            s_hat = state["s"] / (1 - xp.power(self.beta3, step))
            update = (m_hat + self.beta2 * d_hat) / (xp.sqrt(s_hat) + self.epsilon)
            state["prev_grad"][...] = grad
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
