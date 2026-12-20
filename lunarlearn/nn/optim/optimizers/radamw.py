import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class RAdamW(BaseOptimizer):
    """Apply rectified Adam with decoupled weight decay using each parameter's update count.

    Subtract lr * m_hat until rho_t > 5. Then scale the update by
    r_t * sqrt(1 - beta2**t) / (sqrt(v) + epsilon).

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay. Defaults to 0.9.
        beta2 (float): Second moment decay. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.01.
            Set enable_weight_decay=False to disable decay.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(
        self, learning_rate=0.001, beta1=0.9, beta2=0.999,
        epsilon=1e-8, weight_decay=0.01
    ):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.weight_decay = xp.array(weight_decay, dtype=backend.DTYPE)
        self.enable_weight_decay = True
        self.t = 0
        self.rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
        self.state = {}

    def _init_state(self, param, grad):
        """Start both gradient moments and the local update count at zero."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "step": 0,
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
            # Keep layer settings when delegating the update.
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
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            beta2_t = xp.power(self.beta2, step)
            rho_t = self.rho_inf - 2.0 * step * beta2_t / (1.0 - beta2_t)
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            if rho_t > 5:
                r_t = xp.sqrt(((rho_t - 4.0) * (rho_t - 2.0) * self.rho_inf) /
                              ((self.rho_inf - 4.0) * (self.rho_inf - 2.0) * rho_t))
                adaptive_lr = xp.sqrt(1 - beta2_t) / (xp.sqrt(state["v"]) + self.epsilon)
                data -= lr * r_t * m_hat * adaptive_lr
            else:
                data -= lr * m_hat
