import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Ranger(BaseOptimizer):
    """Combine RAdam with Lookahead.

    Use m_hat until rho_t > 5, then scale it by
    r_t * sqrt(1-beta2**t) / (sqrt(v) + epsilon). Every k local steps,
    set both weights to slow + alpha * (fast - slow).

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment retention. Defaults to 0.9.
        beta2 (float): Second moment retention. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        k (int): Lookahead interval. Defaults to 6.
        alpha (float): Lookahead interpolation factor. Defaults to 0.5.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    _saved_fields = BaseOptimizer._saved_fields + ("step_counter",)

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999,
                 epsilon=1e-8, k=6, alpha=0.5):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.k = k
        self.alpha = alpha
        self.t = 0
        self.step_counter = 0
        self.rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
        self.state = {}

    def _init_state(self, param, grad):
        """Start moments and a local count, copying the initial weights for Lookahead."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "step": 0,
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "slow": data.copy(),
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
        self.step_counter += 1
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
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            beta2_t = xp.power(self.beta2, step)
            rho_t = self.rho_inf - 2.0 * step * beta2_t / (1.0 - beta2_t)
            lr = self._get_lr(param, layer)
            if rho_t > 5:
                r_t = xp.sqrt(((rho_t - 4.0) * (rho_t - 2.0) * self.rho_inf) /
                              ((self.rho_inf - 4.0) * (self.rho_inf - 2.0) * rho_t))
                adaptive_lr = xp.sqrt(1 - beta2_t) / (xp.sqrt(state["v"]) + self.epsilon)
                update = r_t * m_hat * adaptive_lr
            else:
                update = m_hat
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
            # Lookahead update
            if step % self.k == 0:
                state["slow"] += self.alpha * (data - state["slow"])
                data[...] = state["slow"]
