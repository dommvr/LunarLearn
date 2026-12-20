import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class QHAdamW(BaseOptimizer):
    """Apply quasi-hyperbolic Adam using bias-corrected moments.

    Interpolate g with m_hat and g^2 with v_hat using nu1 and nu2,
    then subtract lr * m_qh / (sqrt(v_qh) + epsilon).

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment retention. Defaults to 0.95.
        beta2 (float): Second moment retention. Defaults to 0.999.
        nu1 (float): Weight of m_hat. Defaults to 0.7.
        nu2 (float): Weight of v_hat. Defaults to 1.0.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.01.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.95, beta2=0.999,
                 nu1=0.7, nu2=1.0, epsilon=1e-8, weight_decay=0.01):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.nu1 = xp.array(nu1, dtype=backend.DTYPE)
        self.nu2 = xp.array(nu2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.enable_weight_decay = True
        self.weight_decay = xp.array(weight_decay, dtype=backend.DTYPE)
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start both gradient moments and the local update count at zero."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "step": 0,
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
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
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            v_hat = state["v"] / (1 - xp.power(self.beta2, step))
            m_qh = (1 - self.nu1) * grad + self.nu1 * m_hat
            v_qh = (1 - self.nu2) * (grad * grad) + self.nu2 * v_hat
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * m_qh / (xp.sqrt(v_qh) + self.epsilon)
