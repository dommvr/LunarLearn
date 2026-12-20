import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdamW(BaseOptimizer):
    """Apply Adam with decoupled weight decay.

    Each step multiplies the old weights by `1 - lr * weight_decay` before
    subtracting the adaptive update. Bias correction uses each parameter's
    update count. Set `enable_weight_decay=False` to disable decay.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay rate. Defaults to 0.9.
        beta2 (float): Second moment decay rate. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        weight_decay (float): Decoupled decay coefficient. Defaults to 0.01.

    Attributes:
        t (int): Number of calls to `step`.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999,
                 epsilon=1e-8, weight_decay=0.01):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.weight_decay = xp.array(weight_decay, dtype=backend.DTYPE)
        self.enable_weight_decay = True
        self.t = 0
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
            # Otherwise, use *this* optimizer to update it
            grad = param.grad
            data = param.data
            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]
            step = state["step"] + 1
            state["step"] = step
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            v_hat = state["v"] / (1 - xp.power(self.beta2, step))
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * m_hat / (xp.sqrt(v_hat) + self.epsilon)
