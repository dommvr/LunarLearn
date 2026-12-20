import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Nadam(BaseOptimizer):
    """Apply NAdam with scheduled Nesterov momentum.

    For mu_t = beta1 * (1 - 0.5 * 0.96**(t * momentum_decay)), use
    products of mu through local steps t and t+1 to correct the gradient
    and first moment respectively. Scale by lr / (sqrt(v_hat) + epsilon).

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay. Defaults to 0.9.
        beta2 (float): Second moment decay. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-8.
        momentum_decay (float): Momentum schedule exponent factor. Defaults to 4e-3.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, momentum_decay=4e-3):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.momentum_decay = xp.array(momentum_decay, dtype=backend.DTYPE)
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start both moments and the step count at zero and the momentum product at one."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "step": 0,
            "mu_product": xp.array(1.0, dtype=backend.DTYPE),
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
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            v_hat = state["v"] / (1 - xp.power(self.beta2, step))

            mu = self.beta1 * (1 - 0.5 * xp.power(0.96, step * self.momentum_decay))
            mu_next = self.beta1 * (1 - 0.5 * xp.power(0.96, (step + 1) * self.momentum_decay))
            state["mu_product"] *= mu
            # The lookahead uses one extra factor without advancing the stored product.
            product = state["mu_product"]
            nesterov_m = ((1 - mu) * grad / (1 - product)
                          + mu_next * state["m"] / (1 - product * mu_next))
            lr = self._get_lr(param, layer)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * nesterov_m / (xp.sqrt(v_hat) + self.epsilon)
