import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class LAMB(BaseOptimizer):
    """Apply LAMB (You et al., Algorithm 2, TensorFlow Addons LAMB).

    Form u = m_hat / (sqrt(v_hat) + epsilon) + wd * w, then subtract
    lr * (||w|| / ||u||) * u. Use a unit ratio if either norm is zero.
    Bias correction uses each parameter's update count.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay. Defaults to 0.9.
        beta2 (float): Second moment decay. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-6.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-6):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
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
        """Update parameters, including enabled decay in the trust ratio.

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
            m_hat = state["m"] / (1 - xp.power(self.beta1, step))
            v_hat = state["v"] / (1 - xp.power(self.beta2, step))
            update = m_hat / (xp.sqrt(v_hat) + self.epsilon)
            update += self._get_weight_decay(param, layer) * data
            w_norm = xp.linalg.norm(data)
            u_norm = xp.linalg.norm(update)
            trust_ratio = w_norm / u_norm if w_norm > 0 and u_norm > 0 else 1.0
            lr = self._get_lr(param, layer)
            data -= lr * trust_ratio * update
