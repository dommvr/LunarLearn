import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class LAMB(BaseOptimizer):
    """Apply LAMB (You et al., Algorithm 2, TensorFlow Addons LAMB).

    Form u = m_hat / (sqrt(v_hat) + epsilon) + wd * w, then subtract
    lr * (||w|| / ||u||) * u. Use a unit ratio if either norm is zero.
    Bias correction uses each parameter's update count.

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment decay. Defaults to 0.9.
        beta2 (float): Second moment decay. Defaults to 0.999.
        epsilon (float): Stability constant. Defaults to 1e-6.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-6):
        super().__init__(learning_rate)
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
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
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            # Keep layer settings when delegating the update.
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
            # In-place updates keep both buffers and never store the gradient array itself
            state["m"] *= self.beta1
            state["m"] += (1 - self.beta1) * grad
            state["v"] *= self.beta2
            state["v"] += (1 - self.beta2) * (grad * grad)
            correction1 = 1 - self.beta1 ** step
            correction2 = 1 - self.beta2 ** step
            denom = xp.sqrt(state["v"])
            denom /= math.sqrt(correction2)  # sqrt(v / c2) = sqrt(v) / sqrt(c2)
            denom += self.epsilon
            update = state["m"] / correction1
            update /= denom
            weight_decay = self._get_weight_decay(param, layer)
            if weight_decay != 0.0:
                update += weight_decay * data
            w_norm = xp.linalg.norm(data)
            u_norm = xp.linalg.norm(update)
            trust_ratio = w_norm / u_norm if w_norm > 0 and u_norm > 0 else 1.0
            lr = self._get_lr(param, layer)
            data -= lr * trust_ratio * update
