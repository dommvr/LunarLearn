import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdaNorm(BaseOptimizer):
    """Apply AdamNorm (Dubey et al., arXiv:2210.06364, Algorithm 2,
    shivram1987/AdaNorm).

    Starting at zero, update e = rms_beta*e + (1-rms_beta)*||g||_2 over
    the whole parameter. The first moment uses g*e/||g||_2 when
    0 < ||g||_2 < e and g otherwise. The second always uses g^2.
    Subtract lr * m_hat / (sqrt(v_hat) + epsilon). Betas retain history.

    The authors' CIFAR10/AdamNorm.py fixes gamma at 0.95, defaults to
    coupled L2 decay and adds epsilon to v in place on every update,
    giving a floor near epsilon / (1 - beta2). Here rms_beta controls
    gamma, decay is decoupled and only the denominator uses epsilon.

    Args:
        learning_rate (float): Base learning rate. Defaults to 0.001.
        beta1 (float): First moment retention. Defaults to 0.9.
        beta2 (float): Second moment retention. Defaults to 0.999.
        epsilon (float): Update denominator constant. Defaults to 1e-8.
        use_plus (bool): Compatibility flag, undefined in the paper.
            Has no effect on the result. Defaults to False.
        rms_beta (float): Norm retention (gamma). Defaults to 0.95.
        bias_correction (bool): Correct both moments. Defaults to True.

    Attributes:
        t (int): Number of calls to step, independent of local update counts.
    """

    def __init__(self, learning_rate=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8,
                 use_plus=False, rms_beta=0.95, bias_correction=True):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.use_plus = use_plus
        self.rms_beta = xp.array(rms_beta, dtype=backend.DTYPE)
        self.bias_correction = bias_correction
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Track moments, a local step count and a scalar moving average of the gradient norm."""
        data = param.data
        xp = backend.get_array_module(data)
        return {
            "step": 0,
            "m": xp.zeros_like(data, dtype=backend.DTYPE),
            "v": xp.zeros_like(data, dtype=backend.DTYPE),
            "ema_norm": xp.array(0.0, dtype=backend.DTYPE),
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
            norm = xp.linalg.norm(grad)
            state["ema_norm"] = self.rms_beta * state["ema_norm"] + (1 - self.rms_beta) * norm
            # Only the first moment uses the raised norm.
            sample = grad
            if 0 < norm < state["ema_norm"]:
                sample = grad * (state["ema_norm"] / norm)
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * sample
            state["v"] = self.beta2 * state["v"] + (1 - self.beta2) * (grad * grad)
            # Bias correction
            if self.bias_correction:
                m_hat = state["m"] / (1 - xp.power(self.beta1, step))
                v_hat = state["v"] / (1 - xp.power(self.beta2, step))
            else:
                m_hat = state["m"]
                v_hat = state["v"]
            # Apply update
            lr = self._get_lr(param, layer)
            update = m_hat / (xp.sqrt(v_hat) + self.epsilon)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * update
