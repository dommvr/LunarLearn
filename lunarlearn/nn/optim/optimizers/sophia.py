import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class Sophia(BaseOptimizer):
    """Apply Sophia with a squared-gradient curvature proxy.

    Each component moves by -lr * clip(m / max(h, epsilon), -rho, rho).
    Both m and h are exponential averages without bias correction.
    G uses elementwise squared gradients and H uses their mean per
    parameter. Neither mode requires a separate Hessian evaluation.

    Args:
        learning_rate (float): Base rate. Defaults to 0.001.
        beta1 (float): Momentum retention. Defaults to 0.965.
        beta2 (float): Curvature retention. Defaults to 0.99.
        rho (float): Maximum absolute direction. Defaults to 0.04.
        epsilon (float): Curvature floor. Defaults to 1e-8.
        mode (str): "G" (default) or "H", case insensitive.
    """

    def __init__(self, learning_rate=0.001, beta1=0.965, beta2=0.99,
                 rho=0.04, epsilon=1e-8, mode="G"):
        xp = backend.xp
        super().__init__(learning_rate)
        self.beta1 = xp.array(beta1, dtype=backend.DTYPE)
        self.beta2 = xp.array(beta2, dtype=backend.DTYPE)
        self.rho = xp.array(rho, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
        self.mode = mode.upper()
        if self.mode not in ("G", "H"):
            raise ValueError(f"Expected mode G or H, got {mode!r}")
        self.t = 0
        self.state = {}

    def _init_state(self, param, grad):
        """Start momentum and curvature, elementwise in G mode or with scalar curvature in H mode."""
        data = param.data
        xp = backend.get_array_module(data)
        state = {"m": xp.zeros_like(data, dtype=backend.DTYPE)}
        if self.mode == "G":
            state["h"] = xp.zeros_like(data, dtype=backend.DTYPE)
        elif self.mode == "H":
            state["h"] = xp.array(0.0, dtype=backend.DTYPE)
        return state

    def step(self, params):
        """Update parameters in place after any enabled weight decay.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from Module.parameters(with_layer=True).
        """
        xp = backend.xp
        self.t += 1
        for param, layer, custom_optim in self._iter_params(params):
            if custom_optim is not None and custom_optim is not self:
                custom_optim.step([{"param": param, "layer": layer}])
                continue
            grad = param.grad
            data = param.data
            lr = self._get_lr(param, layer)

            if param not in self.state:
                self.state[param] = self._init_state(param, grad)
            state = self.state[param]

            # Update momentum
            state["m"] = self.beta1 * state["m"] + (1 - self.beta1) * grad

            curvature = grad * grad
            if self.mode == "H":
                curvature = xp.mean(curvature)
            state["h"] = self.beta2 * state["h"] + (1 - self.beta2) * curvature
            direction = state["m"] / xp.maximum(state["h"], self.epsilon)
            self._apply_weight_decay(param, layer, lr)
            data -= lr * xp.clip(direction, -self.rho, self.rho)
