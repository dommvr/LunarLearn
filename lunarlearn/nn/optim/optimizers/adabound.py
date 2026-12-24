import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.optimizers.base_optimizer import BaseOptimizer


class AdaBound(BaseOptimizer):
    """
    AdaBound optimizer with autograd support.

    This optimizer implements the AdaBound algorithm, which applies dynamic bounds
    on learning rates to combine the benefits of adaptive methods like Adam with
    the generalization of SGD by transitioning to fixed learning rates over time.
    Clip lr * sqrt(1 - beta2**t) / ((1 - beta1**t) * (sqrt(v) + epsilon))
    before multiplying by the uncorrected first moment. Bounds follow
    final_lr * learning_rate / initial_lr independently of layer overrides.

    `step` writes the buffers and the weights in place, so it allocates only temporaries.

    Args:
        learning_rate (float, optional):
            Initial learning rate. Default is 1e-3.
        final_lr (float, optional):
            Final learning rate for bounding. Default is 0.1.
        beta1 (float, optional):
            Exponential decay rate for the first moment estimates. Default is 0.9.
        beta2 (float, optional):
            Exponential decay rate for the second moment estimates. Default is 0.999.
        gamma (float, optional):
            Convergence speed of the bound functions. Default is 1e-3.
        epsilon (float, optional):
            Small constant for numerical stability. Default is 1e-8.
    Attributes:
        state (dict):
            Per-parameter state storing first and second moment estimates.
        t (int):
            Number of calls to step. Bias correction uses local counts.
    Methods:
        step(params: List[Union[Parameter, dict]]):
            Perform one optimization step over a list of parameters. Supports
            both raw Parameters and dictionaries containing {"param": Parameter, "layer": Layer}.
    """
    _saved_fields = BaseOptimizer._saved_fields + ("initial_lr",)

    def __init__(self, learning_rate=1e-3, final_lr=0.1, beta1=0.9, beta2=0.999,
                 gamma=1e-3, epsilon=1e-8):
        super().__init__(learning_rate)
        self.initial_lr = self.learning_rate.copy()
        # Python numbers: beta1**t is then host arithmetic, not a kernel on a 0-d GPU array
        self.final_lr = float(final_lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.t = 0
        self.state = {} # store moments per parameter
        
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
        self.t += 1
        # The scheduled rate also rescales the bounds, equally for every parameter.
        final_lr = self.final_lr * self.learning_rate / self.initial_lr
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
            lr = self._get_lr(param, layer)
            # Clipping is nonlinear, so both bias corrections must precede it.
            scale = lr * math.sqrt(1 - self.beta2 ** step) / (1 - self.beta1 ** step)
            step_size = scale / (xp.sqrt(state["v"]) + self.epsilon)
            progress = self.gamma * step
            lower_bound = final_lr * (1 - 1 / (progress + 1))
            # gamma=0 never narrows the bounds, so the upper one stays infinite.
            upper_bound = final_lr * (1 + 1 / progress if progress else math.inf)
            step_size = xp.clip(step_size, lower_bound, upper_bound)
            self._apply_weight_decay(param, layer, lr)
            data -= step_size * state["m"]
