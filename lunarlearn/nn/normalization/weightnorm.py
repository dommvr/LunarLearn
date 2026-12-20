import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core import Tensor, Parameter, ops


class WeightNorm(Stateful):
    """Reparameterize a weight as g * v / ||v||, keeping the weight itself as v.

    Args:
        param (Parameter): Direction tensor of shape (*dims).
        dim (int): Axis with one scale per index (default 0).
        epsilon (float): Minimum divisor for zero or tiny norms (default 1e-8).

    The scale g starts at the L2 norm over all axes except dim. Its other
    dimensions have size one so it broadcasts to the shape of the weight.

    Raises:
        ValueError: If dim is outside the weight or epsilon is not positive.
    """

    def __init__(self, param: Parameter, dim=0, epsilon=1e-8):
        ndim = len(param.shape)
        if not -ndim <= dim < ndim:
            raise ValueError(f"dim must index a weight of shape {param.shape}, got {dim}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        self.dim = dim % ndim
        self.epsilon = epsilon
        self._axes = tuple(i for i in range(ndim) if i != self.dim)

        with backend.no_grad():
            g = ops.norm(param.master, axis=self._axes, keepdims=True, eps=0)
        self.g = Parameter(g, requires_grad=param.requires_grad)
        self.g.unit_axes = ()
        self._inherit_settings(param)

        param.normalization = self

    def _inherit_settings(self, param):
        self.g.frozen = param.frozen
        self.g.decay_exempt = param.decay_exempt
        self.g.lr_scale = param.lr_scale

    def _bind_layer(self, layer, name):
        # set_param may list normalization before the other weight settings.
        self._inherit_settings(getattr(layer, name))

    def state_dict(self):
        """Return the scale's state. The parent parameter saves the direction."""
        return {f"g_{key}": value for key, value in self.g.state_dict().items()}

    def load_state_dict(self, state):
        """Restore the scale and its gradient from a state dict on either device."""
        self.g.load_state_dict({key[2:]: value for key, value in state.items() if key.startswith("g_")})

    def __call__(self, v: Tensor) -> Tensor:
        """Return the scaled direction with the same shape as the input tensor v."""
        g = self.g.to_compute()
        v_norm = ops.norm(v, axis=self._axes, keepdims=True, eps=0)
        return g * (v / ops.maximum(v_norm, self.epsilon))

    def parameters(self):
        """Return the single additional parameter, g."""
        return [self.g]

    def named_parameters(self, prefix: str = ""):
        """Return the scale with its optionally prefixed name."""
        return [(f"{prefix}.g" if prefix else "g", self.g)]
