from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core import Tensor, Parameter, ops


def _unit_axes(param, dim):
    """Resolve unit axes in row order and reject duplicates after wrapping."""
    if dim is None:
        dim = param.unit_axes if param.unit_axes is not None else (0,)
    axes = dim if isinstance(dim, tuple) else (dim,)
    ndim = len(param.shape)
    if any(not isinstance(i, Integral) or not -ndim <= i < ndim for i in axes):
        raise ValueError(f"dim must index a weight of shape {param.shape}, got {dim}")
    axes = tuple(i % ndim for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError(f"dim must contain distinct axes for shape {param.shape}, got {dim}")
    return axes


class WeightNorm(Stateful):
    """Reparameterize a weight as g * v / ||v||, keeping the weight itself as v.

    Args:
        param (Parameter): Direction tensor of shape (*dims).
        dim (int, tuple of int or None): Unit axes in the desired order.
            None (default) uses param.unit_axes, falling back to axis 0 for
            unmarked weights. An empty tuple treats the tensor as one unit.
        epsilon (float): Minimum divisor for zero or tiny norms (default 1e-8).

    The scale g starts at the L2 norm over all non-unit axes. Its other
    dimensions have size one so it broadcasts to the shape of the weight.

    Dense uses axis 0 (1 for transposed weights). Convolutions use axes
    (0, 1) of (groups, out_per_group, in_per_group, *kernel). Transposed
    convolutions swap the channel axes and use (0, 2). Each output filter
    has its own unit, whereas torch with dim=1 on grouped transposed
    kernels shares a unit across groups at each output index.

    Raises:
        ValueError: If an axis is repeated or out of range or epsilon is not positive.
    """

    def __init__(self, param: Parameter, dim=None, epsilon=1e-8):
        units = _unit_axes(param, dim)
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        self.dim = units[0] if len(units) == 1 else units
        self.epsilon = epsilon
        self._axes = tuple(i for i in range(len(param.shape)) if i not in units)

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

    def _plan_load(self, plan, state, prefix):
        """Validate the scale before the parent module writes the direction."""
        plan.unexpected.extend(prefix + key for key in state if not key.startswith("g_"))
        scale = {key[2:]: value for key, value in state.items() if key.startswith("g_")}
        plan.tensor(self.g, scale, prefix + "g")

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
