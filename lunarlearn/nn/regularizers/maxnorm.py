import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer, _unit_axes
from lunarlearn.core import Tensor


class MaxNorm(BaseRegularizer):
    """
    Max-Norm Constraint Regularizer.
    Projects parameters onto a max-norm ball during optimization.

    For each vector w along axis, project to max_norm * w / ||w|| if its
    length exceeds max_norm. Shorter vectors and zeros remain unchanged.

    Args:
        max_norm (float): Maximum vector length (default: 3.0).
        axis (int, tuple or None): Reduction axes. By default (None), reduce
            every axis outside param.unit_axes. Dense weights (out, in) reduce
            axis 1. Conv2D kernels (G, out/G, in/G, H, W) reduce (2, 3, 4)
            and Conv2DTranspose kernels reduce (1, 3, 4). For unmarked weights
            of rank two or higher, axis 0 indexes units and all remaining
            axes are reduced. An unmarked vector or scalar forms one unit,
            as does any weight with empty unit_axes. Pass axis=0 to restore
            the previous reduction along the first axis.
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, max_norm=3.0, axis=None, combine_mode="override"):
        super().__init__(combine_mode=combine_mode)
        self.max_norm = float(max_norm)
        self.axis = axis

    def loss(self, param):
        """Return zero because projection acts after the optimizer step."""
        return Tensor(0.0)

    def project(self, param):
        """Project param.data in place on its own device and return None."""
        data = param.data
        xp = backend.get_array_module(data)
        axis = self.axis if self.axis is not None else _unit_axes(param)[1]
        radius = xp.asarray(self.max_norm, dtype=data.dtype)
        norms = xp.sqrt(xp.sum(data ** 2, axis=axis, keepdims=True))
        # Avoid dividing zero vectors by zero, including for a zero radius.
        outside = norms > radius
        scale = xp.where(outside, radius / xp.where(outside, norms, 1), 1)
        data[...] = data * scale
