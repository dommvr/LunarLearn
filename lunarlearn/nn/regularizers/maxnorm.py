import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.regularizers.base_regularizer import BaseRegularizer
from lunarlearn.core import Tensor


class MaxNorm(BaseRegularizer):
    """
    Max-Norm Constraint Regularizer.
    Projects parameters onto a max-norm ball during optimization.

    For each vector w along axis, project to max_norm * w / ||w|| if its
    length exceeds max_norm. Shorter vectors and zeros remain unchanged.

    Args:
        max_norm (float): Maximum vector length (default: 3.0).
        axis (int or tuple): Axes defining each vector (default: 0).
        combine_mode (str): 'override' (default) or 'additive' for local penalties.
    """
    def __init__(self, max_norm=3.0, axis=0, combine_mode="override"):
        xp = backend.xp
        super().__init__(combine_mode=combine_mode)
        self.max_norm = xp.array(max_norm, dtype=backend.DTYPE)
        self.axis = axis

    def loss(self, param):
        """Return zero because projection acts after the optimizer step."""
        return Tensor(0.0)

    def project(self, param):
        """Scale vectors longer than max_norm in place, preserving master storage."""
        data = param.data
        xp = backend.get_array_module(data)
        norms = xp.sqrt(xp.sum(data ** 2, axis=self.axis, keepdims=True))
        # Avoid dividing zero vectors by zero, including for a zero radius.
        outside = norms > self.max_norm
        scale = xp.where(outside, self.max_norm / xp.where(outside, norms, 1), 1)
        data[...] = data * scale
