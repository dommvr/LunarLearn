"""The normalization shared by LayerNorm and BatchNorm, as one operation of the graph."""

from lunarlearn.core import Tensor, ops
from lunarlearn.core.tensor.utils import ensure_tensor, promote_dtype


def _sum_to(grad, shape):
    """Sum a gradient over the axes along which a parameter of this shape was broadcast."""
    lead = grad.ndim - len(shape)
    axes = tuple(i for i in range(grad.ndim) if i < lead or shape[i - lead] == 1)
    return grad.sum(axis=axes).reshape(shape)


def _affine_normalize(Z, W, b, epsilon, axis=None, mean=None, var=None, name="normalize"):
    """
    Compute W * (Z - mean) / sqrt(var + epsilon) + b as one graph node.

    Built from separate operations, this formula needs about ten nodes, each with its own
    kernels, arrays and backward rule. One node with the derivative worked out by hand
    gives the same values and gradients with fewer of them.

    Backward, with x_hat = (Z - mean) * inv_std and g = dL/dout * W:

        dL/dW = sum(dL/dout * x_hat),  dL/db = sum(dL/dout)   over the broadcast axes
        dL/dZ = inv_std * g                                   for given statistics
        dL/dZ = inv_std * (g - mean(g) - x_hat * mean(g * x_hat))

    The last form applies when the statistics come from Z itself. Then each value also moves
    the mean and the variance of its group. With n values per group

        d(mean)/dz = 1 / n,   d(inv_std)/dz = -inv_std**2 * x_hat / n,

    which gives the terms with mean(g) and mean(g * x_hat).

    Args:
        Z (Tensor): Input of any shape.
        W, b (Tensor): Scale and shift. They must broadcast to the shape of Z.
        epsilon (float): Constant added to the variance, under the root.
        axis (int or tuple, optional): Axes of one group of values. Required without statistics.
        mean, var (array, optional): Fixed statistics, e.g. running estimates.
        name (str): Operation name shown in the graph.

    Returns:
        tuple[Tensor, array, array]: Result in the shape of Z, and the mean and the population
        variance used. Activation hooks of Z, W and b receive the result once.
    """
    Z = ensure_tensor(Z)
    from_input = mean is None
    xp = ops._array_module(Z, W, b, *(() if from_input else (mean, var)))
    dtype = promote_dtype(Z, W, b, *(() if from_input else (mean, var)))
    values = Z.data.astype(dtype, copy=False)

    if from_input:
        mean = values.mean(axis=axis, keepdims=True)
        x_hat = values - mean
        var = (x_hat * x_hat).mean(axis=axis, keepdims=True)
    else:
        x_hat = values - mean
    inv_std = 1.0 / xp.sqrt(var + epsilon)
    x_hat *= inv_std  # x_hat is a new array, so scale the centered values in place

    data = W.data * x_hat
    data += b.data
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if Z.requires_grad:
            g = grad_out * W.data
            if from_input:
                projection = (g * x_hat).mean(axis=axis, keepdims=True)
                g -= g.mean(axis=axis, keepdims=True)
                g -= x_hat * projection
            g *= inv_std
            Z._accumulate_grad(g)
        if W.requires_grad:
            W._accumulate_grad(_sum_to(grad_out * x_hat, W.shape))
        if b.requires_grad:
            b._accumulate_grad(_sum_to(grad_out, b.shape))

    ops._record_backward(out, _backward, Z, W, b)
    return ops._apply_activation_hooks(out, Z, W, b), mean, var
