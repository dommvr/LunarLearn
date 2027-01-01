"""Normalizations shared by the layers, each as one operation of the graph."""

from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend, kernels
from lunarlearn.core.tensor.utils import ensure_tensor, promote_dtype, unbroadcast


def _normalization_rules(z, w, b, axis, epsilon, dtype, fixed=None):
    """Rebuild the statistics on tensors only when differentiating the gradient."""
    z = z.to(dtype=dtype)
    if fixed is None:
        # RMSNorm omits centering and the bias.
        centered = z if b is None else z - ops.mean(z, axis=axis, keepdims=True)
        variance = ops.mean(centered * centered, axis=axis, keepdims=True)
        inv = 1 / ops.sqrt(variance + epsilon)
        x_hat = centered * inv
    else:
        # Evaluation is affine. Use the saved value and its slope, so a later
        # update of the running mean cannot change the mixed derivative dW/dz.
        value, inv = fixed
        x_hat = (z - z.detach()) * inv + value

    def input_grad(grad, out):
        g = grad * w
        if fixed is None:
            projection = ops.mean(g * x_hat, axis=axis, keepdims=True)
            if b is not None:
                g = g - ops.mean(g, axis=axis, keepdims=True)
            g = g - x_hat * projection
        return g * inv

    def scale_grad(grad, out):
        return ops._sum_to(grad * x_hat, w.shape)

    if b is None:
        return input_grad, scale_grad
    return input_grad, scale_grad, lambda grad, out: ops._sum_to(grad, b.shape)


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
    # Only last-axis reductions paid off. For singleton groups, a fused
    # multiply-subtract can leave a rounding residual instead of exact zero.
    fused = (
        from_input and values.size and values.ndim
        and axis in (-1, values.ndim - 1)
        and values.shape[-1] > 1
        and not backend.is_array(epsilon)
        and kernels.usable(Z.data, W.data, b.data, mean)
    )
    if fused:
        data, x_hat, var, inv_std = kernels.normalize(values, W.data, b.data, mean, epsilon)
    else:
        x_hat = values - mean
        if from_input:
            var = (x_hat * x_hat).mean(axis=axis, keepdims=True)
        inv_std = 1.0 / xp.sqrt(var + epsilon)
        x_hat *= inv_std  # x_hat is a new array, so scale the centered values in place

        data = W.data * x_hat
        data += b.data
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if Z.requires_grad:
            if fused:
                g = kernels.normalize_grad(grad_out, W.data, x_hat, inv_std)
            else:
                g = grad_out * W.data
                if from_input:
                    projection = (g * x_hat).mean(axis=axis, keepdims=True)
                    g -= g.mean(axis=axis, keepdims=True)
                    g -= x_hat * projection
                g *= inv_std
            Z._accumulate_grad(g)
        if W.requires_grad:
            W._accumulate_grad(unbroadcast(grad_out * x_hat, W.shape))
        if b.requires_grad:
            b._accumulate_grad(unbroadcast(grad_out, b.shape))

    fixed = None if from_input else (x_hat, inv_std)
    # Snapshot a device scalar without reading it back during ordinary training.
    eps = epsilon.copy() if backend.is_array(epsilon) else epsilon
    ops._record_backward(out, _backward, Z, W, b, rules=(
        lambda z, w, bias: _normalization_rules(z, w, bias, axis, ops._own_coefficient(eps), dtype, fixed)
    ))
    return ops._apply_activation_hooks(out, Z, W, b), mean, var


def _rms_normalize(Z, W, epsilon, axis):
    """
    Compute W * Z / rms with rms = sqrt(mean(Z**2) + epsilon) as one graph node.

    Backward, with x_hat = Z / rms and g = dL/dout * W:

        dL/dW = sum(dL/dout * x_hat)   over the broadcast axes
        dL/dZ = (g - x_hat * mean(g * x_hat)) / rms

    The second term appears because each value also moves the rms of its group. With n
    values per group

        d(rms)/dz_j = z_j / (n * rms) = x_hat_j / n,   d(x_hat_i)/d(rms) = -x_hat_i / rms,

    so z_j receives -sum_i(g_i * x_hat_i / rms) * x_hat_j / n = -x_hat_j * mean(g * x_hat) / rms.

    Args:
        Z (Tensor): Input of any shape.
        W (Tensor): Scale. It must broadcast to the shape of Z.
        epsilon (float): Constant added to the mean square, under the root.
        axis (int or tuple): Axes of one group of values.

    Returns:
        Tensor: Result in the shape of Z. Activation hooks of Z and W receive it once.
    """
    Z = ensure_tensor(Z)
    xp = ops._array_module(Z, W)
    dtype = promote_dtype(Z, W)
    values = Z.data.astype(dtype, copy=False)
    inv_rms = 1.0 / xp.sqrt((values * values).mean(axis=axis, keepdims=True) + epsilon)
    x_hat = values * inv_rms

    out = Tensor._from_result(W.data * x_hat, dtype)
    out.is_leaf = False
    out.grad_fn = "rms_norm"

    def _backward(grad_out):
        if Z.requires_grad:
            g = grad_out * W.data
            g -= x_hat * (g * x_hat).mean(axis=axis, keepdims=True)
            g *= inv_rms
            Z._accumulate_grad(g)
        if W.requires_grad:
            W._accumulate_grad(unbroadcast(grad_out * x_hat, W.shape))

    eps = ops._own_coefficient(epsilon)
    ops._record_backward(out, _backward, Z, W, rules=(
        lambda z, w: _normalization_rules(z, w, None, axis, eps, dtype)
    ))
    return ops._apply_activation_hooks(out, Z, W)
