"""Numerical and PyTorch reference helpers for LunarLearn tests."""

import sys

import numpy as np

__all__ = ["assert_close_torch", "check_grad", "from_torch", "numeric_grad", "to_torch"]

_TOLERANCES = {
    np.float64: (1e-6, 1e-8),
    np.float32: (1e-4, 1e-5),
}


def _tolerances(precision, rtol, atol):
    default_rtol, default_atol = _TOLERANCES[precision]
    return (
        default_rtol if rtol is None else rtol,
        default_atol if atol is None else atol,
    )


def _torch_numpy(tensor):
    return tensor.detach().cpu().resolve_conj().resolve_neg().numpy()


def _as_numpy(value):
    """Read an array or tensor on the CPU, avoiding copies where possible."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return _torch_numpy(value)

    # Read LunarLearn's underlying array so the transfer follows its actual device.
    data = getattr(value, "data", None)
    if isinstance(data, np.ndarray):
        return data
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        if isinstance(value, cupy.ndarray):
            return cupy.asnumpy(value)
        if isinstance(data, cupy.ndarray):
            return cupy.asnumpy(data)
    return np.asarray(value)


def _scalar_value(result):
    result = np.asarray(result)
    if result.ndim != 0:
        raise ValueError(f"f must return a scalar, got shape {result.shape}")
    return float(result)


def numeric_grad(f, *arrays, eps=1e-6):
    """Compute central finite differences of a real scalar function.

    Args:
        f (callable): Deterministic function taking one float64 NumPy array per
            input and returning a real scalar.
        *arrays: Array-like inputs, copied to float64 before perturbation.
        eps (float): Positive, finite step size. Defaults to 1e-6.

    Returns:
        tuple[np.ndarray, ...]: One float64 gradient of the same shape as each
            input, with entries (f(x + eps) - f(x - eps)) / (2 * eps).

    Raises:
        ValueError: If eps is invalid or f returns a non-scalar value.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be positive and finite, got {eps}")

    values = tuple(np.array(array, dtype=np.float64, copy=True) for array in arrays)
    gradients = tuple(np.empty_like(value) for value in values)
    for value, gradient in zip(values, gradients, strict=True):
        for index in np.ndindex(value.shape):
            original = value[index]
            try:
                value[index] = original + eps
                # Read the scalar before the second perturbation in case it is a view.
                plus = _scalar_value(f(*values))

                value[index] = original - eps
                minus = _scalar_value(f(*values))
                gradient[index] = (plus - minus) / (2 * eps)
            finally:
                value[index] = original
    return gradients


def check_grad(fn, inputs, *, eps=1e-6, rtol=None, atol=None, seed=0):
    """Compare LunarLearn backward gradients with float64 finite differences.

    Args:
        fn (callable): Deterministic function taking one LunarLearn Tensor per
            input and returning a single Tensor of any shape.
        inputs: Sequence of real array-like values, converted to float64.
        eps (float): Finite-difference step. Defaults to 1e-6.
        rtol (float or None): Relative tolerance. None uses the float64 default.
        atol (float or None): Absolute tolerance. None uses the float64 default.
        seed (int): Seed for the normally distributed upstream gradient.
            Defaults to 0.

    Returns:
        None.

    Raises:
        AssertionError: If a gradient is missing, has the wrong shape, or
            differs from the finite-difference result.
    """
    from lunarlearn.core import Tensor
    from lunarlearn.core.backend import backend

    arrays = tuple(np.asarray(_as_numpy(value), dtype=np.float64) for value in inputs)
    tensors = tuple(
        Tensor(value.copy(), dtype=np.float64, requires_grad=True) for value in arrays
    )
    output = fn(*tensors)
    upstream = np.random.default_rng(seed).standard_normal(output.shape)
    output.backward(backend.xp.asarray(upstream))

    def projected_output(*values):
        output = fn(*(Tensor(value.copy(), dtype=np.float64) for value in values))
        # The derivative of sum(output * upstream) is exactly the VJP from backward.
        return np.sum(_as_numpy(output) * upstream, dtype=np.float64)

    expected_gradients = numeric_grad(projected_output, *arrays, eps=eps)
    rtol, atol = _tolerances(np.float64, rtol, atol)
    for i, (tensor, expected) in enumerate(
        zip(tensors, expected_gradients, strict=True)
    ):
        if tensor.grad is None:
            raise AssertionError(f"Input {i}: backward produced no gradient")
        _assert_gradient_close(_as_numpy(tensor.grad), expected, i, rtol, atol)


def _assert_gradient_close(actual, expected, input_index, rtol, atol):
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Input {input_index}: gradient shape {actual.shape}, expected {expected.shape}"
        )

    finite = np.isfinite(actual) & np.isfinite(expected)
    if np.all(finite & np.isclose(actual, expected, rtol=rtol, atol=atol)):
        return

    with np.errstate(invalid="ignore", over="ignore"):
        absolute = np.where(finite, np.abs(actual - expected), np.inf)
        relative = absolute / np.maximum(np.abs(expected), np.finfo(np.float64).tiny)
        relative = np.where(finite, relative, np.inf)
    abs_index = tuple(map(int, np.unravel_index(absolute.argmax(), expected.shape)))
    rel_index = tuple(map(int, np.unravel_index(relative.argmax(), expected.shape)))
    raise AssertionError(
        f"Input {input_index}: gradient does not match finite differences "
        f"(rtol={rtol:g}, atol={atol:g}).\n"
        f"Max abs err {absolute[abs_index]:.6g} at {abs_index}: "
        f"backward={actual[abs_index]:.9g}, numeric={expected[abs_index]:.9g}\n"
        f"Max rel err {relative[rel_index]:.6g} at {rel_index}"
    )


def assert_close_torch(ours, theirs, rtol=None, atol=None):
    """Assert equal shapes and close values after transfer to NumPy.

    Args:
        ours: LunarLearn, NumPy, CuPy, or PyTorch array or tensor to check.
        theirs: Reference value in any of the same formats.
        rtol (float or None): Relative tolerance, with a dtype-based default.
        atol (float or None): Absolute tolerance, with a dtype-based default.
            If either operand is float32, both defaults use float32 precision.

    Returns:
        None.

    Raises:
        AssertionError: If shapes or values differ outside the tolerance.
    """
    actual, expected = _as_numpy(ours), _as_numpy(theirs)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Shape mismatch: got {actual.shape}, expected {expected.shape}"
        )
    precision = (
        np.float32
        if np.float32 in (actual.dtype.type, expected.dtype.type)
        else np.float64
    )
    rtol, atol = _tolerances(precision, rtol, atol)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)


def to_torch(value, *, dtype=None, device="cpu", requires_grad=False):
    """Copy an array or tensor into an independent PyTorch tensor.

    Args:
        value: LunarLearn, NumPy, CuPy, or PyTorch array or tensor of any shape.
        dtype (torch.dtype or None): Target dtype. None preserves the input dtype.
        device (str or torch.device): Target device. Defaults to "cpu".
        requires_grad (bool): Whether to enable autograd. Defaults to False.

    Returns:
        torch.Tensor: Tensor of the same shape with independent storage.
    """
    import torch

    source = _as_numpy(value)
    array = np.array(source, dtype=source.dtype.newbyteorder("="), order="C", copy=True)
    return (
        torch.from_numpy(array)
        .to(device=device, dtype=dtype)
        .requires_grad_(requires_grad)
    )


def from_torch(tensor):
    """Copy a PyTorch tensor of NumPy-compatible dtype into a NumPy array.

    Args:
        tensor (torch.Tensor): Source tensor on any device and of any shape.

    Returns:
        np.ndarray: Detached CPU copy with the same shape and dtype, suitable
            for constructing a LunarLearn Tensor or assigning to its weights.
    """
    return _torch_numpy(tensor).copy()
