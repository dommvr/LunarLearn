"""Reverse-mode differentiation with explicit inputs and outputs."""

from .backend import backend
from .tensor.parameter import Parameter
from .tensor.tensor import Tensor, _gradient_root


def _sequence(values):
    return values if isinstance(values, (list, tuple)) else (values,)


def _tensors(values, name):
    tensors = tuple(t.master if isinstance(t, Parameter) else t for t in _sequence(values))
    if not tensors or not all(isinstance(t, Tensor) for t in tensors):
        raise TypeError(f"{name} must contain one or more tensors or parameters.")
    if not all(t.requires_grad for t in tensors):
        raise RuntimeError(f"All {name} must have requires_grad=True. Check the forward pass.")
    return tensors


def _seed(output, value):
    if isinstance(value, Tensor):
        value = value.data
    xp = backend.get_array_module(output.data, value)
    if value is None:
        if output.data.size != 1:
            raise RuntimeError(f"Specify grad_outputs for output shape {output.shape}.")
        return xp.ones_like(output.data)
    if value.shape != output.shape:
        raise RuntimeError(f"Expected grad_outputs shape {output.shape}, got {value.shape}.")
    if value.dtype.kind == "c":
        raise RuntimeError("Use real grad_outputs. Complex gradients are unsupported.")
    return value.astype(output.dtype, copy=False)


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False):
    """Compute sum_i J_i.T @ grad_outputs[i] for each input without changing .grad.

    Args:
        outputs (Tensor or Parameter or sequence): Differentiable results of any shape.
        inputs (Tensor or Parameter or sequence): Variables to differentiate with respect to.
        grad_outputs (array, Tensor or sequence, optional): One seed per output with
            matching shape and device. None means one for a single-element output.
        retain_graph (bool, optional): Keep the graph for another pass. Defaults to create_graph.
        create_graph (bool): Request differentiable gradients. Defaults to False.
        allow_unused (bool): Return None for unused inputs. Defaults to False.

    Returns:
        tuple: One gradient tensor of matching shape per input, or None for unused inputs.

    Raises:
        TypeError: If outputs or inputs are empty or contain invalid objects.
        RuntimeError: For invalid seeds, untracked tensors, complex or released paths
            or unused inputs unless allowed.
    """
    if create_graph:
        raise NotImplementedError("Differentiable gradients are not available yet.")
    outputs = _tensors(outputs, "outputs")
    inputs = _tensors(inputs, "inputs")
    values = (None,) * len(outputs) if grad_outputs is None else _sequence(grad_outputs)
    if len(values) != len(outputs):
        raise RuntimeError(f"Expected {len(outputs)} grad_outputs, got {len(values)}.")
    seeds = [_seed(t, v) for t, v in zip(outputs, values, strict=True)]
    root, seed = outputs[0], seeds[0]
    if len(outputs) > 1:
        root = _gradient_root(outputs, tuple(enumerate(seeds)))
        seed = root.data
    try:
        gradients = root._backpropagate(seed, inputs=set(inputs), allow_unused=allow_unused)
        return tuple(Tensor(gradients[t], dtype=t.dtype, device=t.device) if t in gradients else None
                     for t in inputs)
    finally:
        if not retain_graph:
            root._release_graph()
