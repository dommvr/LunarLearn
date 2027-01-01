"""Reverse-mode differentiation with explicit inputs and outputs."""

from contextlib import nullcontext

from .backend import backend
from .tensor.parameter import Parameter
from .tensor.tensor import Tensor, _gradient_mode, _gradient_root, _retain_graph


def _sequence(values):
    return values if isinstance(values, (list, tuple)) else (values,)


def _tensors(values, name):
    tensors = tuple(t.master if isinstance(t, Parameter) else t for t in _sequence(values))
    if not tensors or not all(isinstance(t, Tensor) for t in tensors):
        raise TypeError(f"{name} must contain one or more tensors or parameters.")
    if not all(t.requires_grad for t in tensors):
        raise RuntimeError(f"All {name} must have requires_grad=True. Check the forward pass.")
    return tensors


def _seed(output, value, create_graph):
    seed = value
    if isinstance(value, Tensor):
        value = value.data
    elif value is not None and not backend.is_array(value):
        raise TypeError(f"Each grad_outputs entry must be an array, Tensor or None, got {type(value).__name__}.")
    xp = backend.get_array_module(output.data, value)
    if value is None:
        if output.data.size != 1:
            raise RuntimeError(f"Specify grad_outputs for output shape {output.shape}.")
        value = xp.ones_like(output.data)
    if value.shape != output.shape:
        raise RuntimeError(f"Expected grad_outputs shape {output.shape}, got {value.shape}.")
    if value.dtype.kind == "c":
        raise RuntimeError("Use real grad_outputs. Complex gradients are unsupported.")
    if create_graph:
        if isinstance(seed, Tensor):
            return seed.to(dtype=output.dtype)
        return Tensor(value, dtype=output.dtype, device=output.device)
    return value.astype(output.dtype, copy=False)


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False):
    """Compute sum_i J_i.T @ grad_outputs[i] for each input without changing .grad.

    J_i is the Jacobian of outputs[i] with respect to the input. With create_graph=True
    the result g is itself a function in the graph, so a loss may contain it. The
    derivative of (g * v).sum() for a constant v is then the Hessian-vector product H @ v.

    Args:
        outputs (Tensor or Parameter or sequence): Differentiable results of any shape.
        inputs (Tensor or Parameter or sequence): Variables to differentiate with respect to.
        grad_outputs (array, Tensor or sequence, optional): One seed per output with
            matching shape and device. None means one for a single-element output.
            Seeds that require a gradient are differentiated too.
        retain_graph (bool, optional): Keep the graph for another pass. Defaults to create_graph.
        create_graph (bool): Request differentiable gradients, also under no_grad().
            Defaults to False, which returns detached tensors.
        allow_unused (bool): Return None for unused inputs. Defaults to False.

    Returns:
        tuple: One gradient tensor of matching shape per input, or None for unused inputs.

    Raises:
        TypeError: For empty inputs or outputs, invalid objects or non-array scalar seeds.
        ValueError: If create_graph=True but retain_graph=False.
        NotImplementedError: If a selected operation has no differentiable backward.
        RuntimeError: For invalid seeds, untracked tensors, complex or released paths
            or unused inputs unless allowed.

    Notes:
        The graph of the gradient refers to the arrays of the forward graph and adds its
        own, so both stay in memory until a backward pass through g releases them or
        g is dropped. Prefer this function to backward(create_graph=True) for penalties:
        it stores no gradient on the weights, which would keep both graphs alive.
        Under AMP pass a scaled loss and call amp.unscale(g) before computing the penalty.
        Do not change requires_grad of a tensor between the forward pass and a pass with
        create_graph=True, because g may omit paths to a tensor that was frozen at that time.

    Example:
        >>> # WGAN-GP: loss + 10 * mean((||dD/dx|| - 1)**2)
        >>> x.requires_grad = True
        >>> score = critic(x)
        >>> g, = autograd.grad(score.sum(), x, create_graph=True)
        >>> length = ops.norm(g.reshape(len(g), -1), axis=1)
        >>> (loss + 10 * ops.mean((length - 1) ** 2)).backward()
    """
    retain_graph = _retain_graph(retain_graph, create_graph)
    outputs = _tensors(outputs, "outputs")
    inputs = _tensors(inputs, "inputs")
    values = (None,) * len(outputs) if grad_outputs is None else _sequence(grad_outputs)
    if len(values) != len(outputs):
        raise RuntimeError(f"Expected {len(outputs)} grad_outputs, got {len(values)}.")
    with _gradient_mode() if create_graph else nullcontext():
        seeds = [_seed(t, v, create_graph) for t, v in zip(outputs, values, strict=True)]
        root, seed = outputs[0], seeds[0]
        if len(outputs) > 1:
            root = _gradient_root(outputs, tuple(enumerate(seeds)), create_graph)
            seed = root if create_graph else root.data
        try:
            gradients = root._backpropagate(seed, inputs=set(inputs), allow_unused=allow_unused,
                                            create_graph=create_graph)
            if create_graph:
                return tuple(gradients.get(t) for t in inputs)
            return tuple(Tensor(gradients[t], dtype=t.dtype, device=t.device) if t in gradients else None
                         for t in inputs)
        finally:
            if not retain_graph:
                root._release_graph()
