import math
from builtins import slice as _index_slice
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import accumulate
from operator import index as _axis_index
from string import ascii_letters

import numpy as np

import lunarlearn.core.backend.backend as backend
from .parameter import Parameter
from .tensor import Tensor, _record_checkpoint_inputs
from .utils import _pack_sample_last, _scatter_sum_dtype, ensure_tensor, normalize_index, unbroadcast, promote_dtype


def _array_module(*operands):
    """Select the module of tensor inputs. Host values follow those tensors."""
    arrays = []
    for operand in operands:
        if isinstance(operand, (Tensor, Parameter)):
            arrays.append(operand.data)
        elif backend.device_of(operand) == "gpu":
            arrays.append(operand)
    return backend.get_array_module(*arrays)


def _operand_device(*operands):
    """Find a device for host inputs even when the first tensor comes last."""
    for operand in operands:
        if isinstance(operand, (Tensor, Parameter)):
            return backend.device_of(operand.data)
        if backend.device_of(operand) == "gpu":
            return "gpu"
    return backend.get_device()


def _tensor_sequence(operands):
    """Wrap host values on the same device without changing type promotion."""
    operands = tuple(operands)
    device = _operand_device(*operands)
    return [ensure_tensor(t, device=device) for t in operands]


def _tracks_grad(*parents):
    """Whether the result of an operation on these tensors will have a backward rule."""
    return backend.is_grad_enabled() and any(p.requires_grad for p in parents)


def _own_argument(value, xp, tracked, dtype=None):
    """Convert an argument array, and copy it if the backward rule will read it again.

    The caller may fill the same mask or index array with the next batch before backward.
    The gradient must still follow the values that the forward pass used. xp.array always
    makes one copy, which includes a change of dtype or device. xp.asarray copies only for
    such a change, which is enough when nothing reads the argument later.
    """
    return xp.array(value, dtype=dtype) if tracked else xp.asarray(value, dtype=dtype)


def _index_tensor(index, source, tracked=False):
    """Return an index as a tensor, and the array of its values that the operation reads.

    A tensor is returned as it is, because its activation hooks must still run. Only its
    values are copied if the backward rule will read them, see _own_argument. Other indices
    keep their integer dtype in a new tensor on the device of the source.

    Args:
        index (Tensor or array-like): Integer indices of any shape.
        source (Tensor): Tensor that the indices select from.
        tracked (bool): Whether the backward rule reads the indices again.

    Returns:
        tuple: The index tensor and its values as a NumPy or CuPy array.
    """
    xp = _array_module(source, index)
    if isinstance(index, (Tensor, Parameter)):
        index = ensure_tensor(index)
        return index, _own_argument(index.data, xp, tracked)
    values = _own_argument(index, xp, tracked)
    return Tensor._from_result(values), values


def _own_sequence(value):
    """Copy a list or array of axes, widths or counts that the backward rule will read again.

    The caller may change such a list between the forward and the backward pass. A copy keeps
    its type, so NumPy and CuPy accept or reject the same arguments as before. Lists can be
    nested, e.g. [[1, 1], [0, 2]] in pad. Numbers, strings and None cannot change.
    """
    if isinstance(value, list):
        items = value.copy()
        for i, item in enumerate(items):
            # A copy of the list still holds the caller's arrays, e.g. the counts [n, 1] with
            # n = np.array(2), and its nested lists.
            if isinstance(item, (list, tuple)) or backend.is_array(item):
                items[i] = _own_sequence(item)
        return items
    if isinstance(value, tuple):
        return tuple(map(_own_sequence, value))
    return value.copy() if backend.is_array(value) else value


def _own_coefficient(value, tracked=False):
    """Return a coefficient that may be a fraction, e.g. the order of a norm, for both passes.

    A NumPy number or an array without axes becomes a Python number. The caller cannot change
    it before backward, NumPy and CuPy accept it alike, and unlike a float64 array it does not
    widen a float32 result. A coefficient with axes, e.g. one alpha for each column, is copied
    if the backward rule will read it again, see _own_argument.
    """
    if isinstance(value, np.generic) or backend.is_array(value) and value.ndim == 0:
        return value.item()
    return _own_sequence(value) if tracked else value


def _strict_index(value):
    """Return an integer of any type as a Python number, as operator.index does, but reject bools.

    True equals 1 in Python, so x.max(True) would silently reduce axis 1 in place of keepdims=True.
    """
    if isinstance(value, bool):
        raise TypeError(f"expected an integer, got {value}")
    return _axis_index(value)


def _check_integers(values, name):
    """Raise TypeError unless a number, a sequence or an array holds only integers.

    NumPy and CuPy cut the fractions of some arguments. The dtype of an array is enough to
    find them, so a CuPy array is not read, which would wait for the GPU, see _integers.
    """
    if backend.is_array(values):
        if values.dtype.kind not in "iu":
            raise TypeError(f"{name} must contain only integers, got an array of dtype {values.dtype}")
        return
    for value in values if np.iterable(values) else (values,):
        try:
            _strict_index(value)
        except TypeError as exc:
            raise TypeError(f"{name} must contain only integers, got {value!r}") from exc


def _integers(values, name):
    """Return axes or shifts as Python numbers that the caller cannot change later.

    The forward and the backward pass then read the same values, and NumPy and CuPy accept the
    same arguments. NumPy, unlike CuPy, takes a tuple of axes but no list or array.

    Args:
        values (int, sequence of int, array or None): Axes or shifts. Arrays hold integers and
            have at most one dimension.
        name (str): Name of the argument for the error message.

    Returns:
        int, tuple of int or None: A number for a number or an array without axes, a tuple for
        a list, a tuple or a one-dimensional array.

    Raises:
        TypeError: If a value is not an integer. True and False are not accepted as 1 and 0.
    """
    if values is None:
        return None
    given = values
    if backend.is_array(values):
        _check_integers(values, name)
        # Reading a CuPy array waits until the GPU finishes the work that is queued before it.
        # Python numbers and NumPy arrays are already on the host, so they cost no such wait.
        values = values.tolist()
    try:
        if isinstance(values, (tuple, list)):
            return tuple(map(_strict_index, values))
        return _strict_index(values)
    except TypeError as exc:
        raise TypeError(f"{name} must contain only integers, got {given!r}") from exc


def _integer(value, name):
    """Return one axis or offset as a Python number, see _integers. None stays None.

    Raises:
        TypeError: If the value is not one integer. A sequence is rejected even if it holds
            a single number, because CuPy alone accepts it in some operations.
    """
    number = _integers(value, name)
    if isinstance(number, tuple):
        raise TypeError(f"{name} must be one integer, got {value!r}")
    return number


def _integer_tuple(values, name):
    """Return counts or axes as a tuple of Python numbers, see _integers.

    One number gives a tuple with one element, and None stays None.
    """
    numbers = _integers(tuple(values) if isinstance(values, range) else values, name)
    return (numbers,) if isinstance(numbers, int) else numbers


def _check_widths(values, name):
    """Raise TypeError unless possibly nested lists or tuples hold only integers, see _check_integers."""
    if isinstance(values, (tuple, list)):
        for value in values:
            _check_widths(value, name)
    elif type(values) is not int:
        _check_integers(values, name)


def _slice_bound(bound):
    """Return the start, stop or step of a slice so that NumPy and CuPy read it alike.

    CuPy cuts fractions, so x[1.7:] would silently mean x[1:] on the GPU. None and Python
    numbers stay as they are. That includes True, which Python lists also accept as 1.

    Raises:
        TypeError: If the bound is neither None nor one integer, e.g. 1.0 or np.True_.
    """
    if bound is None or isinstance(bound, int):
        return bound
    if backend.is_array(bound):
        # Backward slices again. The caller could move a bound that is an array until then.
        return _integer(bound, "slice bound")
    try:
        return _axis_index(bound)
    except TypeError as exc:
        raise TypeError(f"slice bounds must be integers or None, got {bound!r}") from exc


def _slice_index(index, source, tracked=False):
    """Check slice bounds and move NumPy mask and index arrays. Tensor transfers stay explicit."""
    if isinstance(index, (tuple, list)):
        return tuple(_slice_index(item, source, tracked) for item in index)
    if isinstance(index, _index_slice):
        return _index_slice(_slice_bound(index.start), _slice_bound(index.stop), _slice_bound(index.step))
    if isinstance(index, (Tensor, Parameter)):
        _array_module(source, index)
        index = normalize_index(ensure_tensor(index))
    if backend.is_array(index):
        return _own_argument(index, _array_module(source, index), tracked)
    return index


# ============================================================================
# AMP dispatch
# ============================================================================

def dispatch_amp(opname, fn, *args, **kwargs):
    """Run an operation through AMP, which imports Tensor from core.

    Delay loading AMP until the operation runs so core can finish importing.
    """
    from lunarlearn.amp.amp import dispatch_amp as amp_dispatch

    return amp_dispatch(opname, fn, *args, **kwargs)

# ============================================================================
# Graph helpers
# ============================================================================

_activation_hooks_suppressed = ContextVar("activation_hooks_suppressed", default=False)


@contextmanager
def _suppress_activation_hooks(suppress=True):
    """Keep autograd active while a composite operation builds its result.

    False runs the hooks again in this block, for a forward pass repeated during backward.
    """
    token = _activation_hooks_suppressed.set(suppress)
    try:
        yield
    finally:
        _activation_hooks_suppressed.reset(token)


def _parents(tensors):
    """Return the distinct operands of an operation in their original order.

    Autograd adds up gradients in the order in which it visits parents. Floating-point
    addition is not associative, so that order affects the last bits of the result. A set
    would order tensors by memory address, which changes between runs.
    """
    # Reuse the tuple needed by the tensor rules for the two common cases.
    if len(tensors) == 1 or (len(tensors) == 2 and tensors[0] is not tensors[1]):
        return tensors
    return tuple(dict.fromkeys(tensors))

def _record_backward(out, backward, *parents, rules=None):
    """Attach the backward rule or carry external checkpoint inputs forward."""
    out._inherit_grad(*parents)
    if out.requires_grad:
        out._backward = backward
        out._prev = _parents(parents)
        # Array rules accumulate repeated operands themselves. Tensor rules
        # need one entry per occurrence, e.g. both factors in x * x.
        if rules is not None:
            out._tensor_rules = (parents, rules)
    else:
        _record_checkpoint_inputs(out, *parents)

def _record_fusion(out, backward, composite, *parents):
    """Keep the fast array backward and one joint replay rule for all operands."""
    _record_backward(out, backward, *parents)
    if out.requires_grad:
        out._tensor_rules = _composite_rule(composite, *parents)
    return _apply_activation_hooks(out, *parents)


def _composite_rule(fn, *parents):
    """Replay the unfused forward only when a differentiable gradient is requested."""
    from lunarlearn.amp import amp
    from .utils import _backend_settings, _replay_autocast, _replay_backend

    settings = _backend_settings()
    casting = amp.STATE.enabled, amp.STATE.compute_dtype

    def replay(grad, out, needed):
        # The outer pass runs hooks and combines all uses of each input.
        # Stop here even if one of the inputs depends on another.
        with _replay_backend(settings), _replay_autocast(*casting), backend.custom_kernels(False):
            result = fn(*parents)
        contributions = result._backpropagate(grad, stop_at=set(parents), create_graph=True)
        return contributions.items()

    return replay


def _linear_node(x, apply, adjoint, name):
    """Apply L to x. The derivative of L is L, so each reverse pass swaps L and L.T."""
    data = apply(x.data)
    # A reshape, slice or broadcast may return x itself or a read-only view.
    out = Tensor(data, dtype=data.dtype, device=x.device)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad):
        x._accumulate_grad(adjoint(grad))

    _record_backward(out, _backward, x, rules=(
        lambda g, y: _linear_node(g, adjoint, apply, name),
    ))
    return out


def _linear_rule(g, output, forward):
    """Use the existing array backward as L.T without accumulating into parent."""
    # Bind L.T only in create_graph mode. Keep the rule and its parent, never
    # the output itself, as the linear node may survive the original graph.
    parent, = output._prev
    backward, name = output._backward, output.grad_fn

    def adjoint(grad):
        # L.T acts on the seed, even if the original input has since been frozen.
        saved, tracked = parent.grad, parent.requires_grad
        try:
            parent.requires_grad = True
            parent.grad = None
            backward(grad)
            return parent.grad
        finally:
            parent.grad = saved
            parent.requires_grad = tracked

    return _linear_node(g, adjoint, forward, name)


def _apply_activation_hooks(out, *inputs):
    """Pass an operation's output through the activation hooks of its inputs.

    A hook may return a new tensor computed from `out`, e.g. out * 0.7. Autograd then
    needs both steps, inputs -> out -> out * 0.7, so call this helper after setting
    `_backward` and `_prev` of `out`.

    Args:
        out (Tensor): Output of the operation.
        *inputs: Operands of the operation. Each distinct tensor supplies its hooks once.

    Returns:
        Tensor: `out` or the tensor returned by the last hook that replaced it.
    """
    if _activation_hooks_suppressed.get():
        return out
    # Most nodes have no hooks. Only build a distinct list if a hook will run.
    for operand in inputs:
        if isinstance(operand, Tensor) and operand._activation_hooks:
            break
    else:
        return out
    for t in _parents(tuple(operand for operand in inputs if isinstance(operand, Tensor))):
        for hook in t._activation_hooks:
            new_out = hook(out)
            if new_out is not None:
                out = new_out
    return out

# ============================================================================
# Creation operations
# ============================================================================

def _zeros_impl(shape, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.zeros(shape, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "zeros"
    return out

def zeros(shape, dtype=None) -> Tensor:
    """
    Create a Tensor filled with zeros.

    Args:
        shape (tuple): Desired tensor shape.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: New tensor of given shape filled with zeros.
    """
    return dispatch_amp("zeros", _zeros_impl, shape, dtype=dtype)

def _zeros_like_impl(a: Tensor, dtype=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.zeros_like(a.data, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "zeros_like"
    return out

def zeros_like(a: Tensor, dtype=None) -> Tensor:
    """Create a tensor of zeros on the input device.

    Args:
        a (Tensor): Input of any shape.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: A tensor with the shape of a and no gradient history.
    """
    return dispatch_amp("zeros_like", _zeros_like_impl, a, dtype=dtype)

def _ones_impl(shape, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.ones(shape, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "ones"
    return out

def ones(shape, dtype=None) -> Tensor:
    """
    Create a Tensor filled with ones.

    Args:
        shape (tuple): Desired tensor shape.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: New tensor of given shape filled with ones.
    """
    return dispatch_amp("ones", _ones_impl, shape, dtype=dtype)

def _ones_like_impl(a: Tensor, dtype=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.ones_like(a.data, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "ones_like"
    return out

def ones_like(a: Tensor, dtype=None) -> Tensor:
    """Create a tensor of ones on the input device.

    Args:
        a (Tensor): Input of any shape.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: A tensor with the shape of a and no gradient history.
    """
    return dispatch_amp("ones_like", _ones_like_impl, a, dtype=dtype)

def _full_impl(shape, value, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.full(shape, value, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = 'full'
    return out

def full(shape, value, dtype=None) -> Tensor:
    """
    Create a Tensor filled with a specified value.

    Args:
        shape (tuple): Desired tensor shape.
        value (scalar): Constant value to fill the tensor with.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: New tensor of given shape filled with `value`.
    """
    return dispatch_amp("full", _full_impl, shape, value, dtype=dtype)

def _full_like_impl(a: Tensor, value, dtype=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.full_like(a.data, value, dtype=dtype)
    out = Tensor._from_result(data)
    out.is_leaf = False
    out.grad_fn = "full_like"
    return out

def full_like(a: Tensor, value, dtype=None) -> Tensor:
    """
    Create a tensor filled with a scalar and shaped like the input.

    Args:
        a (Tensor): Tensor supplying the shape.
        value (scalar): Constant used to fill the output.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: Filled tensor with the shape of `a` and no gradient history.
    """
    return dispatch_amp("full_like", _full_like_impl, a, value, dtype=dtype)

def _arange_impl(*args, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.arange(*args, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "arange"
    return out

def arange(*args, dtype=None) -> Tensor:
    """
    Create a 1D tensor with values from a range.

    Args:
        *args: Same semantics as Python's range or numpy.arange.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: 1D tensor with evenly spaced values.
    """
    return dispatch_amp("arange", _arange_impl, *args, dtype=dtype)

def _eye_impl(n, m=None, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.eye(N=n, M=m if m is not None else n, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "eye"
    return out

def eye(n, m=None, dtype=None):
    """
    Create a 2D identity matrix (or rectangular eye matrix).

    Args:
        n (int): Number of rows.
        m (int, optional): Number of columns. If None, defaults to n.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: Identity (or eye) tensor.
    """
    return dispatch_amp("eye", _eye_impl, n, m, dtype=dtype)

def _random_normal_impl(shape: tuple, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    data = xp.random.standard_normal(size=shape)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "random_normal"
    return out

def random_normal(shape: tuple, dtype=None) -> Tensor:
    """
    Draw independent samples from the standard normal distribution N(0, 1).

    Args:
        shape (tuple): Output shape. Use () to draw a scalar.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: Samples with the requested shape and dtype.
    """
    return dispatch_amp("random_normal", _random_normal_impl, shape, dtype=dtype)

def _random_uniform_impl(shape: tuple, low: float = -1.0, high: float = 1.0, dtype=None) -> Tensor:
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    dtype = xp.dtype(dtype)
    data = xp.asarray(xp.random.uniform(low, high, size=shape), dtype=dtype)
    if dtype.kind == "f":
        # Rounding float64 samples to a narrower dtype can reach the excluded upper bound.
        upper = xp.asarray(high, dtype=dtype)
        below = xp.nextafter(upper, xp.asarray(low, dtype=dtype))
        data = xp.where(data == upper, below, data)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = True
    out.grad_fn = "random_uniform"
    return out

def random_uniform(shape: tuple, low: float = -1.0, high: float = 1.0, dtype=None) -> Tensor:
    """
    Draw independent samples from the uniform distribution on [low, high).

    Args:
        shape (tuple): Output shape. Use () to draw a scalar.
        low (float, optional): Lower bound. Defaults to -1.0.
        high (float, optional): Upper bound. Defaults to 1.0.
        dtype (dtype, optional): Output dtype. Defaults to the backend dtype.

    Returns:
        Tensor: Samples with the requested shape and dtype.
    """
    return dispatch_amp("random_uniform", _random_uniform_impl, shape, low=low, high=high, dtype=dtype)

# ============================================================================
# Unary operations
# ============================================================================

def unary_op(a: Tensor, op, grad_fn, name):
    """
    General helper for unary operations with autograd support.

    Args:
        a (Tensor): Input tensor.
        op (callable): Forward operation applied to `a.data`. It must not change this
            array in place, because the array may belong to the input tensor.
        grad_fn (callable): Takes the upstream gradient and input data and returns
            the input gradient as an array or a one-element tuple.
        name (str): Name of the operation.

    Returns:
        Tensor: Result tensor with the input dtype and autograd tracking.
    """
    return _unary_op(a, op, grad_fn, name, copy_result=True)

def _unary_op(a, op, grad_fn, name, *, rules=None, promote_integral=False, preserve_dtype=True, copy_result=False):
    """Apply a unary operation, optionally promoting integer and boolean inputs.

    Transcendental functions need a floating dtype for the calculation and result.
    Arithmetic such as negation keeps the input dtype. Set `copy_result` for a callback
    that may return its input or a view of it, e.g. lambda x: x.
    """
    a = ensure_tensor(a)
    dtype = a.dtype
    if promote_integral and dtype.kind in "biu":
        dtype = backend.DTYPE
    # The operation only reads its input, so an array that already has this dtype needs no copy
    data = op(a.data.astype(dtype, copy=False))
    out_dtype = dtype if preserve_dtype else data.dtype
    out = Tensor(data, dtype=out_dtype, device=a.device) if copy_result else Tensor._from_result(data, out_dtype)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        grad_a = grad_fn(grad_out, a.data.astype(dtype, copy=False))
        if isinstance(grad_a, tuple):
            (grad_a,) = grad_a
        a._accumulate_grad(unbroadcast(grad_a, a.shape))

    _record_backward(out, _backward, a, rules=rules)
    return _apply_activation_hooks(out, a)

def _exp_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.exp,
        grad_fn=lambda grad_out, a_data: grad_out * xp.exp(a_data),
        name="exp",
        rules=lambda a: (lambda g, y: g * y,),
        promote_integral=True,
    )

def exp(a: Tensor) -> Tensor:
    """
    Elementwise exponential.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: exp(a), with integer and boolean inputs promoted to the default float dtype.
    """
    return dispatch_amp("exp", _exp_impl, a)

def _log_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.log,
        grad_fn=lambda grad_out, a_data: grad_out / a_data,
        name="log",
        rules=lambda a: (lambda g, y: g / a,),
        promote_integral=True,
    )

def log(a: Tensor) -> Tensor:
    """
    Elementwise natural logarithm.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: log(a), with integer and boolean inputs promoted to the default float dtype.
    """
    return dispatch_amp("log", _log_impl, a)

def _sin_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.sin,
        # d sin(x)/dx = cos(x)
        grad_fn=lambda grad_out, a_data: grad_out * xp.cos(a_data),
        name="sin",
        rules=lambda a: (lambda g, y: g * cos(a),),
        promote_integral=True,
    )

def sin(a: Tensor) -> Tensor:
    """
    Elementwise sine, with the derivative d sin(x)/dx = cos(x).

    Args:
        a (Tensor): Angles in radians, of any shape.

    Returns:
        Tensor: sin(a) with the shape of `a`. Integer and boolean inputs are promoted to the
        default float dtype. Under autocast the result is computed in float32, because
        neighboring float16 numbers above 1024 differ by 1 rad or more.

    Example:
        >>> sin(Tensor([0, 1])).numpy().round(4)
        array([0.    , 0.8415], dtype=float32)
    """
    return dispatch_amp("sin", _sin_impl, a)

def _cos_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.cos,
        # d cos(x)/dx = -sin(x)
        grad_fn=lambda grad_out, a_data: -grad_out * xp.sin(a_data),
        name="cos",
        rules=lambda a: (lambda g, y: -g * sin(a),),
        promote_integral=True,
    )

def cos(a: Tensor) -> Tensor:
    """
    Elementwise cosine, with the derivative d cos(x)/dx = -sin(x).

    Args:
        a (Tensor): Angles in radians, of any shape.

    Returns:
        Tensor: cos(a) with the shape of `a`. Integer and boolean inputs are promoted to the
        default float dtype. Under autocast the result is computed in float32, because
        neighboring float16 numbers above 1024 differ by 1 rad or more.

    Example:
        >>> cos(Tensor([0, 1])).numpy().round(4)
        array([1.    , 0.5403], dtype=float32)
    """
    return dispatch_amp("cos", _cos_impl, a)

def _sqrt_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.sqrt,
        grad_fn=lambda grad_out, a_data: grad_out / (2 * xp.sqrt(a_data)),
        name="sqrt",
        rules=lambda a: (lambda g, y: g / (2 * y),),
        promote_integral=True,
    )

def sqrt(a: Tensor) -> Tensor:
    """
    Elementwise square root.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: sqrt(a), with integer and boolean inputs promoted to the default float dtype.
    """
    return dispatch_amp("sqrt", _sqrt_impl, a)

def _abs_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.abs,
        grad_fn=lambda grad_out, a_data: (grad_out * xp.sign(a_data),),
        name="abs",
        rules=lambda a: (lambda g, y: g * xp.sign(a.data),),
        preserve_dtype=False,
    )

def abs(a: Tensor) -> Tensor:
    """
    Elementwise absolute value.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Absolute value of `a`. For complex inputs the result is the real modulus.
    """
    return dispatch_amp("abs", _abs_impl, a)

def _neg_impl(a: Tensor) -> Tensor:
    return _unary_op(
        a,
        op=lambda x: -x,
        grad_fn=lambda grad_out, a_data: (-grad_out,),
        name="neg",
        rules=lambda a: (lambda g, y: -g,),
    )

def neg(a: Tensor) -> Tensor:
    """
    Elementwise negation.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Negated tensor (-a).
    """
    return dispatch_amp("neg", _neg_impl, a)

def _vector_norm(magnitude, order, axis, eps=0):
    """Reduce element magnitudes over the selected axes, retaining dimensions."""
    xp = np if isinstance(magnitude, np.generic) else backend.get_array_module(magnitude)
    if order == 2:
        return xp.sqrt(xp.sum(magnitude ** 2, axis=axis, keepdims=True) + eps)
    if order == 0:
        return xp.sum(magnitude != 0, axis=axis, keepdims=True, dtype=magnitude.dtype)
    if math.isinf(order):
        reduce = xp.max if order > 0 else xp.min
        return reduce(magnitude, axis=axis, keepdims=True)
    if order < 0:
        nonzero = magnitude != 0
        powers = xp.where(nonzero, xp.where(nonzero, magnitude, 1) ** order, xp.inf)
    else:
        powers = magnitude ** order
    return xp.sum(powers, axis=axis, keepdims=True) ** (1 / order)

def _count_ties(ties, axis, dtype):
    """Count the ties in each slice, in a floating dtype that can divide a gradient of `dtype`."""
    xp = np if isinstance(ties, np.generic) else backend.get_array_module(ties)
    # Dividing by an int64 count would promote the gradient to float64. GPUs compute float64
    # many times slower, and the cast back to the gradient dtype drops the extra digits.
    # float16 cannot store every integer above 2048, so it divides in the master dtype.
    return xp.sum(ties, axis=axis, keepdims=True).astype(_scatter_sum_dtype(dtype))

def _vector_norm_grad(values, magnitude, norm_value, order, axis):
    """Compute the norm derivative with a zero subgradient at zero entries."""
    xp = backend.get_array_module(values)
    if order == 0:
        return xp.zeros_like(values)
    if order == 2:
        return values / xp.where(norm_value == 0, 1, norm_value)

    nonzero = magnitude != 0
    direction = values / xp.where(nonzero, magnitude, 1)
    if math.isinf(order):
        ties = magnitude == norm_value
        return direction * ties / _count_ties(ties, axis, values.dtype)

    # d||x||_p/dx_i = sign(x_i) * (|x_i| / ||x||_p) ** (p - 1).
    valid = nonzero & (norm_value != 0)
    ratio = xp.where(valid, magnitude, 1) / xp.where(valid, norm_value, 1)
    return xp.where(valid, direction * ratio ** (order - 1), 0)

def _norm_impl(a: Tensor, ord=2, axis=None, keepdims=False, eps=1e-8) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    ord = _own_coefficient(ord)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    magnitude = xp.abs(values)
    norm_value = _vector_norm(magnitude, ord, axis, eps)
    data = norm_value if keepdims else xp.squeeze(norm_value, axis=axis)
    out = Tensor._from_result(data)
    out.is_leaf = False
    out.grad_fn = "norm"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        grad = _restore_reduced_axes(grad_out, axis, keepdims)
        a._accumulate_grad(grad * _vector_norm_grad(values, magnitude, norm_value, ord, axis))

    def rule(g, y):
        grad = g.reshape(norm_value.shape)
        if ord == 2:
            r = y.reshape(norm_value.shape)
            return grad * (a / where(norm_value == 0, 1, r))
        if ord in (0, 1, math.inf, -math.inf):
            # The direction is constant between changes of sign or extreme index.
            return grad * _vector_norm_grad(values, magnitude, norm_value, ord, axis)
        raise NotImplementedError(
            f"No differentiable backward for norm with ord={ord}. "
            "Use 0, 1, 2 or +/-inf, or set create_graph=False."
        )

    _record_backward(out, _backward, a, rules=(rule,))
    return _apply_activation_hooks(out, a)

def norm(a: Tensor, ord=2, axis=None, keepdims=False, eps=1e-8) -> Tensor:
    """
    Compute a vector p-norm over the specified axes.

    For p=2, the result is sqrt(sum(abs(a)**2) + eps).

    Args:
        a (Tensor): Input tensor.
        ord (int, float or array without axes, optional): Order of the norm. Default is 2.
        axis (int, sequence of int or 1-D integer array, optional): Axis or axes along which to compute the norm.
        keepdims (bool, optional): Whether to keep reduced dimensions. Default is False.
        eps (float, optional): Constant inside the L2 square root. Default is 1e-8.

    Returns:
        Tensor: Norms with the reduced axes removed or retained at size one.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("norm", _norm_impl, a, ord=ord, axis=axis, keepdims=keepdims, eps=eps)

def _l2_normalize_impl(a: Tensor, axis: int = -1, eps: float = 1e-8) -> Tensor:
    return _normalize_impl(a, axis=axis, epsilon=eps, name="l2_normalize")

def l2_normalize(a: Tensor, axis: int = -1, eps: float = 1e-8) -> Tensor:
    """
    L2-normalize tensor along specified axis.
    Equivalent to: a / (||a||_2 + eps)

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis or axes along which to compute the norm.
        eps (float, optional): Small value to avoid division by zero. Default is 1e-8.

    Returns:
        Tensor: Normalized tensor with the same shape as `a`.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("l2_normalize", _l2_normalize_impl, a, axis=axis, eps=eps)

def _clip_impl(a: Tensor, a_min, a_max) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a, a_min, a_max)
    tracked = _tracks_grad(a)
    a_min, a_max = (
        _own_argument(bound, xp, tracked) if isinstance(bound, list) or backend.is_array(bound) else bound
        for bound in (a_min, a_max)
    )
    # The bounds never change a floating dtype, like Python scalars in PyTorch. NumPy
    # would promote float32 to float64 for a np.float64 or array bound. Integer and
    # boolean inputs move to the default float when a bound has a fractional dtype.
    dtype = a.dtype
    if dtype.kind in "biu" and any(
        bound is not None and xp.asarray(bound).dtype.kind == "f" for bound in (a_min, a_max)
    ):
        dtype = backend.DTYPE
    values = a.data.astype(dtype, copy=False)
    data = xp.clip(values, a_min, a_max).astype(dtype, copy=False)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "clip"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        # Inside the interval clip is the identity. At the bounds we choose zero.
        inside = xp.ones_like(values, dtype=bool)
        if a_min is not None:
            inside = inside & (values > a_min)
        if a_max is not None:
            inside = inside & (values < a_max)
        grad_a = xp.where(inside, grad_out, 0)
        a._accumulate_grad(unbroadcast(grad_a, a.shape))

    def rule(g, y):
        inside = xp.ones_like(values, dtype=bool)
        if a_min is not None:
            inside = inside & (values > a_min)
        if a_max is not None:
            inside = inside & (values < a_max)
        return _sum_to(where(inside, g, 0), a.shape)

    _record_backward(out, _backward, a, rules=(rule,))
    return _apply_activation_hooks(out, a)

def clip(a: Tensor, a_min, a_max) -> Tensor:
    """
    Clip values of a tensor to a specified range.

    Args:
        a (Tensor): Input tensor.
        a_min (scalar, array-like, or None): Lower bound, or None for no lower bound.
        a_max (scalar, array-like, or None): Upper bound, or None for no upper bound.

    Returns:
        Tensor: Values clipped to the bounds, in the dtype of `a`. Integer and boolean
        inputs with a fractional bound give the default float dtype. The input gradient
        passes through strictly inside the interval and is zero at and beyond each bound.
    """
    return dispatch_amp("clip", _clip_impl, a, a_min=a_min, a_max=a_max)

def _error_function(data, scalar_op):
    """Evaluate the error function directly on the input's device."""
    xp = backend.get_array_module(data)
    if xp.__name__ == "cupy":
        from cupyx.scipy import special

        return getattr(special, scalar_op.__name__)(data)

    # NumPy has no erf or erfc. A declared dtype also handles empty arrays.
    return xp.vectorize(scalar_op, otypes=[data.dtype.char])(data)

def _erf_grad(grad_out, data):
    """Apply the derivative of erf, 2/sqrt(pi) * exp(-x^2)."""
    xp = backend.get_array_module(data)
    return grad_out * (2.0 / math.sqrt(math.pi)) * xp.exp(-(data ** 2))

def _erf_impl(a: Tensor) -> Tensor:
    return _unary_op(
        a,
        op=lambda data: _error_function(data, math.erf),
        grad_fn=_erf_grad,
        name="erf",
        rules=lambda a: (lambda g, y: g * (2 / math.sqrt(math.pi)) * exp(-a * a),),
        promote_integral=True,
    )

def erf(a: Tensor) -> Tensor:
    """
    Elementwise Gauss error function.

    Computes:
        erf(a) = 2/sqrt(pi) * ∫_0^a exp(-t^2) dt

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: erf(a), with integer and boolean inputs promoted to the default float dtype.
    """
    return dispatch_amp("erf", _erf_impl, a)

def _erfc_impl(a: Tensor) -> Tensor:
    # Evaluate erfc directly to retain precision where erf(x) rounds to 1.
    return _unary_op(
        a,
        op=lambda data: _error_function(data, math.erfc),
        grad_fn=lambda grad_out, data: -_erf_grad(grad_out, data),
        name="erfc",
        rules=lambda a: (lambda g, y: -g * (2 / math.sqrt(math.pi)) * exp(-a * a),),
        promote_integral=True,
    )

def erfc(a: Tensor) -> Tensor:
    """
    Elementwise complementary error function.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: erfc(a) = 1 - erf(a), with integer and boolean inputs promoted to
        the default float dtype.
    """
    return dispatch_amp("erfc", _erfc_impl, a)

# ============================================================
# Binary elementwise operations
# ============================================================

def elementwise_op(a: Tensor, b: Tensor, op, grad_fn, name):
    """
    General helper for elementwise operations with autograd support.

    Args:
        a (Tensor): First tensor.
        b (Tensor): Second tensor.
        op (callable): Forward operation applied to `a.data` and `b.data`. It must not change
            these arrays in place, because they may belong to the input tensors.
        grad_fn (callable): Function computing gradient wrt input.
        name (str): Name of the operation.

    Returns:
        Tensor: Result tensor with autograd tracking, of the dtype promoted from both operands.
    """
    return _elementwise_op(a, b, op, grad_fn, name, copy_result=True)

def _sum_to(g, shape):
    """Undo broadcasting with differentiable reductions."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g


def _elementwise_op(a, b, op, grad_fn, name, *, rules=None, copy_result=False):
    """Apply a binary operation. Set `copy_result` if it may return an input or a view of one."""
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    dtype = promote_dtype(a.dtype, b.dtype)

    # The operation only reads its inputs, so an array that already has this dtype needs no copy
    data = op(a.data.astype(dtype, copy=False), b.data.astype(dtype, copy=False))
    out = Tensor(data, dtype=dtype, device=a.device) if copy_result else Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if grad_out is None:
            return
        if not (a.requires_grad or b.requires_grad):
            return
        
        grad_out = grad_out.astype(dtype, copy=False)

        grad_a, grad_b = grad_fn(grad_out, a.data, b.data)
        if a.requires_grad:
            a._accumulate_grad(unbroadcast(grad_a, a.shape))

        if b.requires_grad:
            b._accumulate_grad(unbroadcast(grad_b, b.shape))

    _record_backward(out, _backward, a, b, rules=rules)
    return _apply_activation_hooks(out, a, b)

def _add_impl(a: Tensor, b: Tensor) -> Tensor:
    xp = _array_module(a, b)
    return _elementwise_op(
        a, b,
        op=xp.add,
        grad_fn=lambda grad_out, a_data, b_data: (grad_out, 
                                                  grad_out),
        name="add",
        rules=lambda a, b: (lambda g, y: _sum_to(g, a.shape),
                            lambda g, y: _sum_to(g, b.shape)),
    )

def add(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise addition: out = a + b

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Result of a + b, with autograd support.
    """
    return dispatch_amp("add", _add_impl, a, b)

def _subtract_impl(a: Tensor, b: Tensor) -> Tensor:
    xp = _array_module(a, b)
    return _elementwise_op(
        a, b,
        op=xp.subtract,
        grad_fn=lambda grad_out, a_data, b_data: (grad_out, 
                                                  -grad_out),
        name="subtract",
        rules=lambda a, b: (lambda g, y: _sum_to(g, a.shape),
                            lambda g, y: _sum_to(-g, b.shape)),
    )

def subtract(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise subtraction: out = a - b

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Result of a - b, with autograd support.
    """
    return dispatch_amp("subtract", _subtract_impl, a, b)

def _multiply_impl(a: Tensor, b: Tensor) -> Tensor:
    xp = _array_module(a, b)
    return _elementwise_op(
        a, b,
        op=xp.multiply,
        grad_fn=lambda grad_out, a_data, b_data: (grad_out * b_data, 
                                                  grad_out * a_data),
        name="multiply",
        rules=lambda a, b: (lambda g, y: _sum_to(g * b, a.shape),
                            lambda g, y: _sum_to(g * a, b.shape)),
    )

def multiply(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise multiplication: out = a * b

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Result of a * b, with autograd support.
    """
    return dispatch_amp("multiply", _multiply_impl, a, b)

def _divide_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b)
    if a.dtype.kind not in "fc" and b.dtype.kind not in "fc":
        # The quotient of integers is not always an integer, e.g. 1 / 2 = 0.5
        a = a.astype(backend.DTYPE)
    return _elementwise_op(
        a, b,
        op=xp.divide,
        grad_fn=lambda grad_out, a_data, b_data: (grad_out / b_data, 
                                                  -grad_out * a_data / (b_data**2)),
        name="divide",
        rules=lambda a, b: (lambda g, y: _sum_to(g / b, a.shape),
                            lambda g, y: _sum_to(-g * y / b, b.shape)),
    )

def divide(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise division: out = a / b

    Args:
        a (Tensor): Numerator.
        b (Tensor): Denominator.

    Returns:
        Tensor: Result of a / b, with autograd support.
    """
    return dispatch_amp("divide", _divide_impl, a, b)

def _power_grads(grad_out, a_data, b_data, grad_exponent):
    """Gradients of a ** b w.r.t. a and b, with PyTorch's values where a or b is zero."""
    xp = backend.get_array_module(a_data)
    # d(a^b)/da = b * a^(b-1). For b = 0 the power is the constant 1, so the gradient
    # is 0, also at a = 0, where the formula gives 0 * 0^(-1) = nan.
    exponent = xp.where(b_data == 0, 0, b_data - 1)
    grad_a = xp.where(b_data == 0, 0, grad_out * b_data * a_data ** exponent)
    if not grad_exponent:
        # Negative bases are valid for integer powers, but log(a) would be invalid.
        return grad_a, None
    # d(a^b)/db = a^b * log(a). For a = 0 and b > 0 the power stays 0 for nearby b, so
    # the gradient is 0, not 0 * log(0) = nan. At b = 0 it has no derivative; we use 0.
    zero = (a_data == 0) & (b_data >= 0)
    grad_b = xp.where(zero, 0, grad_out * a_data ** b_data * xp.log(xp.where(zero, 1, a_data)))
    return grad_a, grad_b

def _power_rules(a, b):
    def base(g, y):
        # Mask the exponent before raising zero to a negative power.
        zero = b.data == 0
        exponent = where(zero, 0, b - 1)
        return _sum_to(where(zero, 0, g * b * a ** exponent), a.shape)

    def exponent(g, y):
        zero = (a.data == 0) & (b.data >= 0)
        return _sum_to(where(zero, 0, g * y * log(where(zero, 1, a))), b.shape)

    return base, exponent


def _power_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b)
    op = xp.power
    if b.device == "cpu" and b.data.ndim == 0 and not b.requires_grad:
        # NumPy computes a general power like exp(b * log(a)), one costly call per element.
        # a * a and a * a * a equal it up to rounding and need only one or two multiplications
        # in the same dtype. On the GPU, power is one cheap kernel, and reading b there would
        # make Python wait for all queued work.
        exponent = b.data.item()
        if exponent == 2:
            op = lambda base, _: base * base
        elif exponent == 3:
            op = lambda base, _: base * base * base
    return _elementwise_op(
        a, b,
        op=op,
        grad_fn=lambda grad, base, exponent: _power_grads(grad, base, exponent, b.requires_grad),
        name="power",
        rules=_power_rules,
    )

def power(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise power: out = a ** b

    Args:
        a (Tensor): Base.
        b (Tensor): Exponent.

    Returns:
        Tensor: Result of a ** b, with autograd support.

    Notes:
        - Where b == 0 the gradient w.r.t. `a` is 0, as the result is the constant 1.
        - Only a tracked exponent needs the log(a) term. Where a == 0 and b >= 0
          the gradient w.r.t. `b` is 0, as in PyTorch.
    """
    return dispatch_amp("power", _power_impl, a, b)

def _extremum_grads(grad_out, tie, a_loses, b_loses):
    """Route the gradient of maximum or minimum to the selected operand.

    The operand that was not selected gets zero. At a tie the function is not
    differentiable, and like PyTorch each operand gets half of the gradient.
    """
    xp = np if isinstance(grad_out, np.generic) else backend.get_array_module(grad_out)
    shared = xp.where(tie, grad_out / 2, grad_out)
    return xp.where(a_loses, 0, shared), xp.where(b_loses, 0, shared)

def _extremum_rule(g, a, b, loses):
    shared = where(a.data == b.data, g / 2, g)
    return _sum_to(where(loses, 0, shared), a.shape)


def _maximum_impl(a: Tensor, b: Tensor) -> Tensor:
    xp = _array_module(a, b)
    return _elementwise_op(
        a, b,
        op=xp.maximum,
        grad_fn=lambda grad_out, a_data, b_data: _extremum_grads(
            grad_out, a_data == b_data, a_data < b_data, a_data > b_data
        ),
        name="maximum",
        rules=lambda a, b: (lambda g, y: _extremum_rule(g, a, b, a.data < b.data),
                            lambda g, y: _extremum_rule(g, b, a, b.data < a.data)),
    )

def maximum(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise maximum between two tensors.

    Args:
        a (Tensor): First input tensor.
        b (Tensor): Second input tensor.

    Returns:
        Tensor: Elementwise maximum of `a` and `b`.

    Notes:
        - The gradient goes to `a` where a > b and to `b` where b > a.
        - Where a == b each operand receives half of the gradient, as in PyTorch.
    """
    return dispatch_amp("maximum", _maximum_impl, a, b)

def _minimum_impl(a: Tensor, b: Tensor) -> Tensor:
    xp = _array_module(a, b)
    return _elementwise_op(
        a, b,
        op=xp.minimum,
        grad_fn=lambda grad_out, a_data, b_data: _extremum_grads(
            grad_out, a_data == b_data, a_data > b_data, a_data < b_data
        ),
        name="minimum",
        rules=lambda a, b: (lambda g, y: _extremum_rule(g, a, b, a.data > b.data),
                            lambda g, y: _extremum_rule(g, b, a, b.data > a.data)),
    )

def minimum(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise minimum between two tensors.

    Args:
        a (Tensor): First input tensor.
        b (Tensor): Second input tensor.

    Returns:
        Tensor: Elementwise minimum of `a` and `b`.

    Notes:
        - The gradient goes to `a` where a < b and to `b` where b < a.
        - Where a == b each operand receives half of the gradient, as in PyTorch.
    """
    return dispatch_amp("minimum", _minimum_impl, a, b)

def _where_impl(condition: Tensor, a: Tensor, b: Tensor) -> Tensor:
    device = _operand_device(condition, a, b)
    a = ensure_tensor(a, like=b, device=device)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b, condition)
    mask = condition.data if isinstance(condition, (Tensor, Parameter)) else condition
    mask = _own_argument(mask, xp, _tracks_grad(a, b), dtype=bool)
    dtype = promote_dtype(a.dtype, b.dtype)
    data = xp.where(mask, a.data.astype(dtype, copy=False), b.data.astype(dtype, copy=False))
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "where"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not (a.requires_grad or b.requires_grad):
            return
        
        # Sum the selected contributions across axes expanded by broadcasting.
        if a.requires_grad:
            grad_a = xp.where(mask, grad_out, 0)
            a._accumulate_grad(unbroadcast(grad_a, a.shape))

        if b.requires_grad:
            grad_b = xp.where(mask, 0, grad_out)
            b._accumulate_grad(unbroadcast(grad_b, b.shape))

    _record_backward(out, _backward, a, b, rules=(
        lambda g, y: _sum_to(where(mask, g, 0), a.shape),
        lambda g, y: _sum_to(where(mask, 0, g), b.shape),
    ))
    return _apply_activation_hooks(out, a, b)

def where(condition: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """
    Select elements from `a` or `b` depending on a boolean condition.

    Args:
        condition (Tensor): Boolean tensor where True selects from `a` and False from `b`.
        a (Tensor): Tensor to select from when condition is True.
        b (Tensor): Tensor to select from when condition is False.

    Returns:
        Tensor: Selected elements with the broadcast shape of the condition and both
        operands. Each operand receives the sum of its selected gradient contributions
        across broadcast axes.
    """
    return dispatch_amp("where", _where_impl, condition, a, b)

# ============================================================
# Comparison operations
# ============================================================

def _eq_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data == b.data, bool)

def eq(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise equality: out = (a == b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("eq", _eq_impl, a, b)

def _ne_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data != b.data, bool)

def ne(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise inequality: out = (a != b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("ne", _ne_impl, a, b)

def _lt_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data < b.data, bool)

def lt(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise less-than: out = (a < b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("lt", _lt_impl, a, b)

def _le_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data <= b.data, bool)

def le(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise less-equal: out = (a <= b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("le", _le_impl, a, b)

def _gt_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data > b.data, bool)

def gt(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise greater-than: out = (a > b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("gt", _gt_impl, a, b)

def _ge_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    _array_module(a, b)
    return Tensor._from_result(a.data >= b.data, bool)

def ge(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise greater-equal: out = (a >= b)

    Args:
        a (Tensor): First operand.
        b (Tensor): Second operand.

    Returns:
        Tensor: Mask of dtype bool, without a gradient.
    """
    return dispatch_amp("ge", _ge_impl, a, b)

# ============================================================
# Logical operations
# ============================================================

def _logical_and_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b)
    return Tensor._from_result(xp.logical_and(a.data, b.data), bool)

def logical_and(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise logical AND.

    Args:
        a (Tensor): First boolean tensor.
        b (Tensor): Second boolean tensor.

    Returns:
        Tensor: Boolean tensor with result of `a AND b`.

    Notes:
        - No gradients are propagated (non-differentiable).
    """
    return dispatch_amp("logical_and", _logical_and_impl, a, b)

def _logical_or_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b)
    return Tensor._from_result(xp.logical_or(a.data, b.data), bool)

def logical_or(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise logical OR.

    Args:
        a (Tensor): First boolean tensor.
        b (Tensor): Second boolean tensor.

    Returns:
        Tensor: Boolean tensor with result of `a OR b`.

    Notes:
        - No gradients are propagated (non-differentiable).
    """
    return dispatch_amp("logical_or", _logical_or_impl, a, b)

def _logical_xor_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, like=b)
    b = ensure_tensor(b, like=a)
    xp = _array_module(a, b)
    return Tensor._from_result(xp.logical_xor(a.data, b.data), bool)

def logical_xor(a: Tensor, b: Tensor) -> Tensor:
    """
    Elementwise logical XOR (exclusive OR).

    Args:
        a (Tensor): First boolean tensor.
        b (Tensor): Second boolean tensor.

    Returns:
        Tensor: Boolean tensor with result of `a XOR b`.

    Notes:
        - No gradients are propagated (non-differentiable).
    """
    return dispatch_amp("logical_xor", _logical_xor_impl, a, b)

def _logical_not_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    return Tensor._from_result(xp.logical_not(a.data), bool)

def logical_not(a: Tensor) -> Tensor:
    """
    Elementwise logical NOT.

    Args:
        a (Tensor): Input boolean tensor.

    Returns:
        Tensor: Boolean tensor with result of `NOT a`.

    Notes:
        - No gradients are propagated (non-differentiable).
    """
    return dispatch_amp("logical_not", _logical_not_impl, a)

# ============================================================
# Reduction operations
# ============================================================

def _reduction_axis(a, axis, name="axis"):
    """Convert the axes of a reduction to an int, a tuple of ints or None, see _integers.

    softmax, log_softmax and renorm also reduce along these axes, in their sums and norms.

    A scalar has no axes, but PyTorch accepts 0 and -1 as a reduction over its single
    element. NumPy and CuPy accept them only in some reductions, so every reduction
    replaces them with None.
    """
    axis = _integers(axis, name)
    return None if a.ndim == 0 and axis in (0, -1) else axis

def _restore_reduced_axes(data, axis, keepdims):
    """Reinsert explicit reduction axes so a result broadcasts to its input."""
    xp = np if isinstance(data, np.generic) else backend.get_array_module(data)
    if axis is not None and not keepdims:
        return xp.expand_dims(data, axis=axis)
    return data

def _sum_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    # The sum of a mask is its number of True values, so it needs an integer dtype
    dtype = a.dtype if a.dtype.kind in "fc" else xp.int64
    data = xp.sum(a.data, axis=axis, dtype=dtype, keepdims=keepdims)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "sum"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        grad = _restore_reduced_axes(grad_out, axis, keepdims)
        a._accumulate_grad(xp.broadcast_to(grad, a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.sum(v, axis=axis, keepdims=keepdims, dtype=dtype)),
    ))
    return _apply_activation_hooks(out, a)

def sum(a: Tensor, axis=None, keepdims=False) -> Tensor:
    """
    Reduction sum: out = sum(a)

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis/axes to reduce.
        keepdims (bool): Whether to retain reduced dims.

    Returns:
        Tensor: Summed tensor. Bool and integer inputs give int64.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("sum", _sum_impl, a, axis=axis, keepdims=keepdims)

def _cumsum_impl(a: Tensor, axis: int = -1) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    flattened = axis is None
    axis = _reduction_axis(a, axis)
    dtype = xp.int64 if a.dtype.kind in "biu" else a.dtype
    data = xp.cumsum(a.data, axis=axis, dtype=dtype)
    if not flattened:
        # The backend returns a one-element vector for a scalar.
        data = data.reshape(a.shape)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "cumsum"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        # Each input contributes to its own prefix sum and all later ones.
        dim = -1 if axis is None else axis
        grad = xp.atleast_1d(grad_out)
        grad = xp.flip(xp.cumsum(xp.flip(grad, axis=dim), axis=dim), axis=dim)
        a._accumulate_grad(grad.reshape(a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: xp.cumsum(v, axis=axis, dtype=dtype).reshape(shape)),
    ))
    return _apply_activation_hooks(out, a)

def cumsum(a: Tensor, axis: int = -1) -> Tensor:
    """
    Cumulative sum along specified dimension.

    Args:
        a (Tensor): Input tensor.
        axis (int or None, optional): Axis to sum over. None flattens the input.
            Defaults to -1.

    Returns:
        Tensor: Cumulative sums. Bool and integer inputs give int64.

    Raises:
        TypeError: If `axis` is not one integer or None, e.g. a list, a fraction or True.
        ValueError: If `axis` is outside the input rank.
    """
    return dispatch_amp("cumsum", _cumsum_impl, a, axis=axis)

def _divide_mean_grad(grad, count):
    """Divide before broadcasting, keeping counts above 65504 finite in half precision."""
    if grad.dtype == backend.C_DTYPE:
        wide = grad.astype(_scatter_sum_dtype(grad.dtype))
        return (wide / count).astype(grad.dtype)
    return grad / count

def _mean_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    # The mean of a mask is the fraction of True values, so it needs a float dtype
    dtype = a.dtype if a.dtype.kind in "fc" else backend.DTYPE
    data = xp.mean(a.data, axis=axis, keepdims=keepdims)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "mean"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        axes = axis if isinstance(axis, tuple) else (axis,)
        count = a.size if axis is None else math.prod(a.shape[dim] for dim in axes)
        if count == 0:
            a._accumulate_grad(xp.zeros_like(a.data))
            return
        grad = _restore_reduced_axes(grad_out, axis, keepdims)
        a._accumulate_grad(xp.broadcast_to(_divide_mean_grad(grad, count), a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.mean(v, axis=axis, keepdims=keepdims)),
    ))
    return _apply_activation_hooks(out, a)

def mean(a: Tensor, axis=None, keepdims=False) -> Tensor:
    """
    Average each group of n values along the reduced axes: sum(a) / n.
    Each input receives 1/n of the upstream gradient, even when n exceeds
    the largest finite float16 value.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis/axes to reduce.
        keepdims (bool): Whether to retain reduced dims.

    Returns:
        Tensor: The reduced axes are removed or kept with length 1 if
        keepdims=True. Bool and integer inputs give the backend dtype.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("mean", _mean_impl, a, axis=axis, keepdims=keepdims)

def _extreme_reduction(a, axis, keepdims, reduce, name):
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    data = reduce(a.data, axis=axis, keepdims=keepdims)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        extrema = _restore_reduced_axes(data, axis, keepdims)
        grad = _restore_reduced_axes(grad_out, axis, keepdims)
        # A NaN in the slice makes the result NaN. It is the extremum, although NaN == NaN is False.
        tied = (a.data == extrema) | (xp.isnan(a.data) & xp.isnan(extrema))
        # Each of k equal extrema receives 1/k of the gradient for its slice.
        count = _count_ties(tied, axis, grad.dtype)
        # Select inactive zeros explicitly: multiplying an infinite gradient by zero gives NaN.
        shared = (grad / count).astype(grad.dtype, copy=False)
        a._accumulate_grad(xp.where(tied, shared, 0))

    def rule(g, y):
        extrema = _restore_reduced_axes(data, axis, keepdims)
        tied = (a.data == extrema) | (xp.isnan(a.data) & xp.isnan(extrema))
        shared = g.reshape(extrema.shape) / _count_ties(tied, axis, g.dtype)
        return where(tied, shared, 0)

    _record_backward(out, _backward, a, rules=(rule,))
    return _apply_activation_hooks(out, a)

def _max_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    xp = _array_module(a)
    return _extreme_reduction(a, axis, keepdims, xp.max, "max")

def max(a: Tensor, axis=None, keepdims=False):
    """
    Reduction max: out = max(a)

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis/axes to reduce.
        keepdims (bool): Whether to retain reduced dims.

    Returns:
        Tensor: Maximum values, NaN for slices that contain NaN. Tied extrema, or all NaN
            values of such a slice, share the gradient equally.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("max", _max_impl, a, axis=axis, keepdims=keepdims)

def _min_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    xp = _array_module(a)
    return _extreme_reduction(a, axis, keepdims, xp.min, "min")

def min(a: Tensor, axis=None, keepdims=False):
    """
    Reduction min: out = min(a)

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis/axes to reduce.
        keepdims (bool): Whether to retain reduced dims.

    Returns:
        Tensor: Minimum values, NaN for slices that contain NaN. Tied extrema, or all NaN
            values of such a slice, share the gradient equally.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("min", _min_impl, a, axis=axis, keepdims=keepdims)

def _argmax_impl(a: Tensor, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    # CuPy alone would search several axes at once.
    axis = _reduction_axis(a, _integer(axis, "axis"))
    data = xp.argmax(a.data, axis=axis)
    out = Tensor._from_result(data, xp.int64)
    out.is_leaf = False
    out.grad_fn = "argmax"

    return _apply_activation_hooks(out, a)

def argmax(a: Tensor, axis=None) -> Tensor:
    """
    Returns the indices of the maximum values along an axis.

    Args:
        a (Tensor): Input tensor.
        axis (int, optional): Axis along which to find the maximum.
                              If None, returns the index of the global maximum.

    Returns:
        Tensor: Non-differentiable int64 indices.

    Notes:
        - This operation does not support gradients.
        - `requires_grad=False` is always enforced.

    Raises:
        TypeError: If `axis` is not an integer or None, e.g. a list or a tuple of axes.
        ValueError: If `axis` is outside the input rank.
    """
    return dispatch_amp("argmax", _argmax_impl, a, axis=axis)

def _argmin_impl(a: Tensor, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    # CuPy alone would search several axes at once.
    axis = _reduction_axis(a, _integer(axis, "axis"))
    data = xp.argmin(a.data, axis=axis)
    out = Tensor._from_result(data, xp.int64)
    out.is_leaf = False
    out.grad_fn = "argmin"

    return _apply_activation_hooks(out, a)

def argmin(a: Tensor, axis=None) -> Tensor:
    """
    Return the indices of the minimum values.

    Args:
        a (Tensor): Input tensor.
        axis (int or None, optional): Axis to reduce, or None for a flattened input.

    Returns:
        Tensor: Non-differentiable int64 indices.

    Raises:
        TypeError: If `axis` is not an integer or None, e.g. a list or a tuple of axes.
        ValueError: If `axis` is outside the input rank.
    """
    return dispatch_amp("argmin", _argmin_impl, a, axis=axis)

def _var_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    axis = _reduction_axis(a, axis)
    with _suppress_activation_hooks():
        mean_a = mean(a, axis=axis, keepdims=True)   # use autograd mean
        diff = a - mean_a
        sq = diff * diff
        out = mean(sq, axis=axis, keepdims=keepdims)
    out.is_leaf = False
    out.grad_fn = "var"

    return _apply_activation_hooks(out, a)

def var(a: Tensor, axis=None, keepdims=False) -> Tensor:
    """
    Population variance: mean((a - mean(a))**2).

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axes to reduce.
        keepdims (bool): Whether to retain reduced dimensions.

    Returns:
        Tensor: Variance along given axes.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("var", _var_impl, a, axis=axis, keepdims=keepdims)

def _std_impl(a: Tensor, axis=None, keepdims=False, eps=1e-8) -> Tensor:
    a = ensure_tensor(a)
    axis = _reduction_axis(a, axis)
    with _suppress_activation_hooks():
        v = var(a, axis=axis, keepdims=keepdims)
        out = (v + eps) ** 0.5
    out.is_leaf = False
    out.grad_fn = "std"

    return _apply_activation_hooks(out, a)

def std(a: Tensor, axis=None, keepdims=False, eps=1e-8) -> Tensor:
    """
    Standard deviation: sqrt(var(a) + eps), with population variance.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axes to reduce.
        keepdims (bool): Whether to retain reduced dimensions.
        eps (float): Numerical stability.

    Returns:
        Tensor: Standard deviation along given axes.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("std", _std_impl, a, axis=axis, keepdims=keepdims, eps=eps)

def _logsumexp_impl(a: Tensor, axis=None, keepdims=False) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    with _suppress_activation_hooks():
        if a.size:
            max_a = max(a, axis=axis, keepdims=True)
            # A zero shift avoids inf - inf and still lets exp and log propagate NaN.
            finite = Tensor._from_result(xp.isfinite(max_a.data), bool)
            shift = where(finite, max_a, zeros_like(max_a, dtype=a.dtype))
        else:
            # The empty sum gives the required zero shift in the reduced shape.
            shift = Tensor._from_result(xp.sum(a.data, axis=axis, keepdims=True, dtype=a.dtype), a.dtype)

        sum_exp = sum(exp(a - shift), axis=axis, keepdims=True)
        # A zero sum is valid for an empty slice or a slice containing only -inf.
        with np.errstate(divide="ignore"):
            out = shift + log(sum_exp)
        if not keepdims:
            out = squeeze(out, axis=axis)
    out.is_leaf = False
    out.grad_fn = "logsumexp"

    return _apply_activation_hooks(out, a)

def logsumexp(a: Tensor, axis=None, keepdims=False) -> Tensor:
    """
    Compute log(sum(exp(a))) using a finite maximum to stabilize each slice.

    A slice containing NaN returns NaN. Otherwise, a slice containing +inf
    returns +inf, and an empty slice or a slice of only -inf returns -inf.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axes to reduce. None reduces all axes.
        keepdims (bool): Keep reduced axes with size one. Defaults to False.

    Returns:
        Tensor: log-sum-exp values.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("logsumexp", _logsumexp_impl, a, axis=axis, keepdims=keepdims)

# ============================================================
# Matrix operations
# ============================================================

def _swap_last(x):
    """Transpose the matrix axes only, keeping all batch axes in place."""
    return transpose(x, (*range(x.ndim - 2), -1, -2))


def _matmul_rules(a, b):
    def restore_axes(g):
        # A left vector loses its row axis, a right vector its column axis.
        if b.ndim == 1:
            g = g[..., None]
        if a.ndim == 1:
            g = g[..., None, :]
        return g

    def left(g, y):
        shape = (1, *a.shape) if a.ndim == 1 else a.shape
        right_t = b[None, :] if b.ndim == 1 else _swap_last(b)
        return _sum_to(restore_axes(g) @ right_t, shape).reshape(a.shape)

    def right(g, y):
        shape = (*b.shape, 1) if b.ndim == 1 else b.shape
        left_t = a[:, None] if a.ndim == 1 else _swap_last(a)
        return _sum_to(left_t @ restore_axes(g), shape).reshape(b.shape)

    return left, right


def _matmul_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, b))
    b = ensure_tensor(b, device=a.device)
    xp = _array_module(a, b)
    dtype = promote_dtype(a.dtype, b.dtype)
    data = xp.matmul(a.data.astype(dtype, copy=False), b.data.astype(dtype, copy=False))
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "matmul"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not (a.requires_grad or b.requires_grad):
            return
        
        # Restore the row and column axes that matmul drops for vectors.
        left = a.data.astype(dtype, copy=False)
        right = b.data.astype(dtype, copy=False)
        grad = grad_out.astype(dtype, copy=False)
        if b.ndim == 1:
            right = right[:, None]
            grad = grad[..., None]
        if a.ndim == 1:
            left = left[None, :]
            grad = grad[..., None, :]

        # Only the last two axes are matrix axes. A shared batch contributes
        # once per use, so reduce those axes before undoing vector promotion.
        if a.requires_grad:
            grad_a = grad @ right.swapaxes(-1, -2)
            a._accumulate_grad(unbroadcast(grad_a, left.shape).reshape(a.shape))
        if b.requires_grad:
            grad_b = left.swapaxes(-1, -2) @ grad
            b._accumulate_grad(unbroadcast(grad_b, right.shape).reshape(b.shape))

    _record_backward(out, _backward, a, b, rules=_matmul_rules)
    return _apply_activation_hooks(out, a, b)

def matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    Multiply matrices with broadcasting over leading batch axes.

    Args:
        a (Tensor): Left operand of shape (..., M, K) or (K,).
        b (Tensor): Right operand of shape (..., K, N) or (K,).

    Returns:
        Tensor: Shape (..., M, N), omitting M or N for a vector on that side.
        For upstream G, gradients are G @ b.T and a.T @ G per batch,
        summed over broadcast axes.

    Raises:
        ValueError: If the matrix or batch dimensions are incompatible.
    """
    return dispatch_amp("matmul", _matmul_impl, a, b)

def _dot_rules(a, b):
    if a.ndim == 0 or b.ndim == 0:
        return (lambda g, y: _sum_to(g * b, a.shape),
                lambda g, y: _sum_to(g * a, b.shape))

    # With the contracted axis last, dot is a matrix of all pairs of rows.
    right_shape = (*b.shape[:-2], b.shape[-1], b.shape[-2]) if b.ndim > 1 else b.shape
    rows = math.prod(a.shape[:-1])
    cols = math.prod(right_shape[:-1])

    def left(g, y):
        right = _swap_last(b) if b.ndim > 1 else b
        return (g.reshape(rows, cols) @ right.reshape(cols, a.shape[-1])).reshape(a.shape)

    def right(g, y):
        grad = g.reshape(rows, cols).T @ a.reshape(rows, a.shape[-1])
        return _swap_last(grad.reshape(right_shape)) if b.ndim > 1 else grad.reshape(b.shape)

    return left, right


def _dot_impl(a: Tensor, b: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, b))
    b = ensure_tensor(b, device=a.device)
    xp = _array_module(a, b)
    dtype = promote_dtype(a.dtype, b.dtype)
    data = xp.dot(a.data.astype(dtype, copy=False), b.data.astype(dtype, copy=False))
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "dot"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not (a.requires_grad or b.requires_grad):
            return
        
        grad = grad_out.astype(dtype, copy=False)
        if a.ndim == 0 or b.ndim == 0:
            if a.requires_grad:
                a._accumulate_grad(unbroadcast(grad * b.data, a.shape))
            if b.requires_grad:
                b._accumulate_grad(unbroadcast(grad * a.data, b.shape))
            return

        # dot keeps every non-contracted axis from both operands, in order.
        # Flatten those axes into rows, so the forward is left @ right.T.
        axis = -2 if b.ndim > 1 else 0
        right = xp.moveaxis(b.data, axis, -1)
        rows = math.prod(a.shape[:-1])
        cols = math.prod(right.shape[:-1])
        grad = grad.reshape(rows, cols)
        if a.requires_grad:
            grad_a = grad @ right.reshape(cols, a.shape[-1]).astype(dtype, copy=False)
            a._accumulate_grad(grad_a.reshape(a.shape))
        if b.requires_grad:
            grad_b = grad.T @ a.data.reshape(rows, a.shape[-1]).astype(dtype, copy=False)
            b._accumulate_grad(xp.moveaxis(grad_b.reshape(right.shape), -1, axis))

    _record_backward(out, _backward, a, b, rules=_dot_rules)
    return _apply_activation_hooks(out, a, b)

def dot(a: Tensor, b: Tensor) -> Tensor:
    """
    Contract the last axis of a with the second-to-last axis of b.

    Args:
        a (Tensor): Left operand of shape (*A, K) or a scalar.
        b (Tensor): Right operand of shape (*B, K, N), (K,) or a scalar.

    Returns:
        Tensor: Pairwise sums of products over K, with shape (*A, *B, N)
        or (*A,) for a right vector. A scalar operand scales the other tensor.

    Raises:
        ValueError: If the contracted dimensions differ.
    """
    return dispatch_amp("dot", _dot_impl, a, b)

def _flatten_impl(a: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    a = ensure_tensor(a)
    # The caller's array must not change below, and += would write into it.
    start_dim, end_dim = _integer(start_dim, "start_dim"), _integer(end_dim, "end_dim")
    # A scalar has one element and flattens as a one-element vector.
    shape = a.shape or (1,)

    # Handle negative indices
    if start_dim < 0:
        start_dim += len(shape)
    if end_dim < 0:
        end_dim += len(shape)
    
    # Validate dims
    if start_dim > end_dim or start_dim < 0 or end_dim >= len(shape):
        raise ValueError(f"Invalid dimensions: start_dim={start_dim}, end_dim={end_dim} for shape {shape}")
    
    # Compute flattened dim size
    flat_size = 1
    for i in range(start_dim, end_dim + 1):
        flat_size *= shape[i]
    
    # New shape
    new_shape = shape[:start_dim] + (flat_size,) + shape[end_dim + 1:]
    
    # Reshape data
    data = a.data.reshape(new_shape)
    
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "flatten"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        a._accumulate_grad(grad_out.reshape(a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: v.reshape(shape)),
    ))
    return _apply_activation_hooks(out, a)

def flatten(a: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """
    Flatten tensor from start_dim to end_dim (inclusive).
    
    Args:
        a (Tensor): Input tensor.
        start_dim (int or integer array without axes): First dim to flatten (default 0).
        end_dim (int or integer array without axes): Last dim to flatten (default -1, last dim).
    
    Returns:
        Tensor: Flattened tensor. A scalar becomes a tensor of shape (1,).
    
    Raises:
        TypeError: If `start_dim` or `end_dim` is not one integer, e.g. a list, a fraction or True.
        ValueError: If a dim is outside the input rank, or `start_dim` comes after `end_dim`.

    Example:
        x = arange(24).reshape(2, 3, 4)  # (2,3,4)
        y = flatten(x, start_dim=1)  # (2, 12)
    """
    return dispatch_amp("flatten", _flatten_impl, a, start_dim=start_dim, end_dim=end_dim)

def _transpose_impl(a: Tensor, axes=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axes = _integer_tuple(axes, "axes")
    data = xp.transpose(a.data, axes=axes)
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "transpose"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        inverse = None
        if axes is not None:
            inverse = [0] * a.ndim
            for output_axis, input_axis in enumerate(axes):
                inverse[input_axis] = output_axis
            inverse = tuple(inverse)
        a._accumulate_grad(xp.transpose(grad_out, axes=inverse))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.transpose(v, axes=axes)),
    ))
    return _apply_activation_hooks(out, a)

def transpose(a: Tensor, axes=None) -> Tensor:
    """
    Transpose tensor (permute axes).

    Args:
        a (Tensor): Input tensor.
        axes (sequence of int or 1-D integer array, optional): Axes of `a` in their new order.
            Negative axes count from the end. Defaults to None, which reverses the order.

    Returns:
        Tensor: Transposed tensor. Axis i of the result is axis axes[i] of `a`.

    Raises:
        TypeError: If `axes` contains a value that is not an integer, e.g. 1.5 or True.
        ValueError: If an axis is missing, repeated or outside the input rank.
    """
    return dispatch_amp("transpose", _transpose_impl, a, axes=axes)

def _reshape_impl(a: Tensor, new_shape) -> Tensor:
    a = ensure_tensor(a)
    data = a.data.reshape(new_shape)
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "reshape"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        grad_a = _pack_sample_last(grad_out).reshape(a.shape)
        a._accumulate_grad(grad_a)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: v.reshape(shape)),
    ))
    return _apply_activation_hooks(out, a)

def reshape(a: Tensor, new_shape) -> Tensor:
    """
    Reshape tensor.

    Args:
        a (Tensor): Input tensor.
        shape (tuple): New shape.

    Returns:
        Tensor: Reshaped tensor.
    """
    return dispatch_amp("reshape", _reshape_impl, a, new_shape)

def _pad_impl(a: Tensor, pad_width, mode='constant', constant_values=0) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    _check_widths(pad_width, "pad_width")
    pad_width = _own_sequence(pad_width)
    kwargs = {"constant_values": constant_values} if mode == "constant" else {}
    data = xp.pad(a.data, pad_width, mode=mode, **kwargs)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "pad"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        widths = np.broadcast_to(pad_width, (a.ndim, 2))
        if mode == "constant":
            # Only the unpadded interior depends on the input.
            interior = tuple(
                _index_slice(before, before + size)
                for (before, _), size in zip(widths, a.shape, strict=True)
            )
            a._accumulate_grad(grad_out[interior])
            return
        if mode not in ("edge", "reflect", "symmetric", "wrap"):
            raise NotImplementedError(f"pad backward does not support mode={mode!r}")

        # Reverse padding one axis at a time, adding every copy back to its source.
        grad = grad_out
        for axis in reversed(range(a.ndim)):
            before, after = widths[axis]
            if before == after == 0:
                continue
            size = a.shape[axis]
            positions = xp.pad(xp.arange(size), (before, after), mode=mode)
            front = xp.moveaxis(grad, axis, 0)
            # A float16 gradient stays in the master dtype until every axis is summed.
            accumulated = xp.zeros((size, *front.shape[1:]), dtype=_scatter_sum_dtype(grad.dtype))
            xp.add.at(accumulated, positions, front)
            grad = xp.moveaxis(accumulated, 0, axis)
        a._accumulate_grad(grad.astype(grad_out.dtype, copy=False))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.pad(v, pad_width, mode=mode)),
    ))
    return _apply_activation_hooks(out, a)

def pad(a: Tensor, pad_width, mode="constant", constant_values=0) -> Tensor:
    """
    Pads a tensor.

    Args:
        a (Tensor): Input tensor.
        pad_width (int, sequence or NumPy integer array): Values to add before and after each
            axis, as ((before_0, after_0), ...). A pair applies to every axis, and a single int
            pads both sides of every axis equally.
        mode (str, optional): Backend padding mode. Defaults to 'constant'.
        constant_values (scalar or sequence, optional): Fill values for 'constant'
            padding. Defaults to 0.

    Returns:
        Tensor: Tensor enlarged by the padding widths along each axis.

    Raises:
        TypeError: If `pad_width` contains a value that is not an integer, e.g. 1.5 or True.
        NotImplementedError: If gradients are requested for a mode other than
            'constant', 'edge', 'reflect', 'symmetric', or 'wrap'.
    """
    return dispatch_amp("pad", _pad_impl, a, pad_width, mode=mode, constant_values=constant_values)

def _join_rules(tensors, axis, stack=False):
    """Slice the incoming gradient once per operand, including repeated tensors."""
    offset = 0
    rules = []
    for i, t in enumerate(tensors):
        dim = 0 if axis is None else axis % (t.ndim + int(stack))
        size = t.size if axis is None else (1 if stack else t.shape[dim])
        part = i if stack else _index_slice(offset, offset + size)
        index = (_index_slice(None),) * dim + (part,)
        rules.append(lambda g, y, index=index, shape=t.shape: g[index].reshape(shape))
        offset += size
    return rules


def _concatenate_impl(tensors: list[Tensor], axis=0) -> Tensor:
    axis = _integer(axis, "axis")
    tensors = _tensor_sequence(tensors)
    xp = _array_module(*tensors)
    dtype = promote_dtype(*tensors)
    datas = [t.data.astype(dtype, copy=False) for t in tensors]
    data = xp.concatenate(datas, axis=axis)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "concatenate"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not any(t.requires_grad for t in tensors):
            return
        
        if axis is None:
            sizes = (t.size for t in tensors[:-1])
        else:
            sizes = (t.shape[axis] for t in tensors[:-1])
        split_axis = 0 if axis is None else axis
        grads = xp.split(grad_out, list(accumulate(sizes)), axis=split_axis)
        for t, g in zip(tensors, grads, strict=True):
            if t.requires_grad:
                t._accumulate_grad(g.reshape(t.shape))

    _record_backward(out, _backward, *tensors, rules=lambda *ts: _join_rules(ts, axis))
    return _apply_activation_hooks(out, *tensors)

def concatenate(tensors: list[Tensor], axis=0) -> Tensor:
    """
    Concatenates a sequence of tensors along a given axis.

    Args:
        tensors (list[Tensor]): List of tensors to concatenate.
        axis (int or integer array without axes, or None): Axis along which to concatenate, default 0. None
            flattens each input in C order before concatenation.

    Returns:
        Tensor: Concatenated tensor.

    Raises:
        TypeError: If `axis` is not one integer, e.g. a list, a fraction or True.
        ValueError: If `axis` is outside the input rank, or the other dimensions differ.

    Notes:
        - Gradient is propagated by splitting the upstream gradient 
          back into chunks matching each input tensor.
    """
    return dispatch_amp("concatenate", _concatenate_impl, tensors, axis=axis)

def _stack_impl(tensors: list[Tensor], axis=0) -> Tensor:
    if not tensors:
        raise ValueError("ops.stack() requires a non-empty list of tensors.")
    axis = _integer(axis, "axis")

    # Ensure all are Tensor
    tensors = _tensor_sequence(tensors)
    xp = _array_module(*tensors)

    dtype = promote_dtype(*tensors)
    data = xp.stack([t.data for t in tensors], axis=axis)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "stack"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not any(t.requires_grad for t in tensors):
            return
        
        # Taking one slice removes the axis that stack inserted.
        for i, t in enumerate(tensors):
            if t.requires_grad:
                t._accumulate_grad(xp.take(grad_out, i, axis=axis))

    _record_backward(out, _backward, *tensors, rules=lambda *ts: _join_rules(ts, axis, stack=True))

    return _apply_activation_hooks(out, *tensors)

def stack(tensors: list[Tensor], axis=0) -> Tensor:
    """
    Stack a sequence of tensors along a new axis.

    Args:
        tensors (List[Tensor]): Sequence of Tensor objects with identical shapes.
        axis (int or integer array without axes): Axis to insert the new dimension along.

    Returns:
        Tensor: Stacked output tensor with autograd support.

    Raises:
        TypeError: If `axis` is not one integer, e.g. a list, a fraction or True.
        ValueError: If `axis` is outside the output rank, `tensors` is empty or the shapes differ.
    """
    return dispatch_amp("stack", _stack_impl, tensors, axis=axis)

def _split_impl(a: Tensor, sections, axis=0):
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _integer(axis, "axis")
    _check_integers(sections, "sections")
    data_splits = xp.array_split(a.data, sections, axis=axis)
    axis %= a.ndim
    if np.ndim(sections) == 0:
        starts = (0, *accumulate(part.shape[axis] for part in data_splits[:-1]))
    else:
        # Explicit split points allow negative indices and overlapping sections.
        starts = (0, *(_index_slice(i, None).indices(a.shape[axis])[0] for i in sections))

    def make_output(part, start):
        out = Tensor(part, dtype=a.dtype, device=a.device)
        out.is_leaf = False
        out.grad_fn = "split"
        region = (_index_slice(None),) * axis + (_index_slice(start, start + part.shape[axis]),)

        def _backward(grad_out):
            if grad_out is None or not a.requires_grad:
                return
            # Each output routes only its own upstream gradient to the parent.
            grad = xp.zeros_like(a.data)
            grad[region] = grad_out
            a._accumulate_grad(grad)

        _record_backward(out, _backward, a, rules=(
            lambda g, y: _linear_rule(g, y, lambda v: v[region]),
        ))
        return _apply_activation_hooks(out, a)

    return [make_output(part, start) for part, start in zip(data_splits, starts, strict=True)]

def split(a: Tensor, sections, axis=0):
    """
    Split a tensor into multiple sub-tensors along a given axis.

    Args:
        a (Tensor): Input tensor to split.
        sections (int, sequence of int or 1-D NumPy integer array): Number of parts, as even as
            possible, or explicit split indices.
        axis (int or integer array without axes, optional): Axis to split along. Defaults to 0.

    Returns:
        list[Tensor]: Parts of the input along the specified axis.

    Raises:
        TypeError: If `axis` is not one integer, or `sections` contains a value that is not an
            integer, e.g. 2.7 or True.
        IndexError: If `axis` is outside the input rank.
    """
    return dispatch_amp("split", _split_impl, a, sections, axis=axis)

def _squeeze_impl(a: Tensor, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    data = xp.squeeze(a.data, axis=_integers(axis, "axis"))
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "squeeze"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        a._accumulate_grad(grad_out.reshape(a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: v.reshape(shape)),
    ))
    return _apply_activation_hooks(out, a)

def squeeze(a: Tensor, axis=None) -> Tensor:
    """
    Remove single-dimensional entries from the shape of a tensor.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional):
            Selects a subset of dimensions to squeeze.
            If None, all dimensions of size 1 will be removed.

    Returns:
        Tensor: Squeezed tensor.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank,
            or its length is not one.
    """
    return dispatch_amp("squeeze", _squeeze_impl, a, axis=axis)

def _expand_dims_impl(a: Tensor, axis, *, name="expand_dims") -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    data = xp.expand_dims(a.data, axis=_integers(axis, "axis"))
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        # Inserting singleton axes changes shape without changing element order.
        a._accumulate_grad(grad_out.reshape(a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: v.reshape(shape)),
    ))
    return _apply_activation_hooks(out, a)

def unsqueeze(a: Tensor, axis: int) -> Tensor:
    """
    Insert one or more axes of length one into a tensor, like `expand_dims`.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array): Positions of the new axes in the
            output shape. Negative positions count from the end of that shape.

    Returns:
        Tensor: Result with one additional dimension for each requested axis.

    Raises:
        TypeError: If `axis` contains a value that is not an integer, e.g. 1.5 or True.
        ValueError: If an axis is specified more than once.
        IndexError: If an axis is outside the output rank.
    """
    return dispatch_amp("unsqueeze", _expand_dims_impl, a, axis, name="unsqueeze")

def expand_dims(a: Tensor, axis) -> Tensor:
    """
    Insert one or more axes of length one into a tensor.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array): Positions of the new axes in the
            output shape. Negative positions count from the end of that shape.

    Returns:
        Tensor: Result with one additional dimension for each requested axis.

    Raises:
        TypeError: If `axis` contains a value that is not an integer, e.g. 1.5 or True.
        ValueError: If an axis is specified more than once.
        IndexError: If an axis is outside the output rank.
    """
    return dispatch_amp("unsqueeze", _expand_dims_impl, a, axis)

def _slice_impl(a: Tensor, slices) -> Tensor:
    indices = slices if isinstance(slices, (tuple, list)) else (slices,)
    a = ensure_tensor(a, device=_operand_device(a, *indices))
    xp = _array_module(a)
    slices = _slice_index(slices, a, _tracks_grad(a))
    data = a.data[slices]  # forward
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "slice"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        index = slices if isinstance(slices, tuple) else (slices,)
        if all(i is None or i is Ellipsis or isinstance(i, (int, _index_slice)) for i in index):
            # Slices and integers select each element at most once.
            grad_a = xp.zeros_like(a.data)
            grad_a[slices] = grad_out
        else:
            # Index arrays may repeat an element, which then receives every contribution.
            grad_a = xp.zeros_like(a.data, dtype=_scatter_sum_dtype(a.dtype))
            xp.add.at(grad_a, slices, grad_out)
            grad_a = grad_a.astype(a.dtype, copy=False)
        a._accumulate_grad(grad_a)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: v[slices]),
    ))
    return _apply_activation_hooks(out, a)

def slice(a: Tensor, slices) -> Tensor:
    """
    Slice a tensor to extract a subset of elements.

    Args:
        a (Tensor or array-like): Input. Host values follow the device of tensor indices.
        slices (slice, int, array, Tensor or tuple): Basic or advanced indexing specification.
            The start, stop and step of a slice are integers, None or integer arrays without
            axes, whose later changes have no effect on the gradient.

    Returns:
        Tensor: Tensor containing the selected elements.

    Raises:
        TypeError: If a bound of a slice is not an integer, e.g. 1.7, 1.0 or np.True_.
            Python's True and False act as 1 and 0, as in Python lists.
    """
    return dispatch_amp("slice", _slice_impl, a, slices)

def _flip_impl(a: Tensor, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _integers(axis, "axis")
    data = xp.flip(a.data, axis=axis)
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "flip"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        grad_input = xp.flip(grad_out, axis=axis)
        a._accumulate_grad(grad_input)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.flip(v, axis=axis)),
    ))
    return _apply_activation_hooks(out, a)

def flip(a: Tensor, axis=None) -> Tensor:
    """
    Reverse the order of elements along specified axes.

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis or axes to flip.
            Default is all axes.

    Returns:
        Tensor: Tensor with elements reversed along the specified axes.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("flip", _flip_impl, a, axis=axis)

def _roll_impl(a: Tensor, shift, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    shift, axis = _integers(shift, "shift"), _integers(axis, "axis")
    data = xp.roll(a.data, shift, axis=axis)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "roll"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        inverse_shift = tuple(-value for value in shift) if isinstance(shift, tuple) else -shift
        a._accumulate_grad(xp.roll(grad_out, inverse_shift, axis=axis))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.roll(v, shift, axis=axis)),
    ))
    return _apply_activation_hooks(out, a)

def roll(a: Tensor, shift, axis=None) -> Tensor:
    """
    Roll (circularly shift) tensor elements along specified axes.

    Args:
        a (Tensor): Input tensor.
        shift (int, sequence of int or 1-D integer array): Number of positions to shift.
            Positive values shift right.
        axis (int, sequence of int or 1-D integer array, optional): Axis or axes along which
            to roll. The shifts of a repeated axis add up. Default: flattened tensor.

    Returns:
        Tensor: Tensor with the same shape as `a`, with elements rolled along the specified axes.

    Raises:
        TypeError: If a shift or an axis is not an integer.
        ValueError: If an axis is outside the input rank, or the shifts cannot be broadcast to the axes.
    """
    return dispatch_amp("roll", _roll_impl, a, shift, axis=axis)

def _inv_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    data = xp.linalg.inv(a.data)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "inv"
    out_data = out.data

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return

        # d(A^-1) = -A^-1 dA A^-1, independently for each batch item.
        inv_t = out_data.swapaxes(-1, -2)
        a._accumulate_grad(-inv_t @ (grad_out @ inv_t))

    _record_backward(out, _backward, a)
    return _apply_activation_hooks(out, a)

def inv(a: Tensor) -> Tensor:
    """
    Compute the inverse of each square matrix.

    Args:
        a (Tensor): Nonsingular input of shape (..., N, N).

    Returns:
        Tensor: Inverses of shape (..., N, N) satisfying a @ inv(a) = I.

    Raises:
        LinAlgError: If the backend detects a singular or non-square matrix.
    """
    return dispatch_amp("inv", _inv_impl, a)

def _cofactors(matrix, determinant):
    """Return all partial derivatives of det, including at singular matrices."""
    xp = backend.get_array_module(matrix)
    if xp.all(determinant != 0):
        return determinant[..., None, None] * xp.linalg.inv(matrix).swapaxes(-1, -2)

    # The polynomial derivative C_ij = (-1)^(i+j) det(A without row i
    # and column j) remains valid when the inverse does not exist.
    n = matrix.shape[-1]
    result = xp.empty_like(matrix)
    indices = xp.arange(n)
    for i in range(n):
        rows = matrix[..., indices != i, :]
        for j in range(n):
            minor = rows[..., indices != j]
            result[..., i, j] = (-1) ** (i + j) * xp.linalg.det(minor)
    return result

def _det_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    data = xp.linalg.det(a.data)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "det"
    out_data = out.data

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        a._accumulate_grad(grad_out[..., None, None] * _cofactors(a.data, out_data))

    _record_backward(out, _backward, a)
    return _apply_activation_hooks(out, a)

def det(a: Tensor) -> Tensor:
    """
    Compute the determinant of each square matrix.

    Args:
        a (Tensor): Input of shape (..., N, N).

    Returns:
        Tensor: One determinant per matrix, shape (...,). The derivative
        with respect to entry (i, j) is its cofactor, even for singular inputs.

    Raises:
        LinAlgError: If the input matrices are not square.
    """
    return dispatch_amp("det", _det_impl, a)

def _trace_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    if a.ndim != 2:
        raise ValueError(f"trace expects a matrix of shape (m, n), got {a.shape}")
    dtype = a.dtype if a.dtype.kind in "fc" else xp.int64
    data = xp.trace(a.data, dtype=dtype)
    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "trace"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        # Only the main diagonal contributes, even for rectangular matrices.
        a._accumulate_grad(grad_out * xp.eye(*a.shape, dtype=a.dtype))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.trace(v, dtype=dtype)),
    ))
    return _apply_activation_hooks(out, a)

def trace(a: Tensor) -> Tensor:
    """
    Sum the main diagonal of a matrix.

    Args:
        a (Tensor): Input matrix of shape (m, n).

    Returns:
        Tensor: Scalar sum of a[i, i] for 0 <= i < min(m, n).
        Integer and bool inputs accumulate and return int64. Floating-point
        and complex inputs retain their dtype.

    Raises:
        ValueError: If a does not have exactly two dimensions.
    """
    return dispatch_amp("trace", _trace_impl, a)

def _einsum_labels(subscripts, operands):
    """Expand right-aligned ellipses and infer omitted output labels."""
    inputs, arrow, output = subscripts.replace(" ", "").partition("->")
    terms = inputs.split(",")
    widths = [
        t.ndim - len(term.replace("...", ""))
        for term, t in zip(terms, operands, strict=True)
    ]
    # Assign unused labels to broadcast axes, right-aligned like NumPy.
    available = "".join(c for c in ascii_letters if c not in inputs)
    batch = available[:int(np.max(widths))]
    expanded = [
        term.replace("...", batch[len(batch) - width:])
        for term, width in zip(terms, widths, strict=True)
    ]
    if arrow:
        return expanded, output.replace("...", batch)
    single = sorted(c for c in inputs if c in ascii_letters and inputs.count(c) == 1)
    return expanded, batch + "".join(single)

def _einsum_grad(terms, output, datas, grad, i):
    """Contract the upstream gradient with every operand except operand i."""
    xp = backend.get_array_module(datas[i])
    target = terms[i]
    unique = "".join(dict.fromkeys(target))
    shape = tuple(datas[i].shape[target.index(c)] for c in unique)
    labels = [output, *terms[:i], *terms[i + 1:]]
    values = [grad, *datas[:i], *datas[i + 1:]]

    # A label reduced only in this operand is absent from the contraction.
    # Broadcast the derivative along that axis by supplying a vector of ones.
    for c, size in zip(unique, shape, strict=True):
        if not any(c in term for term in labels):
            labels.append(c)
            values.append(xp.ones(size, dtype=grad.dtype))
    result = xp.einsum(",".join(labels) + "->" + unique, *values)
    result = xp.broadcast_to(unbroadcast(result, shape), shape)
    if target == unique:
        return result

    # Repeated labels read a diagonal. Only those entries receive gradients.
    indices = dict(zip(unique, xp.ix_(*(xp.arange(n) for n in shape)), strict=True))
    full = xp.zeros_like(datas[i])
    full[tuple(indices[c] for c in target)] = result
    return full

def _einsum_impl(subscripts: str, *operands: Tensor) -> Tensor:
    operands = _tensor_sequence(operands)
    xp = _array_module(*operands)
    dtype = promote_dtype(*operands)
    datas = [t.data.astype(dtype, copy=False) for t in operands]
    # A single operand without a sum gives a view of it, e.g. the diagonal for 'ii->i'.
    # The constructor copies it.
    data = xp.einsum(subscripts, *datas)
    out = Tensor(data, dtype=dtype, device=operands[0].device)
    out.is_leaf = False
    out.grad_fn = "einsum"

    def _backward(grad_out):
        if grad_out is None:
            return
        
        terms, output = _einsum_labels(subscripts, operands)
        for i, t in enumerate(operands):
            if t.requires_grad:
                t._accumulate_grad(_einsum_grad(terms, output, datas, grad_out, i))

    _record_backward(out, _backward, *operands)
    return _apply_activation_hooks(out, *operands)

def einsum(subscripts: str, *operands: Tensor) -> Tensor:
    """
    Compute a generalized Einstein summation on the provided tensors.

    Args:
        subscripts (str): Subscript string specifying summation, e.g., 'ij,jk->ik'.
        *operands (Tensor): One or more tensors to participate in the summation.

    Returns:
        Tensor: Product summed over omitted labels, with axes in output
        order. For 'ij,jk->ik', y[i,k] = sum_j a[i,j] * b[j,k].

    Raises:
        ValueError: If labels or operand shapes are incompatible.
    """
    return dispatch_amp("einsum", _einsum_impl, subscripts, *operands)

def _svd_left_grad(u, s, vh, grad_u):
    """Differentiate the reduced left singular vectors of a real matrix."""
    xp = backend.get_array_module(u)
    # U.T @ dU is skew-symmetric. Differentiating A @ A.T gives the
    # rotation between columns i and j divided by s_j**2 - s_i**2.
    projection = u.swapaxes(-1, -2) @ grad_u
    skew = projection - projection.swapaxes(-1, -2)
    si, sj = s[..., :, None], s[..., None, :]
    gaps = (sj - si) * (sj + si)
    diagonal = xp.arange(s.shape[-1])
    gaps[..., diagonal, diagonal] = 1  # No rotation of a column into itself.
    grad = u @ ((skew / gaps) * sj) @ vh
    if u.shape[-2] > u.shape[-1]:
        # A tall matrix also allows motion outside the span of U.
        normal = grad_u - u @ projection
        grad += (normal / sj) @ vh
    return grad

def _svd_impl(a: Tensor, full_matrices=False) -> tuple[Tensor, Tensor, Tensor]:
    a = ensure_tensor(a)
    xp = _array_module(a)
    U, S, Vh = xp.linalg.svd(a.data, full_matrices=full_matrices)
    k = S.shape[-1]
    u, vh = U[..., :, :k], Vh[..., :k, :]

    def make_output(data, derivative):
        # The gradient of each output reads all three factors, so the outputs get copies:
        # a change of one output must not affect the gradients of the others.
        out = Tensor(data, dtype=a.dtype, device=a.device)
        out.is_leaf = False
        out.grad_fn = "svd"

        def _backward(grad_out):
            # A retained sibling gradient belongs to its own graph edge.
            if grad_out is not None and a.requires_grad:
                a._accumulate_grad(derivative(grad_out))

        _record_backward(out, _backward, a)
        return _apply_activation_hooks(out, a)

    def grad_u(grad):
        return _svd_left_grad(u, S, vh, grad[..., :, :k])

    def grad_s(grad):
        # Scale the paired columns directly, including for batched inputs.
        return (u * grad[..., None, :]) @ vh

    def grad_vh(grad):
        # V is the left factor of A.T. Transpose its contribution back to A.
        grad_v = grad[..., :k, :].swapaxes(-1, -2)
        grad_at = _svd_left_grad(vh.swapaxes(-1, -2), S, u.swapaxes(-1, -2), grad_v)
        return grad_at.swapaxes(-1, -2)

    return make_output(U, grad_u), make_output(S, grad_s), make_output(Vh, grad_vh)

def svd(a: Tensor, full_matrices=False) -> tuple[Tensor, Tensor, Tensor]:
    """Factor each matrix as U @ diag(S) @ Vh using the first K paired vectors.

    Args:
        a (Tensor): Input of shape (..., M, N), with K = min(M, N).
        full_matrices (bool): Complete the orthogonal bases if True, default False.

    Returns:
        tuple[Tensor, Tensor, Tensor]: U, S and Vh of shapes (..., M, K),
        (..., K) and (..., K, N). Full bases have shapes (..., M, M) and
        (..., N, N). Gradients ignore the arbitrary extra basis vectors.

    Notes:
        Singular-vector derivatives assume distinct singular values and,
        for rectangular matrices, full rank. The real-valued loss should
        be invariant under paired sign changes of the singular vectors.

    Raises:
        LinAlgError: If the backend reports that decomposition failed.
    """
    return dispatch_amp("svd", _svd_impl, a, full_matrices=full_matrices)

# ============================================================
# Tensor transformation/manipulation operations
# ============================================================

def _repeat_impl(a: Tensor, repeats, axis=None) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _integer(axis, "axis")
    _check_integers(repeats, "repeats")
    if _tracks_grad(a):
        repeats = _own_sequence(repeats)  # backward repeats the positions again
    data = xp.repeat(a.data, repeats, axis=axis)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "repeat"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        # Repeat the input positions so every output maps to its source position.
        # C order makes the flattened gradient a view, so the sums below reach grad.
        grad = xp.zeros_like(a.data, order="C", dtype=_scatter_sum_dtype(a.dtype))
        if axis is None or a.ndim == 0:
            target, upstream = grad.reshape(-1), grad_out
        else:
            target = xp.moveaxis(grad, axis, 0)
            upstream = xp.moveaxis(grad_out, axis, 0)
        positions = xp.repeat(xp.arange(target.shape[0]), repeats)
        xp.add.at(target, positions, upstream)
        a._accumulate_grad(grad.astype(a.dtype, copy=False))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.repeat(v, repeats, axis=axis)),
    ))
    return _apply_activation_hooks(out, a)

def repeat(a: Tensor, repeats, axis=None) -> Tensor:
    """
    Repeat elements of a tensor along a specified axis.

    Args:
        a (Tensor): Input tensor.
        repeats (int, sequence of int or 1-D integer array): Repetition counts along the chosen
            axis. An array must be on the device of `a`.
        axis (int or integer array without axes, optional): Axis along which to repeat values.
            If None, tensor is flattened.

    Returns:
        Tensor: Tensor with repeated elements.

    Raises:
        TypeError: If `axis` is not one integer, or `repeats` contains a value that is not an
            integer, e.g. 1.5 or True.
        ValueError: If `axis` is outside the input rank, or `repeats` is negative or does not
            match the length of the axis.
    """
    return dispatch_amp("repeat", _repeat_impl, a, repeats, axis=axis)

def _tile_impl(a: Tensor, reps: tuple) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    reps = _integer_tuple(reps, "reps")
    data = xp.tile(a.data, reps)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "tile"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        rank = data.ndim
        counts = (1,) * (rank - len(reps)) + reps
        shape = (1,) * (rank - a.ndim) + a.shape
        # (r0 * d0, r1 * d1, ...) -> (r0, d0, r1, d1, ...)
        interleaved = tuple(size for pair in zip(counts, shape, strict=True) for size in pair)
        grad = grad_out.reshape(interleaved).sum(axis=tuple(range(0, 2 * rank, 2)))
        a._accumulate_grad(grad.reshape(a.shape))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.tile(v, reps)),
    ))
    return _apply_activation_hooks(out, a)

def tile(a: Tensor, reps: tuple) -> Tensor:
    """
    Repeat a tensor along each axis according to `reps`.

    Args:
        a (Tensor): Input tensor.
        reps (int, sequence of int or integer array): Repetitions per axis. Shorter shapes or
            repetition tuples are left-padded with ones.

    Returns:
        Tensor: Tensor with repeated elements.

    Raises:
        TypeError: If `reps` contains a value that is not an integer, e.g. 1.5 or True.
    """
    return dispatch_amp("tile", _tile_impl, a, reps)

def _tril_impl(a: Tensor, k: int = 0) -> Tensor:
    """
    Lower-triangular part of a matrix.

    Args:
        a (Tensor): Input tensor (2D or batched 2D).
        k (int or integer array without axes): Diagonal offset. 0 is main diagonal, 
                 k > 0 keeps k-th upper diagonals,
                 k < 0 keeps k-th lower diagonals.
    """
    a = ensure_tensor(a)
    xp = _array_module(a)
    k = _integer(k, "k")
    data = xp.tril(a.data, k=k)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "tril"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        # Gradients only pass through the kept elements
        grad_mask = xp.tril(xp.ones_like(a.data), k=k)
        grad_in = grad_out * grad_mask

        a._accumulate_grad(grad_in)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.tril(v, k=k)),
    ))
    return _apply_activation_hooks(out, a)

def tril(a: Tensor, k: int = 0) -> Tensor:
    """
    Extract the lower-triangular part of a matrix (zeroing others).

    Args:
        a (Tensor): Input tensor (2D or batched 2D).
        k (int or integer array without axes, optional): Diagonal offset. Defaults to 0.

    Returns:
        Tensor: Lower-triangular view of the input.

    Raises:
        TypeError: If `k` is not one integer, e.g. a list, a fraction or True.
    """
    return dispatch_amp("tril", _tril_impl, a, k=k)

def _expand_impl(a: Tensor, shape: tuple) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    data = xp.broadcast_to(a.data, shape)
    out = Tensor(data, dtype=a.dtype, device=a.device)
    out.is_leaf = False
    out.grad_fn = "expand"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        grad_out = unbroadcast(grad_out, a.shape)
        a._accumulate_grad(grad_out)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: xp.broadcast_to(v, shape)),
    ))
    return _apply_activation_hooks(out, a)

def expand(a: Tensor, shape: tuple) -> Tensor:
    """
    Broadcast a tensor to a new shape.

    Args:
        a (Tensor): Input tensor.
        shape (tuple of int): Target shape to broadcast to.

    Returns:
        Tensor: Broadcasted tensor.
    """
    return dispatch_amp("expand", _expand_impl, a, shape)

def _normalize_impl(a: Tensor, axis=None, epsilon=1e-8, *, name="normalize") -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    norm_value = _vector_norm(xp.abs(values), 2, axis)
    divisor = norm_value + epsilon
    data = values / divisor
    out = Tensor._from_result(data)
    out.is_leaf = False
    out.grad_fn = name

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        # With r = ||a||_2, differentiate a / (r + eps) using dr/da = a/r.
        direction = values / xp.where(norm_value == 0, 1, norm_value)
        grad = grad_out / divisor
        projection = xp.sum((data.conj() * grad).real, axis=axis, keepdims=True)
        a._accumulate_grad(grad - direction * projection)

    def rule(g, y):
        r = norm(a, ord=2, axis=axis, keepdims=True, eps=0)
        direction = a / where(norm_value == 0, 1, r)
        # Reuse the saved divisor even for a mutable epsilon. Only r varies.
        grad = g / (r - norm_value + divisor)
        return grad - direction * sum(y * grad, axis=axis, keepdims=True)

    _record_backward(out, _backward, a, rules=(rule,))
    return _apply_activation_hooks(out, a)

def normalize(a: Tensor, axis=None, epsilon=1e-8):
    """
    Normalize tensor along specified axis.

    Equivalent to: a / (sqrt(sum(a^2, axis)) + epsilon)

    Args:
        a (Tensor): Input tensor.
        axis (int, sequence of int or 1-D integer array, optional): Axis or axes to normalize across.
        epsilon (float, optional): Constant added to the norm. Defaults to 1e-8.

    Returns:
        Tensor: Normalized tensor with the same shape as `a`.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("normalize", _normalize_impl, a, axis=axis, epsilon=epsilon)

def _normalize_absmax_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    with _suppress_activation_hooks():
        abs_block = abs(a)
        scale = max(abs_block)
        scale = where(scale == 0, Tensor(1, dtype=scale.dtype, device=a.device), scale)
        out = divide(a, scale)
    return _apply_activation_hooks(out, a)

def normalize_absmax(a: Tensor) -> Tensor:
    """
    Scale Tensor to [-1, 1] using absolute maximum.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Normalized tensor.
    """
    return dispatch_amp("normalize_absmax", _normalize_absmax_impl, a)

def _renorm_impl(a: Tensor, p=2.0, dim=0, maxnorm=1.0) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    magnitude = xp.abs(values)
    dim = _reduction_axis(a, dim, "dim")
    p = _own_coefficient(p)
    # Keep the clipping decision precise when the norm rounds to maxnorm in float32.
    norms = _vector_norm(magnitude.astype(xp.float64, copy=False), p, dim)
    maxnorm = xp.asarray(maxnorm, dtype=norms.dtype)
    clipped = norms > maxnorm
    divisor = xp.where(clipped & (norms != 0), norms, 1)
    scale = xp.where(clipped, xp.maximum(maxnorm, 0) / divisor, 1).astype(magnitude.dtype)
    scaled = values * scale
    out = Tensor._from_result(scaled)
    out.is_leaf = False
    out.grad_fn = "renorm"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        # For a clipped vector, differentiate the scale maxnorm / ||a||_p.
        projection = xp.sum((scaled.conj() * grad_out).real, axis=dim, keepdims=True)
        norm_grad = _vector_norm_grad(values, magnitude, norms, p, dim)
        correction = xp.where(clipped, projection / divisor * norm_grad, 0)
        a._accumulate_grad(grad_out * scale - correction)

    _record_backward(out, _backward, a)
    return _apply_activation_hooks(out, a)

def renorm(a: Tensor, p=2.0, dim=0, maxnorm=1.0) -> Tensor:
    """
    Rescale vectors along `dim` whose p-norm exceeds `maxnorm`.
    Each such vector is multiplied by maxnorm / ||a||_p.

    Args:
        a (Tensor): Input tensor.
        p (float or array without axes, optional): The p-norm type (default: 2.0).
        dim (int, sequence of int, 1-D integer array or None, optional): Axis or axes of each
            vector, over which the norm is computed. None takes the whole tensor. Defaults to 0.
        maxnorm (float, optional): Maximum norm. Defaults to 1.0.

    Returns:
        Tensor: Renormalized tensor with the same shape as input.

    Raises:
        TypeError: If `dim` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("renorm", _renorm_impl, a, p=p, dim=dim, maxnorm=maxnorm)

def _sort_impl(a: Tensor, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]:
    a = ensure_tensor(a)
    xp = _array_module(a)
    dim = _integer(dim, "dim")
    data = a.data
    idx = xp.argsort(data, axis=dim)
    if descending:
        idx = xp.flip(idx, axis=dim)
    values = xp.take_along_axis(data, idx, axis=dim)

    values_tensor = Tensor._from_result(values, a.dtype)
    indices_tensor = Tensor._from_result(idx.astype(xp.int64), xp.int64)

    values_tensor.is_leaf = False
    indices_tensor.is_leaf = False
    values_tensor.grad_fn = "sort_values"
    indices_tensor.grad_fn = "sort_indices"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return
        # The sort indices map every output value back to its original position.
        grad = xp.empty_like(a.data)
        xp.put_along_axis(grad, idx, grad_out, axis=dim)
        a._accumulate_grad(grad)

    _record_backward(values_tensor, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.take_along_axis(v, idx, axis=dim)),
    ))
    return _apply_activation_hooks(values_tensor, a), indices_tensor

def sort(a: Tensor, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]:
    """
    Sort tensor along specified dimension.

    Returns sorted values and original indices.

    Args:
        a (Tensor): Input tensor.
        dim (int or integer array without axes, or None): Axis to sort along. Default: -1.
            None sorts the flattened tensor.
        descending (bool): Sort in descending order if True.

    Returns:
        tuple[Tensor, Tensor]: Sorted values and non-differentiable int64 indices.

    Raises:
        TypeError: If `dim` is not one integer, e.g. a list, a fraction or True.
        ValueError: If `dim` is outside the input rank.
    """
    return dispatch_amp("sort", _sort_impl, a, dim=dim, descending=descending)

def _searchsorted_impl(sorted_sequence: Tensor, values: Tensor, side: str = 'left') -> Tensor:
    sorted_sequence = ensure_tensor(sorted_sequence, device=_operand_device(sorted_sequence, values))
    values = ensure_tensor(values, device=sorted_sequence.device)
    xp = _array_module(sorted_sequence, values)
    data_seq = sorted_sequence.data.ravel()
    data_val = values.data
    idx = xp.searchsorted(data_seq, data_val, side=side)
    indices_tensor = Tensor._from_result(idx.astype(xp.int64), xp.int64)

    indices_tensor.is_leaf = False
    indices_tensor.grad_fn = "searchsorted"
    return _apply_activation_hooks(indices_tensor, values)

def searchsorted(sorted_sequence: Tensor, values: Tensor, side: str = "left") -> Tensor:
    """
    Find the indices where *values* would be inserted into *sorted_sequence*
    to maintain sorted order.

    Args:
        sorted_sequence (Tensor): Tensor sorted in ascending order when flattened.
        values (Tensor): Values to search for, of any shape.
        side (str, optional): ``'left'`` (default) returns the first suitable
            index, ``'right'`` returns the index after the last equal element.

    Returns:
        Tensor: Integer tensor of the same shape as *values* containing the
        insertion indices.
    """
    return dispatch_amp("searchsorted", _searchsorted_impl, sorted_sequence, values, side=side)

def _im2col_impl(X: Tensor, kernel_size: tuple, s: int, dilation: int = 1, groups: int = 1,
                 split_groups: int = 1) -> Tensor:
    """Optionally expose adjacent channel groups before the columns enter the graph."""
    from lunarlearn.core.tensor.utils import im2col, col2im
    X = ensure_tensor(X)
    kernel_size, s, dilation = map(_own_sequence, (kernel_size, s, dilation))
    custom = backend.CUSTOM_KERNELS
    data = im2col(X.data, kernel_size, s, dilation, groups)
    column_shape = data.shape
    if split_groups > 1:
        # Only this node owns the fresh buffer. Tensor.reshape would keep a second copy.
        rows, positions = column_shape
        data = data.reshape(split_groups, rows // split_groups, positions)
    out = Tensor._from_result(data, X.dtype)
    out.is_leaf = False
    out.grad_fn = "im2col"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not X.requires_grad:
            return
        
        if split_groups > 1:
            grad_out = grad_out.reshape(column_shape)
        with backend.custom_kernels(custom):
            dX = col2im(grad_out, X.shape, kernel_size, s, dilation, groups)
        X._accumulate_grad(dX)

    def forward(v):
        with backend.custom_kernels(custom):
            columns = im2col(v, kernel_size, s, dilation, groups)
        if split_groups > 1:
            rows, positions = column_shape
            return columns.reshape(split_groups, rows // split_groups, positions)
        return columns

    _record_backward(out, _backward, X, rules=(lambda g, y: _linear_rule(g, y, forward),))
    return _apply_activation_hooks(out, X)

def im2col(X: Tensor, kernel_size: tuple, s: int, dilation: int = 1, groups: int = 1) -> Tensor:
    """
    Extract sliding windows from a 1D, 2D or 3D input.

    Args:
        X (Tensor): Shape (N, C, *spatial).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        Tensor: Shape (C * prod(kernel_size), prod(grid) * N), with batch
        changing fastest. Each entry samples X at grid * s + offset * dilation.

    Raises:
        ValueError: If the input rank or channel grouping is invalid, or
            dilation * (kernel_size - 1) + 1 exceeds the input size on any axis.
    """
    return dispatch_amp("im2col", _im2col_impl, X, kernel_size, s, dilation=dilation, groups=groups)

def _col2im_impl(cols: Tensor, X_shape, kernel_size: tuple, s: int, dilation: int = 1, groups: int = 1) -> Tensor:
    from lunarlearn.core.tensor.utils import im2col, col2im
    cols = ensure_tensor(cols)
    kernel_size, s, dilation = map(_own_sequence, (kernel_size, s, dilation))
    data = col2im(cols.data, X_shape, kernel_size, s, dilation, groups)
    out = Tensor._from_result(data, cols.dtype)
    out.is_leaf = False
    out.grad_fn = "col2im"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not cols.requires_grad:
            return
        
        # Gradient w.r.t. cols comes from im2col of upstream gradient
        dcols = im2col(grad_out, kernel_size, s, dilation, groups)
        cols._accumulate_grad(dcols)

    _record_backward(out, _backward, cols, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: col2im(v, shape, kernel_size, s, dilation, groups)),
    ))
    return _apply_activation_hooks(out, cols)

def col2im(cols: Tensor, X_shape, kernel_size: tuple, s: int, dilation: int = 1, groups: int = 1) -> Tensor:
    """
    Sum overlapping windows using the transpose of im2col.

    Args:
        cols (Tensor): Windows of shape (C * prod(kernel_size), prod(grid) * N).
        X_shape (tuple): Target shape (N, C, *spatial) for 1D, 2D or 3D.
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        Tensor: Shape X_shape, with contributions summed at each sampled position.

    Raises:
        ValueError: If the target rank or channel grouping is invalid, or
            dilation * (kernel_size - 1) + 1 exceeds the target size on any axis.
    """
    return dispatch_amp("col2im", _col2im_impl, cols, X_shape, kernel_size, s, dilation=dilation, groups=groups)

def _im2col_transpose_flat_impl(X: Tensor, kernel_size: tuple, s: int, output_shape: tuple, padding: int = 0, dilation: int = 1, groups: int = 1) -> Tensor:
    from lunarlearn.core.tensor.utils import im2col_transpose
    X = ensure_tensor(X)
    data = im2col_transpose(X.data, kernel_size, s, output_shape, padding, dilation, groups)
    out = Tensor(data, dtype=X.dtype, device=X.device)
    out.is_leaf = False
    out.grad_fn = "im2col_transpose"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not X.requires_grad:
            return
        
        # grad_out shape: (C, prod(spatial)*m)
        m = X.shape[0]
        C = X.shape[1]
        spatial = X.shape[2:]  # (L) or (H,W) or (D,H,W)

        # reshape back to (C, *spatial, m) then transpose to (m, C, *spatial)
        dX = grad_out.reshape(C, *spatial, m)
        perm = (len(spatial) + 1, 0, *range(1, len(spatial) + 1))
        dX = dX.transpose(perm)
        X._accumulate_grad(dX)

    # Flatten the input grid with the batch axis last, independent of the window geometry.
    def forward(v, shape=out.shape):
        xp = backend.get_array_module(v)
        return xp.moveaxis(v, 0, -1).reshape(shape)

    _record_backward(out, _backward, X, rules=(lambda g, y: _linear_rule(g, y, forward),))
    return _apply_activation_hooks(out, X)

def im2col_transpose_flat(X: Tensor, kernel_size: tuple, s: int, output_shape: tuple, padding: int = 0, dilation: int = 1, groups: int = 1) -> Tensor:
    """
    Flatten the input grid for a 1D, 2D or 3D transposed convolution.

    Each grid position contributes one column per sample. The window geometry
    and target shape affect the subsequent scatter only.

    Args:
        X (Tensor): Input of shape (N, C_in, *grid).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        output_shape (tuple): Target shape (N, C_out, *spatial).
        padding (int or tuple): Border removed from each side, default 0.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        Tensor: Shape (C_in, prod(grid) * N), with the sample index varying
        fastest within each grid position.

    Raises:
        ValueError: If the input rank is outside 3–5 or groups is not a
            positive integer dividing C_in.
    """
    return dispatch_amp("im2col_transpose_flat", _im2col_transpose_flat_impl, X, kernel_size, s, output_shape, padding=padding, dilation=dilation, groups=groups)

def _col2im_transpose_gather_impl(cols: Tensor, X_shape: tuple, kernel_size: tuple, s: int, output_shape: tuple, padding: int = 0, dilation: int = 1, groups: int = 1) -> Tensor:
    from lunarlearn.core.tensor.utils import col2im_transpose, _im2col_transpose_grad
    cols = ensure_tensor(cols)
    X_shape, kernel_size, s, padding, dilation = map(_own_sequence, (X_shape, kernel_size, s, padding, dilation))
    data = col2im_transpose(cols.data, X_shape, kernel_size, s, output_shape, padding, dilation, groups)
    out = Tensor._from_result(data, cols.dtype)
    out.is_leaf = False
    out.grad_fn = "col2im_transpose"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not cols.requires_grad:
            return
        
        dcols = _im2col_transpose_grad(
            grad_out, X_shape, kernel_size, s, padding, dilation, groups
        )
        cols._accumulate_grad(dcols)

    _record_backward(out, _backward, cols, rules=(
        lambda g, y: _linear_rule(g, y, lambda v, shape=y.shape: col2im_transpose(
            v, X_shape, kernel_size, s, shape, padding, dilation, groups
        )),
    ))
    return _apply_activation_hooks(out, cols)

def col2im_transpose_gather(cols: Tensor, X_shape: tuple, kernel_size: tuple, s: int, output_shape: tuple, padding: int = 0, dilation: int = 1, groups: int = 1) -> Tensor:
    """
    Scatter weighted windows for a 1D, 2D or 3D transposed convolution.

    Args:
        cols (Tensor): Shape (C_out * prod(kernel_size), prod(grid) * N).
        X_shape (tuple): Input shape (N, C_in, *grid).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        output_shape (tuple): Target shape (N, C_out, *spatial).
        padding (int or tuple): Border removed from each side, default 0.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        Tensor: Shape output_shape. Contributions at grid * s + offset * dilation
        - padding add up. Positions outside the output are discarded.

    Raises:
        ValueError: If the input rank or channel grouping is invalid.
    """
    return dispatch_amp("col2im_transpose_gather", _col2im_transpose_gather_impl, cols, X_shape, kernel_size, s, output_shape, padding=padding, dilation=dilation, groups=groups)


# ============================================================
# Indexing & Selection operations
# ============================================================

def _gather_impl(a: Tensor, dim: int, index: Tensor) -> Tensor:
    dim = _integer(dim, "dim")
    a = ensure_tensor(a, device=_operand_device(a, index))
    index, positions = _index_tensor(index, a, _tracks_grad(a))
    xp = _array_module(a, index)
    data = xp.take_along_axis(a.data, positions, axis=dim)
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "gather"

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        # C order makes the flattened gradient a view, so the sums below reach grad.
        grad = xp.zeros_like(a.data, order="C", dtype=_scatter_sum_dtype(a.dtype))
        if dim is None:
            xp.add.at(grad.reshape(-1), positions, grad_out)
        else:
            axis = dim % a.ndim
            coords = []
            for i, size in enumerate(a.shape):
                if i == axis:
                    coords.append(positions)
                else:
                    # Singleton source axes use coordinate 0 for every broadcast copy.
                    shape = (1,) * i + (size,) + (1,) * (a.ndim - i - 1)
                    coords.append(xp.arange(size).reshape(shape))
            xp.add.at(grad, tuple(coords), grad_out)
        a._accumulate_grad(grad.astype(a.dtype, copy=False))

    _record_backward(out, _backward, a, rules=(
        lambda g, y: _linear_rule(g, y, lambda v: xp.take_along_axis(v, positions, axis=dim)),
    ))
    return _apply_activation_hooks(out, a, index)

def gather(a: Tensor, dim: int, index: Tensor) -> Tensor:
    """
    Gather elements from a tensor along an axis using index tensor.

    Args:
        a (Tensor): Source tensor.
        dim (int or integer array without axes, or None): Axis along which to gather. None flattens the source
            and takes a one-dimensional index.
        index (Tensor): Integer indices with the same rank as the source.
            Dimensions outside `dim` must broadcast with the source.

    Returns:
        Tensor: Gathered values with the index length along `dim` and broadcast
        sizes elsewhere.

    Raises:
        TypeError: If `dim` is not one integer, e.g. a list, a fraction or True.
        ValueError: If `dim` is outside the input rank, or the ranks differ.
        IndexError: If `index` does not hold integers.
    """
    return dispatch_amp("gather", _gather_impl, a, dim, index)

def _scatter_impl(a: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor:
    dim = _integer(dim, "dim")
    a = ensure_tensor(a, device=_operand_device(a, index, src))
    src = ensure_tensor(src, device=a.device)
    # Only the gradient of src reads the indices again.
    index, positions = _index_tensor(index, a, _tracks_grad(src))
    xp = _array_module(a, index, src)

    destination_shape = (a.size,) if dim is None else a.shape
    ndim = len(destination_shape)
    axis = 0 if dim is None else dim
    if not -ndim <= axis < ndim:
        raise IndexError(f"scatter axis {axis} is out of bounds for a tensor of rank {ndim}.")
    axis %= ndim
    if index.dtype.kind not in "iu":
        raise IndexError(f"scatter requires integer indices, got {index.dtype}.")
    if index.ndim != ndim:
        raise ValueError(f"scatter requires index rank {ndim}, got {index.ndim}.")

    coords = []
    for i, size in enumerate(destination_shape):
        if i == axis:
            coords.append(positions)
        else:
            shape = (1,) * i + (size,) + (1,) * (ndim - i - 1)
            coords.append(xp.arange(size).reshape(shape))
    coords = tuple(coords)
    write_shape = np.broadcast_shapes(*(coord.shape for coord in coords))
    writes = xp.arange(math.prod(write_shape), dtype=xp.int64).reshape(write_shape)

    # The largest C-order write number wins, even when GPU writes run in parallel.
    winners = xp.full(a.shape, -1, dtype=xp.int64).reshape(destination_shape)
    xp.maximum.at(winners, coords, writes)
    written = winners >= 0

    values = xp.empty(write_shape, dtype=a.dtype)
    values[...] = src.data
    data = a.data.copy()
    data.reshape(destination_shape)[written] = values.ravel()[winners[written]]
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "scatter"

    def _backward(grad_out):
        if grad_out is None:
            return

        # An overwritten element no longer depends on the base tensor.
        if a.requires_grad:
            a._accumulate_grad(xp.where(written.reshape(a.shape), 0, grad_out))

        if src.requires_grad:
            won = winners[coords] == writes
            upstream = grad_out.reshape(destination_shape)[coords]
            # Mask losing writes before summing gradients from broadcast copies.
            grad_src = xp.where(won, upstream, 0)
            grad_shape = (1,) * (src.ndim - grad_src.ndim) + grad_src.shape
            src._accumulate_grad(unbroadcast(grad_src.reshape(grad_shape), src.shape))

    _record_backward(out, _backward, a, src)
    return _apply_activation_hooks(out, a, index, src)

def scatter(a: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor:
    """
    Scatter elements from a source tensor into a new tensor according to indices.

    For repeated destinations, the last write in C order wins after broadcasting.
    Only the winning writes receive source gradients.

    Args:
        a (Tensor): Base tensor to scatter into.
        dim (int or integer array without axes, or None): Axis along which to scatter. None indexes the base
            in flattened C order.
        index (Tensor): Integer coordinates with the same rank as the base,
            or a vector when `dim` is None. Other axes broadcast with the base.
        src (Tensor): Source values broadcastable to the resulting write shape.

    Returns:
        Tensor: A tensor with the shape and dtype of `a` and source values at
        the indexed positions.

    Raises:
        TypeError: If `dim` is not one integer, e.g. a list, a fraction or True.
        IndexError: If `dim` is outside the rank of `a`, or `index` does not hold integers.
        ValueError: If the rank of `index` is wrong.
    """
    return dispatch_amp("scatter", _scatter_impl, a, dim, index, src)

# ============================================================================
# Activations & Loss operations
# ============================================================================

def _tanh_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=xp.tanh,
        grad_fn=lambda grad_out, a_data: grad_out * (1 - xp.tanh(a_data) ** 2),
        name="tanh",
        rules=lambda a: (lambda g, y: g * (1 - y * y),),
        promote_integral=True,
    )

def tanh(a: Tensor) -> Tensor:
    """
    Elementwise hyperbolic tangent.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: tanh(a), with integer and boolean inputs promoted to the default float dtype.
    """
    return dispatch_amp("tanh", _tanh_impl, a)

def _relu_impl(a: Tensor) -> Tensor:
    xp = _array_module(a)
    return _unary_op(
        a,
        op=lambda data: xp.maximum(data, 0),
        grad_fn=lambda grad_out, data: xp.where(data > 0, grad_out, 0),
        name="relu",
        rules=lambda a: (lambda g, y: where(a.data > 0, g, 0),),
    )

def relu(a: Tensor) -> Tensor:
    """
    Rectified Linear Unit (ReLU) activation function.
    Applies the element-wise function: ReLU(x) = max(0, x)

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Output with the shape of `a`. The input gradient is zero at and below zero.
    """
    return dispatch_amp("relu", _relu_impl, a)

def _elu_impl(a: Tensor, alpha: float = 1.0) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    alpha = _own_coefficient(alpha, _tracks_grad(a))
    # Limit the exponential to the nonpositive branch even when where evaluates both.
    return _unary_op(
        a,
        op=lambda data: xp.where(data > 0, data, alpha * xp.expm1(xp.minimum(data, 0))),
        grad_fn=lambda grad_out, data: grad_out * xp.where(
            data > 0, 1, alpha * xp.exp(xp.minimum(data, 0))
        ),
        name="elu",
        # An array alpha may broadcast the input, so its gradient sums the added axes.
        rules=lambda a: (lambda g, y: _sum_to(
            g * where(a.data > 0, 1, exp(where(a.data > 0, 0, a)) * alpha), a.shape),),
        promote_integral=True,
    )

def elu(a: Tensor, alpha: float = 1.0) -> Tensor:
    """
    Apply the exponential linear unit elementwise.

    ELU(x) = x for x > 0 and alpha * (exp(x) - 1) otherwise.

    Args:
        a (Tensor): Input tensor.
        alpha (float or array, optional): Scale of the nonpositive branch, or an array that
            broadcasts with `a` on its device, e.g. one scale for each column. Defaults to 1.0.

    Returns:
        Tensor: Output with the shape of `a`. The derivative at zero is alpha.
    """
    return dispatch_amp("elu", _elu_impl, a, alpha=alpha)

def stop_gradient(a: Tensor) -> Tensor:
    """
    Copy a tensor's values and detach them from autograd.

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Detached copy with the shape and dtype of `a`.
    """
    return ensure_tensor(a).detach()

def _sigmoid_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    nonnegative = values.real >= 0
    if values.dtype.kind == "c":
        # Choose the sign by the real part while preserving the complex phase.
        z = xp.exp(xp.where(nonnegative, -values, values))
    else:
        z = xp.exp(-xp.abs(values))
    denominator = 1 + z
    sig = xp.where(nonnegative, 1, z) / denominator
    out = Tensor._from_result(sig, values.dtype)
    out.is_leaf = False
    out.grad_fn = "sigmoid"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        # Computing 1 - sig loses the positive-tail derivative when sig rounds to 1.
        grad_input = grad_out * (z / denominator**2)
        a._accumulate_grad(grad_input)

    _record_backward(out, _backward, a, rules=(lambda g, y: g * y * sigmoid(-a),))
    return _apply_activation_hooks(out, a)

def sigmoid(a: Tensor) -> Tensor:
    """
    Sigmoid activation function.
    Applies the element-wise function sigmoid(x) = 1 / (1 + exp(-x)).
    For real inputs, the derivative uses z / (1 + z)**2 with z = exp(-abs(x)).

    Args:
        a (Tensor): Input tensor.

    Returns:
        Tensor: Output with the shape of `a`. Real outputs lie in [0, 1] at
        floating-point precision. Integer and boolean inputs are promoted to
        the default float dtype.
    """
    return dispatch_amp("sigmoid", _sigmoid_impl, a)

def _softmax_impl(a: Tensor, axis=-1) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    shifted = values - xp.max(values, axis=axis, keepdims=True)
    exp_x = xp.exp(shifted)
    data = exp_x / xp.sum(exp_x, axis=axis, keepdims=True)
    out = Tensor._from_result(data, values.dtype)
    out.is_leaf = False
    out.grad_fn = "softmax"
    out_data = out.data

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        # Jacobian-vector product trick
        grad_input = out_data * (grad_out - xp.sum(grad_out * out_data, axis=axis, keepdims=True))
        a._accumulate_grad(grad_input)

    _record_backward(out, _backward, a, rules=(
        lambda g, y: y * (g - sum(g * y, axis=axis, keepdims=True)),
    ))
    return _apply_activation_hooks(out, a)

def softmax(a: Tensor, axis=-1) -> Tensor:
    """
    Softmax activation function.
    Applies the function along a specified axis to convert logits into probabilities:

        softmax(x_i) = exp(x_i) / sum_j exp(x_j)

    Args:
        a (Tensor): Input tensor (logits).
        axis (int, sequence of int, 1-D integer array or None): Axis or axes along which to
            apply softmax. None normalizes over all elements (default: -1).

    Returns:
        Tensor: Probability tensor of the same shape as `a`, where values along `axis` sum to 1.
        Integer and boolean inputs are promoted to the default float dtype.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("softmax", _softmax_impl, a, axis=axis)

def _log_softmax_impl(a: Tensor, axis=-1, epsilon=1e-15) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    axis = _reduction_axis(a, axis)
    epsilon = _own_coefficient(epsilon, _tracks_grad(a))
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    peak = xp.max(values, axis=axis, keepdims=True)
    shifted = values - peak
    log_sum_exp = xp.log(xp.sum(xp.exp(shifted) + epsilon, axis=axis, keepdims=True))
    data = shifted - log_sum_exp
    out = Tensor._from_result(data, values.dtype)
    out.is_leaf = False
    out.grad_fn = "log_softmax"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        grad_input = grad_out - xp.exp(data) * xp.sum(grad_out, axis=axis, keepdims=True)
        if epsilon:
            # Each shifted logit is x_i - max(x). The shared peak receives the
            # negative sum of their gradients, split across equal maxima.
            ties = values == peak
            peak_grad = xp.sum(grad_input, axis=axis, keepdims=True)
            grad_input = grad_input - ties * (peak_grad / _count_ties(ties, axis, peak_grad.dtype))
        a._accumulate_grad(grad_input)

    def rule(g, y):
        result = g - exp(y) * sum(g, axis=axis, keepdims=True)
        if epsilon:
            # The maximum has a constant local mask, but its contribution
            # depends on both y and g when the probabilities sum to less than one.
            ties = values == peak
            shared = sum(result, axis=axis, keepdims=True) / _count_ties(ties, axis, result.dtype)
            result = result - shared * ties
        return result

    _record_backward(out, _backward, a, rules=(rule,))
    return _apply_activation_hooks(out, a)

def log_softmax(a: Tensor, axis=-1, epsilon=1e-15) -> Tensor:
    """
    Log-Softmax activation function.
    Computes (x_i - m) - log(sum_j(exp(x_j - m) + epsilon)), where m is the
    maximum along the specified axis.

    Args:
        a (Tensor): Input tensor (logits).
        axis (int, sequence of int, 1-D integer array or None): Axis or axes along which to
            apply log-softmax. None normalizes over all elements (default: -1).
        epsilon (float or array with one element, optional): Offset added to each shifted
            exponential. Defaults to 1e-15. Use 0 for exact log-softmax. Later changes of
            the array have no effect on the gradient.

    Returns:
        Tensor: Log scores with the same shape as `a`. Integer and boolean inputs
        are promoted to the default float dtype.

    Raises:
        TypeError: If `axis` contains a value that is not an integer.
        ValueError: If an axis is repeated or outside the input rank.
    """
    return dispatch_amp("log_softmax", _log_softmax_impl, a, axis=axis, epsilon=epsilon)

def _log_sigmoid_impl(a: Tensor) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    values = a.data.astype(backend.DTYPE) if a.dtype.kind in "biu" else a.data
    data = -xp.logaddexp(0, -values)
    out = Tensor._from_result(data, values.dtype)
    out.is_leaf = False
    out.grad_fn = "log_sigmoid"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not a.requires_grad:
            return
        
        # d log(sigmoid(x))/dx = sigmoid(-x) = exp(-softplus(x)).
        grad_input = xp.exp(-xp.logaddexp(0, a.data)) * grad_out
        a._accumulate_grad(grad_input)

    _record_backward(out, _backward, a, rules=(lambda g, y: g * sigmoid(-a),))
    return _apply_activation_hooks(out, a)

def log_sigmoid(a: Tensor) -> Tensor:
    """
    Compute log(sigmoid(x)) = -log(1 + exp(-x)) elementwise.

    Args:
        a (Tensor): Input logits.

    Returns:
        Tensor: Log-probabilities with the shape of `a`. Integer and boolean inputs
        are promoted to the default float dtype.
    """
    return dispatch_amp("log_sigmoid", _log_sigmoid_impl, a)

def _mean_absolute_error_impl(a: Tensor, target: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        loss = abs(a - target)
        out = mean(loss)
    out.grad_fn = "mean_absolute_error"
    return _apply_activation_hooks(out, a, target)

def mean_absolute_error(a: Tensor, target: Tensor) -> Tensor:
    """
    Compute the mean of abs(a - target) over all broadcast elements.

    Args:
        a (Tensor): Predictions.
        target (Tensor): Targets, broadcastable with the predictions.

    Returns:
        Tensor: Scalar mean absolute error.
    """
    return dispatch_amp("mean_absolute_error", _mean_absolute_error_impl, a, target)

def _mean_squared_error_impl(a: Tensor, target: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        diff = a - target
        out = mean(diff * diff)
    out.grad_fn = "mean_squared_error"
    return _apply_activation_hooks(out, a, target)

def mean_squared_error(a: Tensor, target: Tensor) -> Tensor:
    """
    Compute the mean of (a - target)**2 over all broadcast elements.

    Args:
        a (Tensor): Predictions.
        target (Tensor): Targets, broadcastable with the predictions.

    Returns:
        Tensor: Scalar mean squared error.
    """
    return dispatch_amp("mean_squared_error", _mean_squared_error_impl, a, target)

def _nll_loss_impl(log_probs: Tensor, target: Tensor, ignore_index=None, label_smoothing=0.0) -> Tensor:
    ignore_index = _integer(ignore_index, "ignore_index")
    log_probs = ensure_tensor(log_probs, device=_operand_device(log_probs, target))
    target, classes = _index_tensor(target, log_probs, _tracks_grad(log_probs))
    xp = _array_module(log_probs, target)
    if log_probs.ndim < 2:
        raise ValueError(
            f"log_probs must have shape (N, C, ...), got {log_probs.shape} "
            f"with target shape {target.shape}"
        )
    # Broadcasting would average over more positions than target has labels.
    expected_shape = log_probs.shape[:1] + log_probs.shape[2:]
    if target.shape != expected_shape:
        raise ValueError(
            f"target must have shape {expected_shape} for log_probs of shape "
            f"{log_probs.shape}, got {target.shape}"
        )
    class_count = log_probs.shape[1]
    if target.size:
        labels = classes.ravel()
        invalid = (labels < 0) | (labels >= class_count)
        if ignore_index is not None:
            invalid &= labels != ignore_index
        # argmax selects the first invalid label, or a valid label if all are valid.
        # Gather it before the single device-to-host scalar read.
        label = labels[invalid.argmax()].item()
        if label != ignore_index and (label < 0 or label >= class_count):
            raise ValueError(f"target class indices must be in [0, {class_count}), got {label}")
    values = log_probs.data
    if log_probs.dtype.kind in "biu":
        values = values.astype(backend.DTYPE)
    # (N, ...) -> (N, 1, ...) so each batch/spatial position selects one class.
    indices = xp.expand_dims(classes, axis=1)
    if ignore_index is not None:
        kept = indices != ignore_index
        # Label 0 stands in for an ignored one, e.g. -100, which is not an index. Its value is
        # masked below. The product keeps the dtype of the labels.
        indices = indices * kept
    data = -xp.take_along_axis(values, indices, axis=1)
    if label_smoothing:
        # -sum_c q_c log p_c for the smoothed target q_c = (1 - alpha) [c = y] + alpha / C
        uniform = values.mean(axis=1, keepdims=True)
        data = (1 - label_smoothing) * data - label_smoothing * uniform
    if ignore_index is None:
        # No mask or explicit denominator is needed by the unmasked backward.
        kept = count = None
        loss = data.mean()
    else:
        # float16 cannot count above 65504, so sum and count in the master dtype under AMP.
        sum_dtype = _scatter_sum_dtype(values.dtype)
        count = kept.sum(dtype=sum_dtype)
        with np.errstate(invalid="ignore"):  # 0 / 0 = NaN if every position is ignored
            loss = xp.where(kept, data, 0).sum(dtype=sum_dtype) / count
    out = Tensor._from_result(loss, values.dtype)
    out.is_leaf = False
    out.grad_fn = "nll_loss"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not log_probs.requires_grad:
            return
        
        grad = xp.zeros_like(log_probs.data)
        target_grad = -grad_out
        if label_smoothing:
            target_grad = (1 - label_smoothing) * target_grad
        xp.put_along_axis(grad, indices, target_grad, axis=1)
        if label_smoothing:
            grad -= label_smoothing / class_count * grad_out
        if ignore_index is None:
            grad = _divide_mean_grad(grad, classes.size)
        else:
            # The maximum avoids 0 / 0, so the gradient is 0 if every position is ignored.
            grad = grad * kept / xp.maximum(count, 1)
        log_probs._accumulate_grad(grad)

    def rule(g, y):
        # NLL is linear in log probabilities. A unit seed gives the constant
        # weights, including smoothing, ignored positions and the reduction.
        (_, weights), = y._parent_grads(xp.ones_like(y.data))
        return g * weights

    _record_backward(out, _backward, log_probs, rules=(rule,))
    return _apply_activation_hooks(out, log_probs, target)

def nll_loss(log_probs: Tensor, target: Tensor, ignore_index: int | None = None) -> Tensor:
    """
    Negative Log-Likelihood (NLL) loss.
    Average the negated log-probability of the target class at each batch and
    spatial position. With m the set of positions whose label is not `ignore_index`,

        L = -1/|m| * sum_{i in m} log_probs_i[target_i].

    Args:
        log_probs (Tensor): Log-probabilities from a log-softmax layer of shape (N, C, ...).
        target (Tensor): Integer class indices in [0, C) of shape (N, ...).
        ignore_index (int, optional): Label of positions that are left out of the average and
            get no gradient, e.g. the padding of shorter sequences. Any integer is allowed,
            also a negative one or a class in [0, C). Defaults to None, which keeps every
            position. (The default of PyTorch is -100.)

    Returns:
        Tensor: Scalar tensor representing the mean negative log-likelihood loss. If every
        position is ignored, the loss is NaN and the gradient is 0, as in PyTorch.
        Otherwise each selected entry receives -1/|m| of the upstream gradient.
        For float16 the divisor is evaluated in the master dtype.

    Raises:
        TypeError: If `ignore_index` is not an integer.
        ValueError: If `log_probs` has fewer than two axes, the target shape
            differs from `log_probs` without the class axis, or any target
            index other than `ignore_index` is outside [0, C).
    """
    return dispatch_amp("nll_loss", _nll_loss_impl, log_probs, target, ignore_index=ignore_index)
 
def _soft_cross_entropy(log_probs: Tensor, target: Tensor, axis: int, label_smoothing) -> Tensor:
    """Average -sum_c y_c log p_c over all positions for class probabilities y."""
    # astype always copies here, so the caller may reuse the array of the target before backward.
    probs = ensure_tensor(target, dtype=log_probs.dtype, device=log_probs.device).astype(log_probs.dtype)
    class_count = log_probs.shape[axis]  # also rejects None and several axes, like class numbers
    if label_smoothing:
        probs = (1 - label_smoothing) * probs + label_smoothing / class_count
    # The sum removes the class axis, so the mean divides by the number of positions n.
    return -mean(sum(probs * log_probs, axis=axis))

def _cross_entropy_impl(a: Tensor, target: Tensor, axis: int = -1, epsilon: float = 1e-15,
                        ignore_index=None, label_smoothing=0.0) -> Tensor:
    label_smoothing = _own_coefficient(label_smoothing)
    if not 0 <= label_smoothing <= 1:  # also rejects NaN
        raise ValueError(f"label_smoothing must be in the range [0, 1], got {label_smoothing}")
    a = ensure_tensor(a, device=_operand_device(a, target))
    xp = _array_module(a, target)  # reject operands on different devices
    # The dtype tells class numbers from probabilities, also for a list.
    if isinstance(target, Parameter):
        target = ensure_tensor(target)
    elif not hasattr(target, "dtype"):
        target = xp.asarray(target)
    soft = target.dtype.kind == "f"
    if soft:
        if a.ndim < 2:
            raise ValueError(f"logits must have at least two axes, got shape {a.shape}")
        if target.shape != a.shape:
            raise ValueError(
                f"target of dtype {target.dtype} holds class probabilities, so it must have the "
                f"shape of the logits {a.shape}, got {target.shape}. Convert class numbers to an "
                "integer dtype."
            )
        if ignore_index is not None:
            raise ValueError(
                f"ignore_index={ignore_index} needs a target with class numbers, but the target "
                "holds class probabilities"
            )
    elif a.ndim > 1 and target.shape == a.shape:
        raise ValueError(
            f"target has the shape of the logits {a.shape}, but dtype {target.dtype}. Convert "
            "one-hot labels to a floating-point dtype, or pass class numbers without the class axis."
        )
    with _suppress_activation_hooks():
        log_probs = log_softmax(a, axis=axis, epsilon=epsilon)
        if soft:
            out = _soft_cross_entropy(log_probs, target, axis, label_smoothing)
        else:
            if log_probs.ndim > 1 and axis % log_probs.ndim != 1:
                # NLL expects the class axis at position 1. Keep all other axes in order.
                axes = list(range(log_probs.ndim))
                axes.insert(1, axes.pop(axis))
                log_probs = transpose(log_probs, axes=tuple(axes))
            # The NLL loss converts the target and keeps the only copy of the labels for backward.
            out = _nll_loss_impl(log_probs, target, ignore_index, label_smoothing)
    out.grad_fn = "cross_entropy"
    return _apply_activation_hooks(out, a, target)

def cross_entropy(a: Tensor, target: Tensor, axis: int = -1, epsilon: float = 1e-15,
                  ignore_index: int | None = None, label_smoothing: float = 0.0) -> Tensor:
    """
    Cross-Entropy loss.
    Average the negated target-class scores computed by `log_softmax`.
    When epsilon is zero, each score contributes
    -log(exp(logits[target]) / sum_j exp(logits[j])) to the mean.

    With log p_i the scores at position i, y_i its label, alpha the label smoothing and m the
    set of positions whose label is not `ignore_index`,

        L = 1/|m| * sum_{i in m} [-(1 - alpha) log p_i[y_i] - alpha/C * sum_c log p_i[c]].

    Smoothing moves the share alpha of the target probability evenly to all C classes, so the
    model gains nothing from pushing one probability all the way to 1.

    A floating-point target holds class probabilities instead of labels, e.g. the mixed labels
    of mixup or the predictions of a teacher model. With n positions, i.e. the size of the
    logits without the class axis,

        L = -1/n * sum_i sum_c y'_ic log p_ic,    y' = (1 - alpha) y + alpha/C.

    For epsilon = 0 and rows y'_i that sum to 1, the gradient of the logits is (p - y') / n.
    As in PyTorch, the rows are neither checked nor normalized: a row that sums to 2 counts
    twice. The target also gets a gradient if it requires one.

    Args:
        a (Tensor): Raw logits of shape (N, C, ...) after moving `axis` to position 1.
        target (Tensor or array-like): Integer class indices in [0, C) with the class axis
            omitted, or floating-point class probabilities in the shape of the logits, with
            the same class axis. The dtype decides which of the two it is.
        axis (int, optional): Class axis. Defaults to -1.
        epsilon (float or array with one element, optional): Offset passed to `log_softmax`.
            Defaults to 1e-15. Later changes of the array have no effect on the gradient.
        ignore_index (int, optional): Label of positions that are left out of the average and
            get no gradient, e.g. the padding of shorter sequences. Any integer is allowed,
            also a negative one or a class in [0, C). Defaults to None, which keeps every
            position. (The default of PyTorch is -100.) Not allowed with class probabilities.
        label_smoothing (float, optional): Share alpha in [0, 1] of the target probability
            that is divided evenly among all classes. Defaults to 0.

    Returns:
        Tensor: Scalar tensor representing the mean cross-entropy loss. If every position is
        ignored, the loss is NaN and the gradient is 0, as in PyTorch.

    Raises:
        TypeError: If `ignore_index` is not an integer.
        ValueError: If the logits have fewer than two axes, the shape of integer
            targets differs from the logits without the class axis (also for an
            integer one-hot target), any target index other than `ignore_index`
            is outside [0, C), or `label_smoothing` is outside [0, 1]. Also if
            class probabilities do not have the shape of the logits or come
            together with `ignore_index`.

    Example:
        >>> logits = Tensor([[2.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
        >>> target = Tensor([0, 1, -100], dtype="int64")  # the last position is padding
        >>> round(cross_entropy(logits, target, ignore_index=-100).item(), 4)
        0.2201
        >>> mixed = Tensor([[0.7, 0.3], [0.0, 1.0], [0.5, 0.5]])  # class probabilities
        >>> round(cross_entropy(logits, mixed).item(), 4)
        0.5778
    """
    return dispatch_amp(
        "cross_entropy", _cross_entropy_impl, a, target, axis=axis, epsilon=epsilon,
        ignore_index=ignore_index, label_smoothing=label_smoothing,
    )

def _binary_cross_entropy_impl(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        labels = target.reshape(-1, 1) if target.ndim == 1 and a.ndim > 1 else target

        # In float32 the bound 1 - epsilon rounds to 1, where log(1 - p) is infinite.
        # Clipping p and 1 - p separately keeps both arguments at or above epsilon.
        log_p = log(clip(a, epsilon, 1 - epsilon))
        log_q = log(clip(1 - a, epsilon, 1 - epsilon))
        loss = -(labels * log_p + (1 - labels) * log_q)
        out = mean(loss)
    out.grad_fn = "binary_cross_entropy"
    return _apply_activation_hooks(out, a, target)

def binary_cross_entropy(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    """
    Average -target * log(p) - (1 - target) * log(1 - p) over all elements.

    Args:
        a (Tensor): Predicted probabilities, clipped to [epsilon, 1 - epsilon].
        target (Tensor): Labels in [0, 1] broadcastable to the predictions.
            A 1D target becomes a column when the predictions have multiple axes.
        epsilon (float, optional): Probability floor. Defaults to 1e-15.

    Returns:
        Tensor: Scalar mean binary cross-entropy.
    """
    return dispatch_amp("binary_cross_entropy", _binary_cross_entropy_impl, a, target, epsilon=epsilon)

def _binary_cross_entropy_logits_elements(a: Tensor, target: Tensor) -> Tensor:
    """Compute each BCE term from logits using stable log-probabilities."""
    # Negate the sum, because -target wraps around for uint8 masks and fails for bool.
    return -(target * log_sigmoid(a) + (1 - target) * log_sigmoid(-a))

def _binary_cross_entropy_with_logits_impl(a: Tensor, target: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        labels = target.reshape(-1, 1) if target.ndim == 1 and a.ndim > 1 else target
        out = mean(_binary_cross_entropy_logits_elements(a, labels))
    out.grad_fn = "binary_cross_entropy_with_logits"
    return _apply_activation_hooks(out, a, target)

def binary_cross_entropy_with_logits(a: Tensor, target: Tensor) -> Tensor:
    """
    Average -target * log(sigmoid(a)) - (1 - target) * log(sigmoid(-a)).

    Args:
        a (Tensor): Raw logits.
        target (Tensor): Labels in [0, 1], broadcastable with the logits.
            When the logits have multiple axes, a target of shape (N,) is
            reshaped to (N, 1) before broadcasting.

    Returns:
        Tensor: Scalar mean binary cross-entropy.
    """
    return dispatch_amp("binary_cross_entropy_with_logits", _binary_cross_entropy_with_logits_impl, a, target)

def _dice_impl(a: Tensor, target: Tensor, smooth: float = 1.0) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        probs = a.reshape(-1)
        targets = target.reshape(-1)
        inter = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        dice = (2.0 * inter + smooth) / (union + smooth)
        out = 1.0 - dice
    out.grad_fn = "dice"
    return _apply_activation_hooks(out, a, target)

def dice(a: Tensor, target: Tensor, smooth: float = 1.0) -> Tensor:
    """
    Compute Dice loss: 1 - (2 * sum(a * target) + smooth) / (sum(a) + sum(target) + smooth).

    Args:
        a (Tensor): Predicted probabilities.
        target (Tensor): Target mask with the same number of elements as `a`.
        smooth (float, optional): Smoothing term. Defaults to 1.0.

    Returns:
        Tensor: Scalar Dice loss over the flattened inputs.
    """
    return dispatch_amp("dice", _dice_impl, a, target, smooth=smooth)

def _binary_cross_entropy_dice_impl(a: Tensor, target: Tensor) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        bce_loss = binary_cross_entropy_with_logits(a, target)
        probs = sigmoid(a)
        dice_loss = dice(probs, target)
        out = bce_loss + dice_loss
    out.grad_fn = "binary_cross_entropy_dice"
    return _apply_activation_hooks(out, a, target)

def binary_cross_entropy_dice(a: Tensor, target: Tensor) -> Tensor:
    """
    Add mean binary cross-entropy on logits to Dice loss on sigmoid probabilities.

    Args:
        a (Tensor): Raw logits.
        target (Tensor): Target mask with the same shape as `a`.

    Returns:
        Tensor: Scalar sum of the BCE and Dice losses.
    """
    return dispatch_amp("binary_cross_entropy_dice", _binary_cross_entropy_dice_impl, a, target)

def _cosine_unit_vector(a: Tensor, epsilon: float) -> Tensor:
    length = norm(a, axis=1, keepdims=True, eps=0)
    return a / where(length >= epsilon, length, epsilon)

def _cosine_similarity_impl(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)

    with _suppress_activation_hooks():
        pred_norm = _cosine_unit_vector(a, epsilon)
        targ_norm = _cosine_unit_vector(target, epsilon)

        cosine_sim = sum(pred_norm * targ_norm, axis=1)
        out = mean(1.0 - cosine_sim)
    out.grad_fn = "cosine_similarity"
    return _apply_activation_hooks(out, a, target)

def cosine_similarity(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    """
    Average 1 - dot(a, target) / (max(norm(a), epsilon) * max(norm(target), epsilon)).

    Args:
        a (Tensor): First input, with vector coordinates on axis 1.
        target (Tensor): Second input, broadcastable with `a`, with coordinates on axis 1.
        epsilon (float, optional): Positive lower bound for each L2 norm. Defaults to 1e-15.

    Returns:
        Tensor: Scalar mean cosine distance.
    """
    return dispatch_amp("cosine_similarity", _cosine_similarity_impl, a, target, epsilon=epsilon)

def _focal_impl(a: Tensor, target: Tensor, alpha: float = 1.0, gamma: float = 2.0) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    xp = _array_module(a, target)
    gamma = _own_coefficient(gamma, _tracks_grad(a, target))

    def modulate(data):
        # 1 - exp(-bce) loses precision for confident, correct predictions.
        return data * (-xp.expm1(-data)) ** gamma

    def grad_modulate(grad_out, data):
        # For q = 1 - exp(-bce), d(bce * q**gamma)/d(bce)
        # is q**gamma * (1 + gamma * bce/q * exp(-bce)).
        # Use the limit for bce/q when bce underflows to zero.
        q = -xp.expm1(-data)
        ratio = xp.where(q == 0, 1, data / xp.where(q == 0, 1, q))
        return grad_out * q ** gamma * (1 + gamma * ratio * xp.exp(-data))

    def rule(g, y):
        # Compute q accurately even for tiny losses. Its derivative exp(-bce)
        # stays connected to the logits through the original BCE tensor.
        q = _unary_op(
            bce, lambda x: -xp.expm1(-x), lambda grad, x: grad * xp.exp(-x),
            "focal_factor", rules=lambda x: (lambda grad, out: grad * exp(-x),),
        )
        # The derivative of bce/q divides by q**2, which underflows long before q.
        # For small bce use bce/q = 1 + bce/2 + bce**2/12 - bce**4/720 + ... instead.
        # Below 0.01 the first omitted term, bce**6/30240, is less than 1e-16.
        # Constants replace the operands of the unused branch, whose gradient could
        # otherwise be 0 * inf.
        small = bce.data < 0.01
        ratio = where(small, 1, bce) / where(small, 1, q)
        b = where(small, bce, 0)
        b2 = b * b
        ratio = where(small, 1 + b / 2 + b2 / 12 - b2 * b2 / 720, ratio)
        # For gamma < 1 the derivative of q**gamma is infinite at q = 0. There the
        # power is a constant, as d(bce)/d(logit) has underflowed to zero as well.
        zero = q.data == 0
        power = where(zero, q.data ** gamma, where(zero, 1, q) ** gamma)
        # An array gamma may broadcast the loss, so its gradient sums the added axes.
        return _sum_to(g * power * (1 + ratio * gamma * exp(-bce)), bce.shape)

    with _suppress_activation_hooks():
        bce = _binary_cross_entropy_logits_elements(a, target)
        modulated = _unary_op(
            bce,
            op=modulate,
            grad_fn=grad_modulate,
            name="focal_modulation",
            rules=(rule,),
        )
        out = mean(alpha * modulated)
    out.grad_fn = "focal_loss"
    return _apply_activation_hooks(out, a, target)

def focal(a: Tensor, target: Tensor, alpha: float = 1.0, gamma: float = 2.0) -> Tensor:
    """
    Average alpha * (1 - exp(-bce)) ** gamma * bce using each element's logit BCE.

    Args:
        a (Tensor): Raw logits.
        target (Tensor): Labels in [0, 1], broadcastable with the logits.
        alpha (float, optional): Overall loss weight. Defaults to 1.0.
        gamma (float or array, optional): Focusing exponent, or an array that broadcasts with
            the elementwise losses on their device. Defaults to 2.0.

    Returns:
        Tensor: Scalar mean focal loss.
    """
    return dispatch_amp("focal", _focal_impl, a, target, alpha=alpha, gamma=gamma)

def _huber_impl(a: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        error = a - target
        abs_error = abs(error)

        quadratic = 0.5 * error * error
        linear = delta * (abs_error - 0.5 * delta)

        loss_tensor = where(abs_error < delta, quadratic, linear)
        out = mean(loss_tensor)
    out.grad_fn = "huber"
    return _apply_activation_hooks(out, a, target)

def huber(a: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    """
    Average Huber loss for error e = a - target.

    Each term is e**2 / 2 for abs(e) < delta and delta * (abs(e) - delta / 2) otherwise.

    Args:
        a (Tensor): Predictions.
        target (Tensor): Targets, broadcastable with `a`.
        delta (float, optional): Positive transition point. Defaults to 1.0.

    Returns:
        Tensor: Scalar mean Huber loss.
    """
    return dispatch_amp("huber", _huber_impl, a, target, delta=delta)

def _kl_divergence_impl(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    a = ensure_tensor(a, device=_operand_device(a, target))
    target = ensure_tensor(target, device=a.device)
    _array_module(a, target)
    with _suppress_activation_hooks():
        preds_clipped = clip(a, epsilon, 1.0 - epsilon)

        # Small epsilon inside log for targets (only to prevent log(0) if targets have exact 0s)
        log_targets = log(target + epsilon)
        log_preds = log(preds_clipped)

        loss_tensor = target * (log_targets - log_preds)
        out = mean(sum(loss_tensor, axis=1))  # batchmean reduction
    return _apply_activation_hooks(out, a, target)

def kl_divergence(a: Tensor, target: Tensor, epsilon: float = 1e-15) -> Tensor:
    """
    Sum target * (log(target + epsilon) - log(clipped_a)) along axis 1 and
    average over the remaining axes.

    Args:
        a (Tensor): Predicted probabilities, clipped to [epsilon, 1 - epsilon].
        target (Tensor): Target probabilities, broadcastable with the predictions.
        epsilon (float, optional): Offset to protect logarithms. Defaults to 1e-15.

    Returns:
        Tensor: Scalar mean KL divergence.
    """
    return dispatch_amp("kl_divergence", _kl_divergence_impl, a, target, epsilon=epsilon)

def _triplet_impl(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = 0.2, epsilon: float = 1e-6) -> Tensor:
    anchor = ensure_tensor(anchor, device=_operand_device(anchor, positive, negative))
    positive = ensure_tensor(positive, device=anchor.device)
    negative = ensure_tensor(negative, device=anchor.device)
    _array_module(anchor, positive, negative)
    with _suppress_activation_hooks():
        anchor_norm = normalize(anchor + epsilon, axis=1)    # or just ops.l2_normalize(anchor)
        positive_norm = normalize(positive + epsilon, axis=1)
        negative_norm = normalize(negative + epsilon, axis=1)

        # Squared Euclidean distance (equivalent to 2 - 2*cosine_sim for normalized vectors)
        d_pos = sum((anchor_norm - positive_norm) ** 2, axis=1)
        d_neg = sum((anchor_norm - negative_norm) ** 2, axis=1)

        # Standard triplet hinge loss
        losses = relu(d_pos - d_neg + margin)   # ops.maximum(x, 0) == relu(x)
        out = mean(losses)
    out.grad_fn = "triplet"
    return _apply_activation_hooks(out, anchor, positive, negative)

def triplet(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = 0.2, epsilon: float = 1e-6) -> Tensor:
    """
    Compute mean max(d_pos - d_neg + margin, 0), using squared distances after
    normalizing the inputs along axis 1.

    Args:
        anchor (Tensor or Parameter): Reference embeddings of shape (N, D).
        positive (Tensor or Parameter): Matching embeddings, broadcastable with the anchors.
        negative (Tensor or Parameter): Nonmatching embeddings, broadcastable with the anchors.
        margin (float, optional): Required separation. Defaults to 0.2.
        epsilon (float, optional): Offset added before normalization. Defaults to 1e-6.

    Returns:
        Tensor: Scalar mean triplet loss.
    """
    return dispatch_amp("triplet", _triplet_impl, anchor, positive, negative, margin=margin, epsilon=epsilon)

def _bbox_iou_impl(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    boxes1 = ensure_tensor(boxes1, device=_operand_device(boxes1, boxes2))
    boxes2 = ensure_tensor(boxes2, device=boxes1.device)
    _array_module(boxes1, boxes2)
    with _suppress_activation_hooks():
        x1 = maximum(boxes1[..., 0], boxes2[..., 0])
        y1 = maximum(boxes1[..., 1], boxes2[..., 1])
        x2 = minimum(boxes1[..., 2], boxes2[..., 2])
        y2 = minimum(boxes1[..., 3], boxes2[..., 3])

        inter_w = maximum(x2 - x1, 0.0)
        inter_h = maximum(y2 - y1, 0.0)
        inter_area = inter_w * inter_h

        area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
        area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])

        union = area1 + area2 - inter_area
        out = inter_area / (union + eps)
    out.grad_fn = "bbox_iou"
    return _apply_activation_hooks(out, boxes1, boxes2)

def bbox_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    """
    Compute intersection area / (union area + eps) for aligned,
    broadcast-compatible bounding boxes.

    Args:
        boxes1 (Tensor or Parameter): Boxes of shape (..., 4) in (x_min, y_min, x_max, y_max) order.
        boxes2 (Tensor or Parameter): Boxes of shape (..., 4) in the same coordinate order.
        eps (float, optional): Offset to protect division. Defaults to 1e-7.

    Returns:
        Tensor: Overlap ratios with the broadcast shape of the box axes.
    """
    return dispatch_amp("bbox_iou", _bbox_iou_impl, boxes1, boxes2, eps=eps)

def _iou_loss_impl(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    boxes1 = ensure_tensor(boxes1, device=_operand_device(boxes1, boxes2))
    boxes2 = ensure_tensor(boxes2, device=boxes1.device)
    _array_module(boxes1, boxes2)
    with _suppress_activation_hooks():
        iou = bbox_iou(boxes1, boxes2, eps=eps)
        out = 1 - iou
    out.grad_fn = "iou_loss"
    return _apply_activation_hooks(out, boxes1, boxes2)

def iou_loss(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    """
    Compute 1 - bbox_iou(boxes1, boxes2, eps) for each pair of boxes.

    Args:
        boxes1 (Tensor or Parameter): Boxes of shape (..., 4) in (x_min, y_min, x_max, y_max) order.
        boxes2 (Tensor or Parameter): Broadcastable boxes in the same coordinate order.
        eps (float, optional): Offset added to the union area. Defaults to 1e-7.

    Returns:
        Tensor: Per-pair IoU losses with the broadcast shape of the box axes.
    """
    return dispatch_amp("iou_loss", _iou_loss_impl, boxes1, boxes2, eps=eps)

def _dropout_impl(a: Tensor, keep_prob: float, training: bool = True) -> Tensor:
    a = ensure_tensor(a)
    xp = _array_module(a)
    if not 0 < keep_prob <= 1:
        raise ValueError(f"keep_prob must be in the range (0, 1], got {keep_prob}")
    if not training or keep_prob == 1:
        if _activation_hooks_suppressed.get() or not a._activation_hooks:
            return a
        # Pass a distinct result so operations in the hook can use it without recursion.
        return _apply_activation_hooks(a.clone(), a)

    with _suppress_activation_hooks():
        if a.device == "gpu":
            backend._apply_pending_seed()
        mask = (xp.random.rand(*a.shape) < keep_prob).astype(a.dtype)
        scale = 1.0 / keep_prob
        out = a * mask * scale
    out.grad_fn = "dropout"
    return _apply_activation_hooks(out, a)

def dropout(a: Tensor, keep_prob: float, training: bool = True) -> Tensor:
    """
    Dropout operation.

    During training, randomly zeroes some elements of the input tensor with probability `1 - keep_prob`
    using samples from a Bernoulli distribution. The elements are then scaled by `1/keep_prob`
    to preserve expected value.

    Evaluation and keep_prob=1 use the input values directly before running activation hooks.
    Without activation hooks, the input tensor itself is returned.

    Args:
        a (Tensor): Input tensor.
        keep_prob (float): Probability of keeping an element. Must be in (0, 1].
        training (bool, optional): Whether to apply the random mask. Defaults to True.

    Returns:
        Tensor: Masked or unmasked result after activation hooks.

    Raises:
        ValueError: If `keep_prob` is outside (0, 1].
    """
    return dispatch_amp("dropout", _dropout_impl, a, keep_prob=keep_prob, training=training)

def _avg_pool2d_impl(a: Tensor, pool_size: int, strides: int, padding: int = 0) -> Tensor:
    m, n_C, height, width = a.shape
    padded_h = height + 2 * padding
    padded_w = width + 2 * padding
    if pool_size > padded_h or pool_size > padded_w:
        raise ValueError(
            f"avg_pool2d window ({pool_size}, {pool_size}) must fit "
            f"the padded image ({padded_h}, {padded_w})"
        )
    n_H = (padded_h - pool_size) // strides + 1
    n_W = (padded_w - pool_size) // strides + 1

    a = ensure_tensor(a)
    with _suppress_activation_hooks():
        a_pad = pad(a, ((0,0),(0,0),(padding,padding),(padding,padding)),
                    mode='constant')

        cols = im2col(a_pad, pool_size, strides)
        # Each channel owns a contiguous block of kernel offsets.
        cols_reshaped = cols.reshape(n_C, pool_size * pool_size, -1)
        out = mean(cols_reshaped, axis=1)  # (C, H_out * W_out * N)
        out = out.reshape(n_C, n_H, n_W, m).transpose(3, 0, 1, 2)
    out.grad_fn = "avg_pool2d"
    return _apply_activation_hooks(out, a)

def avg_pool2d(a: Tensor, pool_size: int, strides: int, padding: int) -> Tensor:
    """Average each square window, including padded zeros in the divisor.

    Args:
        a (Tensor): Input of shape (N, C, H, W).
        pool_size (int): Side length of a window.
        strides (int): Step along both spatial axes.
        padding (int): Zero padding on each side.

    Returns:
        Tensor: Window sums divided by pool_size**2, of shape (N, C, H_out, W_out).
        Each output length is (length + 2 * padding - pool_size) // strides + 1.

    Raises:
        ValueError: If the window exceeds either padded spatial dimension.
    """
    return dispatch_amp("avg_pool2d", _avg_pool2d_impl, a, pool_size, strides, padding)

def _upsample_impl(a: Tensor, scale_factor=None, mode="bilinear", align_corners=True, size=None) -> Tensor:
    from lunarlearn.core.tensor.utils import _linear_resize, _nearest_indices, upsample
    a = ensure_tensor(a)
    if a.ndim != 4:
        raise ValueError(f"upsample expects shape (B, C, H, W), got {a.shape}")

    B, C, H, W = a.shape
    if scale_factor is None and size is None:
        scale_factor = 2
    data = upsample(a.data, scale_factor, mode, align_corners, size)
    # Capture the actual dimensions so later changes to a size list cannot affect backward.
    height, width = data.shape[2:]
    out = Tensor._from_result(data, a.dtype)
    out.is_leaf = False
    out.grad_fn = "upsample"

    out._upsample_config = {
        "scale_factor": scale_factor,
        "size": (height, width),
        "mode": mode,
        "align_corners": align_corners,
        "in_shape": a.shape
    }

    def _backward(grad_out):
        if grad_out is None or not a.requires_grad:
            return

        if mode == "nearest" and scale_factor is None:
            xp = _array_module(a)
            rows, cols = _nearest_indices(xp, (H, W), (height, width))
            # Several output pixels can map to the same input pixel.
            grad = xp.zeros(a.shape, dtype=_scatter_sum_dtype(grad_out.dtype))
            xp.add.at(grad, (..., rows, cols), grad_out)
            grad = grad.astype(grad_out.dtype, copy=False)
        elif mode == "nearest":
            # Sum both repetition axes before either one disappears.
            grad = grad_out.reshape(B, C, H, scale_factor, W, scale_factor).sum(axis=(3, 5))
        else:
            # Transpose the two interpolation steps in reverse order.
            grad = _linear_resize(grad_out, 3, W, scale_factor, align_corners, length=width, backward=True)
            grad = _linear_resize(grad, 2, H, scale_factor, align_corners, length=height, backward=True)
        a._accumulate_grad(grad)

    def forward(v):
        output_size = (height, width) if scale_factor is None else None
        return upsample(v, scale_factor, mode, align_corners, output_size)

    _record_backward(out, _backward, a, rules=(lambda g, y: _linear_rule(g, y, forward),))
    return _apply_activation_hooks(out, a)

def upsample(a: Tensor, scale_factor: int | None = None, mode: str = "bilinear",
             align_corners: bool = True, size: tuple[int, int] | None = None) -> Tensor:
    """Resize a batch of images along height and width.

    On each axis of length n resized to m, nearest computes floor(i * n / m)
    exactly. PyTorch's F.interpolate uses a float32 scale in nearest mode
    and can select a neighboring pixel. For example, resizing 14 to 46
    maps output index 23 to input index 7 here and 6 in PyTorch.
    Its backward sums all gradients mapped to the same input. Bilinear
    interpolation distributes gradients with the same weights as in forward.

    Args:
        a (Tensor): Input of shape (N, C, H, W).
        scale_factor (int, optional): Positive integer multiplier, default 2 if size is omitted.
        mode (str): 'nearest' selects pixels. 'bilinear' (default) interpolates
            linearly along each spatial axis.
        align_corners (bool): In bilinear mode, map output index i to
            i * (n - 1) / (m - 1) when True (default), or zero if m = 1.
            Otherwise use (i + 0.5) * n / m - 0.5 with edge replication.
        size (pair of int, optional): Positive output height and width.

    Returns:
        Tensor: Shape (N, C, *size) or (N, C, H * scale_factor, W * scale_factor).

    Raises:
        ValueError: For invalid rank, mode, scale or size, or if both scale and
            size are given. Booleans are not valid dimensions or multipliers.
    """
    return dispatch_amp("upsample", _upsample_impl, a, scale_factor=scale_factor,
                        mode=mode, align_corners=align_corners, size=size)

def _multinomial_impl(probs: Tensor, num_samples: int = 1) -> Tensor:
    probs = ensure_tensor(probs)
    xp = _array_module(probs)
    if probs.ndim != 2:
        raise ValueError("probs must be 2D (B, V)")

    batch_size, num_classes = probs.shape
    # Normalize in float64, because choice rejects rows whose sum was rounded in float32.
    weights = probs.data.astype(xp.float64, copy=False)
    totals = weights.sum(axis=-1, keepdims=True)
    valid = xp.all(xp.isfinite(weights) & (weights >= 0), axis=-1) & (totals[:, 0] > 0)
    if not bool(valid.all()):
        row = int(xp.argmin(valid.astype(xp.int64)))
        raise ValueError(
            "multinomial weights must be finite and non-negative with a positive sum, "
            f"but row {row} is {weights[row]}. Pass logits through softmax first."
        )
    weights = weights / totals
    samples = xp.empty((batch_size, num_samples), dtype=xp.int64)
    if probs.device == "gpu":
        backend._apply_pending_seed()
    for i, row in enumerate(weights):
        samples[i] = xp.random.choice(num_classes, size=num_samples, p=row, replace=True)
    out = Tensor._from_result(samples, xp.int64)
    out.is_leaf = True
    out.grad_fn = None  # non-differentiable

    return _apply_activation_hooks(out, probs)

def multinomial(probs: Tensor, num_samples: int = 1) -> Tensor:
    """
    Draw class indices independently with replacement from each row.

    Args:
        probs (Tensor): Non-negative weights of shape (B, V). Each row is divided by
            its sum, so it need not add up to 1. Pass logits through `softmax` first.
        num_samples (int, optional): Number of draws per row. Defaults to 1.

    Returns:
        Tensor: Sampled indices of shape (B, num_samples), dtype int64.

    Raises:
        ValueError: If `probs` is not two-dimensional, or a row has a negative or
            non-finite weight or a sum of zero.
    """
    return dispatch_amp("multinomial", _multinomial_impl, probs, num_samples=num_samples)

def _solve_impl(a: Tensor, b: Tensor) -> Tensor:
    """
    Solve A_i X_i = B_i for each index i in the broadcast batch.

    Treat a shared vector (n,) or a batch matching a.shape[:-1] as column
    vectors. Broadcast the leading axes of A and B, keeping the last two
    axes for matrix operations. Remove the added column axis on return.

    For G_i = dL/dX_i, solve A_i^T Z_i = G_i. Differentiating each system
    gives A_i dX_i = dB_i - dA_i X_i, so the Frobenius inner product gives

        dL = sum_i <G_i, dX_i> = sum_i (<Z_i, dB_i> - <Z_i X_i^T, dA_i>).

    Sum Z_i for each shared B and -Z_i X_i^T for each shared A over the
    batch axes broadcast for that operand, restoring its original shape.
    """
    a = ensure_tensor(a, device=_operand_device(a, b))
    b = ensure_tensor(b, device=a.device)
    xp = _array_module(a, b)

    # Promote to a common compute dtype (will be controlled by AMP dispatch)
    dtype = promote_dtype(a.dtype, b.dtype)
    if xp.dtype(dtype).kind in "biu":
        raise TypeError(
            "solve requires a floating-point or complex common dtype, "
            f"got a.dtype={a.dtype} and b.dtype={b.dtype}"
        )

    A = a.data.astype(dtype, copy=False)
    B = b.data.astype(dtype, copy=False)

    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise np.linalg.LinAlgError(f"solve expects square matrices (..., n, n), got {A.shape}")

    # A vector is either shared or has exactly one entry per system in the batch.
    b_was_vector = B.ndim == 1 or B.shape == A.shape[:-1]
    if b_was_vector:
        B = B[..., None]
    if B.ndim < 2 or B.shape[-2] != A.shape[-1]:
        raise ValueError(f"solve expects right-hand sides with {A.shape[-1]} rows, got {b.shape}")

    # CuPy requires identical batch shapes. Broadcast only the leading axes.
    batch = np.broadcast_shapes(A.shape[:-2], B.shape[:-2])
    A = xp.broadcast_to(A, batch + A.shape[-2:])
    B = xp.broadcast_to(B, batch + B.shape[-2:])
    X = xp.linalg.solve(A, B)
    data = X[..., 0] if b_was_vector else X

    out = Tensor._from_result(data, dtype)
    out.is_leaf = False
    out.grad_fn = "solve"

    def _backward(grad_out):
        if grad_out is None:
            return
        if not (a.requires_grad or b.requires_grad):
            return

        grad_out = grad_out.astype(dtype, copy=False)
        if b_was_vector:
            grad_out = grad_out[..., None]

        # A dX = dB - dA X. Solve A^T Z = grad_out per system, then sum
        # contributions along every batch axis shared by each operand.
        Z = xp.linalg.solve(A.swapaxes(-1, -2), grad_out)
        if b.requires_grad:
            grad_b = Z[..., 0] if b_was_vector else Z
            b._accumulate_grad(unbroadcast(grad_b, b.shape))
        if a.requires_grad:
            grad_A = -(Z @ X.swapaxes(-1, -2))
            a._accumulate_grad(unbroadcast(grad_A, a.shape))

    _record_backward(out, _backward, a, b)
    return _apply_activation_hooks(out, a, b)

def solve(a: Tensor, b: Tensor) -> Tensor:
    """
    Solve A X = B for one or more systems of linear equations.

    Args:
        a (Tensor): Nonsingular coefficient matrices of shape (*batch, n, n).
        b (Tensor): A shared vector (n,), a batch of vectors (*batch, n),
            or matrices (*rhs_batch, n, k). An exact match to a.shape[:-1]
            is interpreted as vectors. Matrix batch axes broadcast with batch.

    Returns:
        Tensor: Solutions of shape (*batch, n) for vectors or
        (*broadcast_batch, n, k) for matrices, in the common dtype of a and b.
        Integer and bool inputs do not widen a floating-point operand.

    Raises:
        TypeError: If the common dtype of a and b is integer or bool.
        ValueError: If the right-hand side has an incompatible number of
            rows or the batch dimensions cannot broadcast.
        LinAlgError: If a does not contain square matrices or the backend
            reports a singular system.
    """
    return dispatch_amp("solve", _solve_impl, a, b)
