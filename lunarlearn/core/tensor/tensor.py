import sys
import weakref
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful


def _check_state_shape(value, expected, path):
    """Reject broadcasting when restoring a weight, gradient or buffer."""
    shape = value.shape if hasattr(value, "shape") else np.shape(value)
    if shape != expected:
        raise ValueError(f"Cannot load '{path}': expected shape {expected}, got {shape}")


def _check_state_array(value, target, path):
    """Validate a saved array during load planning, before any field is written."""
    _check_state_shape(value, target.shape, path)
    source = value.dtype if hasattr(value, "dtype") else np.asarray(value).dtype
    # CuPy's astype has no casting argument. Check both backends with NumPy.
    if not np.can_cast(source, target.dtype, "same_kind"):
        raise ValueError(
            f"Cannot load '{path}': casting {source} to {target.dtype} would lose information. "
            "Convert the saved array first."
        )


def _copy_state_grad(grad, target):
    """Restore a private gradient on the destination tensor's device."""
    if grad is None:
        return None
    return backend.to_device(grad, target.device).astype(target.dtype, copy=True)


def _check_real_list(values, dtype):
    """Reject the array of a complex list if a cast to dtype would drop its imaginary parts."""
    # A cast to bool uses both parts, as bool(1j) is True
    if values.dtype.kind == "c" and np.dtype(dtype).kind in "iuf":
        raise TypeError(
            f"Cannot convert a list with complex numbers to the real dtype {np.dtype(dtype)}. "
            "Use dtype='complex64' or 'complex128', or pass only the real parts."
        )


def _integer_list_array(data, dtype):
    """Apply Python integer range checks to lists, including NumPy scalar elements."""
    values = np.asarray(data)
    _check_real_list(values, dtype)
    if values.dtype.kind in "iu" and values.size:
        # A cast of the array itself would wrap. Only its bounds need checking.
        np.array([int(values.min()), int(values.max())], dtype=dtype)
    elif values.dtype.kind in "fO":
        # Mixing signed and large unsigned integers can infer float64 and lose bits.
        # Recover the original scalars before converting them to the target dtype.
        original = np.asarray(data, dtype=object)
        scalars = (int(v) if isinstance(v, np.integer) else v for v in original.flat)
        return np.fromiter(scalars, dtype=dtype, count=original.size).reshape(original.shape)
    return values.astype(dtype, copy=False)


# ======================================================
# Gradient checkpointing
# ======================================================
_checkpoint_scope = ContextVar("checkpoint_scope", default=None)


class _CheckpointScope:
    """
    One run of a checkpointed segment, stored on every tensor created in that run.

    The forward pass builds no graph, so its results carry their external inputs instead
    (see `_record_checkpoint_inputs`). Recomputation builds a private graph. Its scope lists
    all new tensors, because a segment that raises returns no result from which the graph
    could be found and released.

    Args:
        recomputing (bool): Whether this run builds the graph during backward.
    """

    def __init__(self, recomputing):
        self.recomputing = recomputing
        if recomputing:
            self._tensors = []
        else:
            # The forward pass of a nested checkpoint is a part of the recomputation around it
            outer = _checkpoint_scope.get()
            self._tensors = None if outer is None else outer._tensors

    def add(self, tensor):
        """Mark a new tensor as created in this run."""
        tensor._checkpoint_scope = self
        tensor._checkpoint_inputs = ()
        if self._tensors is not None:
            # A weak reference does not keep temporary results and their arrays alive
            self._tensors.append(weakref.ref(tensor))

    def release_graph(self):
        """Release the graph built during recomputation. Graphs of external tensors stay intact."""
        for reference in self._tensors:
            tensor = reference()
            if tensor is not None and tensor._prev:
                tensor._unlink()
        self._tensors.clear()


def _external_inputs(tensor, scope):
    """Find the differentiable tensors from outside the segment that `tensor` depends on."""
    inputs, seen = [], set()
    stack = [tensor]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if getattr(t, "_checkpoint_scope", None) is scope:
            # Recomputation and enabled_grad() build a graph. Other results carry their inputs.
            has_graph = t.requires_grad and t._prev
            stack.extend(reversed(tuple(t._prev) if has_graph else t._checkpoint_inputs))
        elif t.requires_grad:
            inputs.append(t)
    return tuple(inputs)


def _record_checkpoint_inputs(out, *parents):
    """
    Keep the segment's external inputs in order of first use.

    Results created in the user's no_grad() are constants and get no inputs, as in
    recomputation, where they have no graph. An input recorded by mistake would become
    a parent of the checkpoint, and backward() would release its graph.
    """
    scope = _checkpoint_scope.get()
    if scope is None or not (backend.is_grad_enabled() or backend._CHECKPOINT_NO_GRAD):
        return

    inputs = []
    for parent in parents:
        if getattr(parent, "_checkpoint_scope", None) is scope:
            inputs.extend(_external_inputs(parent, scope) if parent._prev else parent._checkpoint_inputs)
        elif parent.requires_grad:
            inputs.append(parent)
    # Keeping only these inputs lets intermediate tensors and their arrays be freed.
    out._checkpoint_inputs = tuple(dict.fromkeys(inputs))


@contextmanager
def _gradient_mode():
    """Record the derivative itself, without replaying forward hooks or AMP casts."""
    from lunarlearn.amp.amp import _suspend_casting

    with backend.enabled_grad(), ops._suppress_activation_hooks(), _suspend_casting():
        yield


def _keep_replays(grad, replays):
    """Let the derivative own the replay graphs that its next pass may revisit."""
    if not replays or not grad.requires_grad:
        return grad
    # A rule may return the seed or a forward tensor itself. Only a fresh
    # identity node can own the replays without creating a reference cycle.
    result = grad.clone()
    result._replays = tuple(replays)
    return result


def _retain_graph(retain_graph, create_graph):
    if create_graph and _checkpoint_scope.get() is not None:
        raise RuntimeError(
            "A checkpoint segment cannot compute gradients with create_graph=True. "
            "Compute the gradient outside checkpoint instead."
        )
    if retain_graph is None:
        return create_graph
    if create_graph and not retain_graph:
        raise ValueError("create_graph=True uses the forward graph. Set retain_graph=True.")
    return retain_graph


def _gradient_root(outputs, gradients, create_graph=False):
    """Distribute indexed seeds in one pass so shared nodes run their hooks once."""
    root = Tensor(1.0, device=outputs[0].device)
    root.requires_grad = True
    root.is_leaf = False
    root._prev = tuple(dict.fromkeys(outputs[i] for i, _ in gradients))

    def distribute(_):
        for i, grad in gradients:
            outputs[i]._accumulate_grad(grad)

    root._backward = distribute
    if create_graph:
        root._tensor_rules = lambda g, y, needed: [
            (outputs[i], seed) for i, seed in gradients
            if needed is None or outputs[i] in needed
        ]
    return root


def _no_backward(grad_out):
    """Leaves and released nodes have no contributions to send to parents."""


class Tensor(Stateful):
    """An array of any shape with optional automatic differentiation.

    Args:
        data (Tensor or array-like): Values to copy, including scalars.
        requires_grad (bool): Track gradients. Defaults to False. A tensor
            input also passes on its gradient flag. Complex data supports forward
            operations only. A real input may produce a complex intermediate, but
            backward cannot propagate through it.
        dtype (str or dtype, optional): Defaults to the input tensor's dtype
            or the current backend dtype for other inputs. Non-native byte
            orders are converted to native order on both CPU and GPU.
        device (str, optional): 'cpu', 'gpu' or 'cuda'. By default tensors
            and CuPy arrays stay on their device. Host inputs such as lists,
            scalars and NumPy arrays use the current backend.

    Raises:
        ValueError: If the device name is unsupported or a complex tensor requests gradients.
        OverflowError: If an integer scalar or list element is outside the requested
            integer dtype. Existing arrays use the casting rules of `astype`.
        TypeError: If a scalar or list element cannot be converted to the dtype, e.g. a
            complex number to a real one. This includes the default dtype. Casting an
            existing complex array only warns that the imaginary part is lost.
        ImportError: If the requested GPU requires a missing CuPy installation.
        RuntimeError: If CUDA cannot access the requested GPU.

    Notes:
        A tensor never shares memory with `data` or with the operands of the
        operation that produced it. The backward rule of an operation may still read
        the array of its result: d(softmax(x)) is computed from softmax(x). Change
        `data` in place only on leaves such as weights, after `backward()`. Writing
        to an operation result (`out.data[...] = 0`) before `backward()`, also in an
        activation hook, gives wrong gradients. Compute a new tensor instead.
    """

    # ======================================================
    # Core initialization
    # ======================================================
    _tensor_rules = None
    _dependencies = None
    _replays = ()
    grad_tensor = None

    def __init__(self, data, requires_grad=False, dtype=None, device=None):
        if isinstance(data, Tensor):
            device = data.device if device is None else device
            dtype = data.dtype if dtype is None else dtype
            requires_grad = requires_grad or data.requires_grad
            data = data.data
        else:
            if device is None:
                device = "gpu" if backend.device_of(data) == "gpu" else backend.get_device()
            dtype = backend.DTYPE if dtype is None else dtype
            requires_grad = requires_grad and backend.is_grad_enabled()

        # CuPy requires native byte order. Change the destination dtype only,
        # so the conversion never swaps bytes in a caller's array or view.
        if isinstance(dtype, str):
            dtype = np.dtype(dtype)
        if isinstance(dtype, np.dtype) and not dtype.isnative:
            dtype = dtype.newbyteorder("=")

        if isinstance(data, np.integer):
            # NumPy integer scalars wrap on conversion, Python integers check the range.
            data = int(data)
        if backend.is_array(data):
            # Arrays already carry a dtype and need no scalar or list checks.
            array = backend.to_device(data, device).astype(dtype)
        elif np.isscalar(data):
            array = backend.to_device(np.array(data, dtype=dtype), device)
        elif isinstance(data, (tuple, list)) and np.dtype(dtype).kind in "iu":
            array = backend.to_device(_integer_list_array(data, dtype), device)
        else:
            values = backend.to_device(data, device)
            if isinstance(data, (tuple, list)):
                _check_real_list(values, dtype)
            array = values.astype(dtype)
        self._init_fields(array, requires_grad)

    @classmethod
    def _from_result(cls, data, dtype=None):
        """
        Wrap an array that an operation has just created, without copying it again.

        The constructor copies its input, because the caller may still change that array.
        Nobody else holds a new array, so the copy would only cost time and memory. Pass
        neither an operand nor a view of one (`reshape`, `transpose` and slices return
        views): the tensors would share memory. Use the constructor in these cases.

        Args:
            data (array or NumPy scalar): New array. NumPy returns a scalar for 0-d results.
            dtype (str or dtype, optional): Dtype of the tensor. Defaults to that of data.

        Returns:
            Tensor: A tensor on the device of data that does not require a gradient.
        """
        out = cls.__new__(cls)
        if isinstance(data, np.generic):
            data = np.array(data, dtype=dtype)
        elif dtype is not None:
            data = data.astype(dtype, copy=False)
        if backend.device_of(data) == "gpu":
            # The first tensor on the GPU applies a seed set earlier on the CPU.
            backend._apply_pending_seed()
        out._init_fields(data, requires_grad=False)
        return out

    def _init_fields(self, array, requires_grad):
        """Set the fields of a new tensor that owns `array`."""
        self.data = array
        self.dtype = array.dtype
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None
        self._activation_hooks = []
        self._grad_hooks = []
        self._retain_grad = False
        self.is_leaf = True
        self._backward = _no_backward
        self._prev = ()
        self._graph_released = False
        scope = _checkpoint_scope.get()
        if scope is not None:
            scope.add(self)

    def state_dict(self):
        """Return the data, gradient and tracking flag, without the autograd graph."""
        return {
            "data": self.data,
            "grad": self.grad,
            "requires_grad": self.requires_grad
        }
    
    def _validate_state_dict(self, state, path):
        for field in ("data", "grad"):
            if field in state and not (field == "grad" and state[field] is None):
                _check_state_array(state[field], self, f"{path}.{field}")
        if state.get("requires_grad", self.requires_grad) and self.dtype.kind == "c":
            raise ValueError(f"Cannot enable gradients for complex tensor '{path}' of dtype {self.dtype}.")

    def load_state_dict(self, state):
        """Restore data, gradient and tracking flag from a dict on either device.

        Args:
            state (dict): Any subset of state_dict(). Data and non-None gradients
                are copied in the destination dtype. A None gradient clears it.

        Raises:
            ValueError: Before any write if shapes differ, a cast violates NumPy's
                same_kind rule or a complex tensor would track gradients.
        """
        self._validate_state_dict(state, "Tensor")
        self._apply_state_dict(state)

    def _apply_state_dict(self, state):
        if "data" in state:
            self.data[...] = backend.to_device(state["data"], self.device)
        if "grad" in state:
            # A saved None clears the gradient from before loading
            self.grad = _copy_state_grad(state["grad"], self)
            self.grad_tensor = None
        if "requires_grad" in state:
            self.requires_grad = state["requires_grad"]

    # ======================================================
    # Display / Python integration
    # ======================================================
    # Let ndarray arithmetic defer to Tensor's reflected operators.
    __array_ufunc__ = None

    # Equal objects must have equal hashes. An inherited hash may break this rule, so
    # Python sets __hash__ = None in every class that defines __eq__ without __hash__.
    # Autograd tracks parent and visited tensors in sets, by object identity.
    # A set calls __eq__ only for different objects with equal hashes. Ids of live
    # objects are unique, so the elementwise __eq__ is never used to look up a tensor.
    def __hash__(self):
        """Return the object's identity as its hash for its lifetime."""
        return id(self)

    def __repr__(self):
        """
        String representation with truncated array contents.
        Shows first few elements per dimension for readability.
        """
        def truncate(arr):
            if arr.ndim == 0:
                return str(arr.item())
            if arr.ndim == 1:
                s = arr[:3]
                return f"{s.tolist()}..." if arr.size > 3 else f"{s.tolist()}"
            s = arr[:3]
            rows = [truncate(row) for row in s]
            return "[" + ",\n ".join(rows) + ("..." if arr.shape[0] > 3 else "") + "]"

        data_str = truncate(self.data)
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, requires_grad={self.requires_grad}, data={data_str})"

    def __len__(self):
        """Return length of first dimension. Raises TypeError for scalars."""
        if self.ndim == 0:
            raise TypeError("Scalar tensor has no length")
        return self.data.shape[0]

    def __bool__(self):
        """
        Convert to bool.
        Only valid for scalar tensors (size == 1).
        """
        if self.size != 1:
            raise ValueError("The truth value of a tensor with more than one element is ambiguous")
        return bool(self.data)

    def __iter__(self):
        """Iterate over the first dimension of the tensor."""
        if self.ndim == 0:
            raise TypeError("Iteration over a 0-d tensor")
        for i in range(len(self)):
            yield self[i]

    # ======================================================
    # Indexing
    # ======================================================
    def __getitem__(self, idx):
        """Tensor slicing. Delegates to ops.slice."""
        return ops.slice(self, idx)

    # ======================================================
    # Arithmetic operators
    # ======================================================
    def __add__(self, other):
        """Elementwise addition (self + other)."""
        return ops.add(self, ensure_tensor(other, like=self))
    def __radd__(self, other):
        """Elementwise addition (other + self)."""
        return ops.add(ensure_tensor(other, like=self), self)

    def __sub__(self, other): return ops.subtract(self, ensure_tensor(other, like=self))
    """Elementwise subtraction (self - other)."""
    def __rsub__(self, other): return ops.subtract(ensure_tensor(other, like=self), self)
    """Elementwise subtraction (other - self)."""

    def __mul__(self, other): return ops.multiply(self, ensure_tensor(other, like=self))
    """Elementwise multiplication (self * other)."""
    def __rmul__(self, other): return ops.multiply(ensure_tensor(other, like=self), self)
    """Elementwise multiplication (other * self)."""

    def __truediv__(self, other): return ops.divide(self, ensure_tensor(other, like=self))
    """Elementwise division (self / other)."""
    def __rtruediv__(self, other): return ops.divide(ensure_tensor(other, like=self), self)
    """Elementwise division (other / self)."""

    def __pow__(self, other): return ops.power(self, ensure_tensor(other, like=self))
    """Elementwise power (self ** other)."""
    def __rpow__(self, other): return ops.power(ensure_tensor(other, like=self), self)
    """Elementwise power (other ** self)."""

    def __abs__(self): return ops.abs(self)
    """Absolute value (self)."""
    def __neg__(self): return ops.neg(self)
    """Negative value (self)."""

    # ======================================================
    # Matrix multiplication
    # ======================================================
    def __matmul__(self, other):
        """Matrix multiplication using '@' operator."""
        return ops.matmul(self, ensure_tensor(other, like=self))

    # ======================================================
    # Comparison operators
    # ======================================================
    def __eq__(self, other):
        """Elementwise equality (==)."""
        return ops.eq(self, ensure_tensor(other, like=self))
    def __ne__(self, other):
        """Elementwise inequality (!=)."""
        return ops.ne(self, ensure_tensor(other, like=self))
    def __lt__(self, other):
        """Elementwise less-than (<)."""
        return ops.lt(self, ensure_tensor(other, like=self))
    def __le__(self, other):
        """Elementwise less-or-equal (<=)."""
        return ops.le(self, ensure_tensor(other, like=self))
    def __gt__(self, other):
        """Elementwise greater-than (>)."""
        return ops.gt(self, ensure_tensor(other, like=self))
    def __ge__(self, other):
        """Elementwise greater-or-equal (>=)."""
        return ops.ge(self, ensure_tensor(other, like=self))

    # ======================================================
    # Logical operators
    # ======================================================
    def __and__(self, other):
        """Elementwise logical AND (&)."""
        return ops.logical_and(self, ensure_tensor(other, like=self))
    def __rand__(self, other):
        """Elementwise logical AND (&)."""
        return ops.logical_and(ensure_tensor(other, like=self), self)

    def __or__(self, other):
        """Elementwise logical OR (|)."""
        return ops.logical_or(self, ensure_tensor(other, like=self))
    def __ror__(self, other):
        """Elementwise logical OR (|)."""
        return ops.logical_or(ensure_tensor(other, like=self), self)

    def __xor__(self, other):
        """Elementwise logical XOR (^)."""
        return ops.logical_xor(self, ensure_tensor(other, like=self))
    def __rxor__(self, other):
        """Elementwise logical XOR (^)."""
        return ops.logical_xor(ensure_tensor(other, like=self), self)

    def __invert__(self):
        """Elementwise logical NOT (~)."""
        return ops.logical_not(self)

    # ======================================================
    # Tensor methods: reshaping / views
    # ======================================================
    def reshape(self, *shape):
        """
        Return a tensor with the same elements in another shape.

        Args:
            *shape (int or tuple of int): Lengths of the new axes, as separate numbers or as one
                sequence. NumPy integers are accepted too. One length may be -1, which is then
                computed from the others. Without arguments the result is a scalar.

        Returns:
            Tensor: Result of ops.reshape. The elements keep their order.

        Example:
            x.reshape(2, -1)  # the same as x.reshape((2, -1))
        """
        return ops.reshape(self, shape[0] if len(shape) == 1 else shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1):
        """Flatten tensor into 1D view."""
        return ops.flatten(self, start_dim=start_dim, end_dim=end_dim)
    
    def transpose(self, *shape):
        """
        Permute the axes of the tensor.

        Args:
            *shape (int or tuple of int): Axes of this tensor in their new order, as separate
                numbers or as one tuple or list. Negative axes count from the end. Without
                arguments the order of all axes is reversed.

        Returns:
            Tensor: Result of ops.transpose. Axis i of the result is axis shape[i] of this tensor.

        Raises:
            ValueError: If an axis is missing, repeated or outside the rank of the tensor.

        Example:
            x.transpose(0, 2, 1)  # the same as x.transpose((0, 2, 1))
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return ops.transpose(self, axes=shape[0])
        return ops.transpose(self, axes=shape or None)

    @property
    def T(self):
        """Shorthand for transpose() (the order of all axes reversed)."""
        return ops.transpose(self)

    def expand(self, shape):
        """Broadcast tensor to new shape."""
        return ops.expand(self, shape)

    # ======================================================
    # Reductions / stats
    # ======================================================
    def sum(self, axis=None, keepdims=False):
        """Sum of elements over axis."""
        return ops.sum(self, axis=axis, keepdims=keepdims)
    def mean(self, axis=None, keepdims=False):
        """Mean of elements over axis."""
        return ops.mean(self, axis=axis, keepdims=keepdims)
    def max(self, axis=None, keepdims=False):
        """Maximum over axis."""
        return ops.max(self, axis=axis, keepdims=keepdims)
    def min(self, axis=None, keepdims=False):
        """Minimum over axis."""
        return ops.min(self, axis=axis, keepdims=keepdims)
    def std(self, axis=None, keepdims=False, eps=1e-8):
        """Standard deviation over axis."""
        return ops.std(self, axis=axis, keepdims=keepdims, eps=eps)
    def var(self, axis=None, keepdims=False):
        """Population variance over axis."""
        return ops.var(self, axis=axis, keepdims=keepdims)
    def logsumexp(self, axis=None, keepdims=False):
        """Log-sum-exp trick for numerical stability."""
        return ops.logsumexp(self, axis=axis, keepdims=keepdims)

    def all(self, axis=None, keepdims=False):
        """
        Test whether every element is true, i.e. not zero.

        Args:
            axis (int, sequence of int or 1-D integer array, optional): Axis or axes to reduce.
                Defaults to None, which reduces the whole tensor.
            keepdims (bool): Retain the reduced axes with length one. Defaults to False.

        Returns:
            Tensor: Boolean tensor on the same device, without gradient history.

        Raises:
            TypeError: If `axis` contains a value that is not an integer, e.g. 1.5 or True.
            ValueError: If an axis is repeated or outside the rank of the tensor.
        """
        axis = ops._reduction_axis(self, axis)
        return Tensor(self.data.all(axis=axis, keepdims=keepdims), dtype=bool, device=self.device)
    def any(self, axis=None, keepdims=False):
        """
        Test whether at least one element is true, i.e. not zero.

        Args:
            axis (int, sequence of int or 1-D integer array, optional): Axis or axes to reduce.
                Defaults to None, which reduces the whole tensor.
            keepdims (bool): Retain the reduced axes with length one. Defaults to False.

        Returns:
            Tensor: Boolean tensor on the same device, without gradient history.

        Raises:
            TypeError: If `axis` contains a value that is not an integer, e.g. 1.5 or True.
            ValueError: If an axis is repeated or outside the rank of the tensor.
        """
        axis = ops._reduction_axis(self, axis)
        return Tensor(self.data.any(axis=axis, keepdims=keepdims), dtype=bool, device=self.device)

    # ======================================================
    # Conversion / utility
    # ======================================================
    def zero_grad(self):
        """Clear grad and grad_tensor, breaking any cycle through the gradient graph."""
        self.grad = None
        self.grad_tensor = None
    def detach(self):
        """Return a copy with the same dtype, detached from the graph."""
        return Tensor(self.data, requires_grad=False, dtype=self.dtype, device=self.device)
    def item(self):
        """Return Python scalar from a 0-dim Tensor."""
        if self.size != 1:
            raise ValueError("Can only convert scalar tensor to Python number")
        return self.data.item()
    def clone(self):
        """Return a copy connected to the graph. Use `detach()` for an independent copy."""
        return self._copy(self.data.copy(), "clone")
    def numpy(self):
        """Return the NumPy array on CPU, copying the data if it lives on GPU."""
        return backend.to_device(self.data, "cpu")

    def float(self):
        """Cast to float32."""
        return self.astype('float32')
    def int(self):
        """Cast to int32."""
        return self.astype('int32')
    def astype(self, dtype, copy=True):
        """Return new Tensor with given dtype. Integer and bool results have no gradient."""
        return self._copy(self.data.astype(dtype=dtype, copy=copy), "astype")
    def _copy(self, data, name):
        """
        Wrap `data`, this tensor's converted values, as the output of operation `name`.

        A conversion that changes nothing, e.g. `astype(copy=False)` with the same dtype,
        returns the array of this tensor. Only then does the result need its own copy.

        Cloning and transfers are identity operations on values. The gradient
        returns to the source device and _parent_grads restores the source dtype.
        """
        differentiable = data.dtype.kind in "fc"
        if data is self.data:
            out = Tensor(data, dtype=data.dtype, device=self.device)
        else:
            out = Tensor._from_result(data)
        if differentiable:
            out._inherit_grad(self)
        if out.requires_grad:
            out.is_leaf = False
            out.grad_fn = name

            def _backward(grad_out):
                self._accumulate_grad(backend.to_device(grad_out, self.device))

            out._backward = _backward
            out._prev = (self,)
            out._tensor_rules = (out._prev, (lambda g, y: g.to(self.device),))
        else:
            # A copy of an operation's result is one too, also under no_grad.
            # A copy of a leaf stays a leaf.
            if self.grad_fn is not None:
                out.grad_fn = name
            if differentiable:
                _record_checkpoint_inputs(out, self)
        return out

    def register_activation_hook(self, hook_fn):
        """
        Register an activation hook, called on the output of each operation that uses this tensor.

        Args:
            hook_fn (Callable): A function that takes the output Tensor and returns a replacement or None.
                Gradients flow through the operations used to compute the replacement.
        Returns:
            The hook function (so it can be removed later if desired).
        """
        self._activation_hooks.append(hook_fn)
        return hook_fn

    def register_grad_hook(self, hook_fn):
        """
        Register a gradient hook, called once in each backward pass that reaches this tensor.

        Args:
            hook_fn (Callable): A function that takes the total gradient of the pass as an array
                (the sum over all uses of this tensor) and returns a replacement or None.
                A complex replacement makes `backward()` raise RuntimeError.
                With create_graph=True the argument is a Tensor. Return a new Tensor or
                None, as in-place changes would not be recorded in the gradient graph.
                The operations of the hook, e.g. g * 0.5, join the graph of the gradient.
        Returns:
            The hook function (so it can be removed later if desired).
        """
        self._grad_hooks.append(hook_fn)
        return hook_fn

    # ======================================================
    # Properties
    # ======================================================
    @property
    def device(self):
        """Return the device holding this tensor's data, 'cpu' or 'gpu'."""
        return backend.device_of(self.data)

    @property
    def shape(self):
        """Tensor shape as tuple."""
        return self.data.shape
    @property
    def ndim(self):
        """Number of dimensions."""
        return len(self.data.shape)
    @property
    def size(self):
        """Number of elements."""
        return self.data.size

    # ======================================================
    # Constructors
    # ======================================================
    @classmethod
    def randn(cls, shape, requires_grad=False, dtype=None):
        """Return Tensor with values from N(0,1)."""
        xp = backend.xp
        return cls(xp.random.randn(*shape), requires_grad, dtype)
    @classmethod
    def zeros(cls, shape, requires_grad=False, dtype=None):
        """Return Tensor filled with zeros."""
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return cls(xp.zeros(shape, dtype=dtype), requires_grad, dtype)
    @classmethod
    def ones(cls, shape, requires_grad=False, dtype=None):
        """Return Tensor filled with ones."""
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return cls(xp.ones(shape, dtype=dtype), requires_grad, dtype)
    @classmethod
    def full(cls, shape, fill_value, requires_grad=False, dtype=None):
        """Return Tensor filled with a scalar value."""
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return cls(xp.full(shape, fill_value, dtype=dtype), requires_grad, dtype)
    @classmethod
    def eye(cls, n, requires_grad=False, dtype=None):
        """Return identity matrix of size (n,n)."""
        xp = backend.xp
        dtype = backend.DTYPE if dtype is None else dtype
        return cls(xp.eye(n, dtype=dtype), requires_grad, dtype)

    # ======================================================
    # Device / dtype movement
    # ======================================================
    def _device_fields(self):
        """Move tensor storage with a parent module without following graph edges."""
        return ("data", "grad")

    def to(self, device=None, dtype=None):
        """Copy values to a device or dtype without changing the backend.

        Floating-point and complex copies preserve the gradient path. Integer
        and boolean copies are detached.

        Args:
            device (str, optional): 'cpu', 'gpu' or 'cuda'. Defaults to this
                tensor's device.
            dtype (str or dtype, optional): Defaults to this tensor's dtype.

        Returns:
            Tensor: A tensor of the same shape, or self if nothing changes.

        Raises:
            ValueError: If the device name is unsupported.
            ImportError: If GPU transfer requires a missing CuPy installation.
            RuntimeError: If CUDA cannot access the requested GPU.
        """
        device = self.device if device is None else backend.normalize_device(device)
        dtype = self.dtype if dtype is None else dtype
        if device == self.device and dtype == self.dtype:
            return self
        data = self.data.astype(dtype, copy=False)
        return self._copy(backend.to_device(data, device), "to")

    def cpu(self, dtype=None):
        """Return `self.to("cpu", dtype)`, keeping the current dtype by default."""
        return self.to(device='cpu', dtype=dtype)

    def cuda(self, dtype=None):
        """Return `self.to("gpu", dtype)`, keeping the current dtype by default."""
        return self.to(device='cuda', dtype=dtype)

    # ======================================================
    # Autograd
    # ======================================================
    @property
    def requires_grad(self):
        """Whether autograd tracks this tensor. Only real tensors can opt in."""
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, requires):
        if requires and self.data.dtype.kind == "c":
            raise ValueError("Complex tensors do not support autograd. Use requires_grad=False.")
        self._requires_grad = requires

    def _inherit_grad(self, *parents):
        """Keep complex operation results in the graph so backward can reject the whole path."""
        self._requires_grad = False
        if backend.is_grad_enabled():
            for parent in parents:
                if parent.requires_grad:
                    self._requires_grad = True
                    break

    def requires_grad_(self, requires=True):
        """
        Set requires_grad in-place.
        Args:
            requires (bool): Track gradients if True (default).

        Returns:
            Tensor: This tensor.

        Raises:
            ValueError: If enabling gradients on a complex tensor.
        """
        self.requires_grad = requires
        return self

    def retain_grad(self):
        """Retain grad for non-leaf tensors."""
        if not self.requires_grad:
            raise RuntimeError("Cannot retain grad on a tensor that does not require grad")
        self._retain_grad = True
        return self

    def visualize(self, mode="text", indent=0, visited=None):
        """
        Visualize the autograd graph.
        mode="text" -> prints a tree, using ASCII for streams without the Unicode arrow
        mode="graph" -> renders with Graphviz (requires graphviz installed)

        `backward()` releases the graph, so call this method first or pass retain_graph=True.
        """
        if mode == "text":
            arrow = "↳"
            try:
                arrow.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
            except UnicodeEncodeError:
                arrow = "->"
            if visited is None:
                visited = set()

            stack = [(self, indent)]
            while stack:
                t, depth = stack.pop()
                prefix = "  " * depth
                grad_info = f"requires_grad={t.requires_grad}"
                node_type = f"Tensor(shape={t.shape}, dtype={t.dtype})"

                if t.grad_fn:
                    node_type += f" <- {t.grad_fn}"

                print(f"{prefix}{node_type} [{grad_info}]")

                if t in visited:
                    print(f"{prefix}  {arrow} (already visited)")
                    continue
                visited.add(t)

                stack.extend((p, depth + 1) for p in reversed(tuple(t._prev)))

        elif mode == "graph":
            try:
                import graphviz

                dot = graphviz.Digraph()

                for t in self._topological_order():
                    label = f"{t.grad_fn or 'Leaf'}\n{t.shape}, {t.dtype}"
                    dot.node(str(id(t)), label)
                    for p in t._prev:
                        dot.edge(str(id(p)), str(id(t)))
                return dot
            except ImportError as exc:
                raise ImportError("Graphviz is not installed. Run `pip install graphviz`") from exc
        else:
            raise ValueError("mode must be 'text' or 'graph'")

    def _topological_order(self, grad_only=False, stop_at=()):
        """
        List the tensors of this tensor's graph, each one after all of its parents.

        Args:
            grad_only (bool): Leave out tensors that do not require a gradient. Defaults to False.
            stop_at (Collection[Tensor]): Include these tensors without traversing their parents.

        Returns:
            list[Tensor]: Tensors ordered from the leaves to this tensor.
        """
        topo, visited = [], set()

        # Depth-first search. An explicit stack replaces recursion, because Python's
        # recursion limit (1000 calls) is lower than the depth of many graphs.
        stack = [(self, False)]
        while stack:
            t, parents_listed = stack.pop()
            if parents_listed:
                topo.append(t)
            elif t not in visited:
                visited.add(t)
                # This entry lies below the parents on the stack, so it returns after them
                stack.append((t, True))
                if t in stop_at:
                    continue
                for p in reversed(tuple(t._prev)):
                    if p.requires_grad or not grad_only:
                        stack.append((p, False))

        return topo

    def _accumulate_grad(self, grad):
        """
        Add the contribution of one operation to this tensor's gradient.

        Operations call it for each parent in `_backward`. The sum is always a new array,
        because contributions may share memory. For example d(a + b)/da = d(a + b)/db = 1,
        so addition gives both parents the same array, and `a.grad += ...` would change
        the gradient of b as well.

        Args:
            grad (xp.ndarray): Contribution of the same shape as this tensor.
        """
        self.grad = grad if self.grad is None else self.grad + grad

    def _gradient_inputs(self):
        """Parents for path selection, excluding any shared checkpoint dispatcher."""
        return self._prev if self._dependencies is None else self._dependencies

    def _parent_grads(self, grad, needed=None):
        """
        Apply the chain rule of the operation that produced this tensor.

        Each rule receives this pass's gradient directly, so it need not capture the
        output tensor. Rules accumulate contributions in each parent's `grad` to combine
        repeated operands (e.g. both factors in x * x). Set aside earlier gradients and
        restore them even if the rule raises.

        Args:
            grad (xp.ndarray): Total gradient of this tensor, dL/d(self).
            needed (set or None): Paths selected by autograd.grad for nested passes.

        Returns:
            list[tuple[Tensor, xp.ndarray]]: Parents and their contributions dL/d(self) * d(self)/d(parent).
        """
        parents = [p for p in self._prev if p.requires_grad]
        saved = [p.grad for p in parents]
        try:
            for p in parents:
                p.grad = None
            self._backward(grad)
            # Operations compute in a common dtype, but a gradient has the dtype of its tensor
            return [(p, p.grad.astype(p.dtype, copy=False)) for p in parents if p.grad is not None]
        finally:
            for p, saved_grad in zip(parents, saved, strict=True):
                p.grad = saved_grad

    def _parent_grad_tensors(self, grad, needed, replays):
        """Apply differentiable chain rules only on paths to the requested inputs."""
        if not self._prev:
            return ()
        rules = self._tensor_rules
        if rules is None:
            raise NotImplementedError(
                f"No differentiable backward for {self.grad_fn}. Remove it from the path "
                "to the requested inputs or use create_graph=False."
            )
        if callable(rules):
            return rules(grad, self, needed)
        parents, functions = rules
        # Bind the converted operands only for a differentiable pass. Ordinary
        # training avoids allocating one closure per elementwise operand.
        if callable(functions):
            functions = functions(*parents)
        contributions = []
        for parent, rule in zip(parents, functions, strict=True):
            if parent.requires_grad and (needed is None or parent in needed):
                contribution = rule(grad, self)
                contributions.append((parent, contribution.to(dtype=parent.dtype)))
        return contributions

    def backward(self, grad=None, retain_graph=None, create_graph=False):
        """
        Backpropagate gradients through the computation graph.

        If tensor x is used by operations u_1, ..., u_n, the chain rule gives

            dL/dx = sum_i dL/du_i * du_i/dx

        The graph is visited from this tensor to the leaves, so dL/dx is complete before
        x passes it on to its parents. Leaves and tensors marked with `retain_grad()` add
        dL/dx to their `grad`, which therefore accumulates over several calls.

        By default the graph is released, even if the pass fails. Intermediate tensors that
        are not used elsewhere are freed at once, and the others keep their data and `grad`.
        A leaf has no graph, so `backward()` may be called on it any number of times.

        Args:
            grad (xp.ndarray or Tensor, optional): Gradient of L with respect to this tensor,
                of the same shape. Defaults to one, only for single-element tensors.
            retain_graph (bool, optional): Keep the graph and its intermediate results in memory for
                another backward pass, e.g. when two losses share a part of the graph.
                Defaults to create_graph.
            create_graph (bool): Also accumulate derivatives as Tensors in grad_tensor.
                Defaults to False. The array grad stays independent for optimizers.
                Both graphs stay in memory while grad_tensor exists. Call zero_grad() to
                break cycles, or use autograd.grad for penalties, which stores nothing.
                An ordinary backward clears grad_tensor wherever it accumulates.

        Raises:
            ValueError: If create_graph=True and retain_graph=False.
            NotImplementedError: If an operation has no differentiable backward.
            TypeError: If a hook returns a non-Tensor replacement with create_graph=True.
            RuntimeError: If grad is missing for a tensor with more than one element,
                its shape or device differs from that of this tensor, the gradient or
                a tracked tensor is complex, or an earlier pass released part of the graph.
                Also if a gradient hook returns a complex array. Tensors visited before
                this hook may already have their gradients.

        Example:
            >>> x = Tensor([1.0, 2.0], requires_grad=True)
            >>> loss = (x * x).sum()
            >>> loss.backward(retain_graph=True)  # x.grad = [2, 4]
            >>> loss.backward()                   # x.grad = [4, 8], the graph is released
            >>> x.zero_grad()
            >>> (x ** 3).sum().backward(create_graph=True)
            >>> x.grad_tensor.sum().backward()    # adds 6x to x.grad = 3x**2 = [3, 12]
            >>> x.grad                            # [9, 24], grad_tensor is None again
        """
        retain_graph = _retain_graph(retain_graph, create_graph)
        seed = grad
        if isinstance(grad, Tensor):
            grad = grad.data
        xp = backend.get_array_module(self.data, grad)
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("Grad must be specified for non-scalar outputs")
            grad = xp.ones_like(self.data, dtype=self.dtype)
        elif grad.shape != self.shape:
            raise RuntimeError(f"grad must have the shape of the tensor {self.shape}, got {grad.shape}")
        if not self.requires_grad:
            return

        try:
            if create_graph:
                with _gradient_mode():
                    if grad.dtype.kind == "c":
                        raise RuntimeError("Complex gradients are unsupported. Use a real gradient.")
                    if isinstance(seed, Tensor):
                        seed = seed.to(dtype=self.dtype)
                    else:
                        seed = Tensor(grad, dtype=self.dtype, device=self.device)
                    self._backpropagate(seed, create_graph=True)
            else:
                self._backpropagate(grad)
        finally:
            if not retain_graph:
                self._release_graph()

    def _release_graph(self):
        """
        Unlink the tensors of this tensor's graph from their parents and backward rules.

        Passing the gradient to the rule avoids the cycle out -> _backward -> out.
        Dropping the last reference to an unused result therefore frees its graph by
        reference counting alone. After backward, unlink the graph even if the caller
        keeps the result, freeing intermediates and rejecting another pass unless the
        caller requested retain_graph=True.
        """
        for t in self._topological_order():
            if t._prev:
                t._unlink()

    def _unlink(self):
        """Drop the parents and the backward rule of this tensor."""
        self._prev = ()
        self._tensor_rules = None
        if self._replays:
            self._replays = ()
        self._backward = _no_backward
        # Without its parents the tensor would look like the start of a graph,
        # and another pass would silently stop here.
        self._graph_released = True

    def _backpropagate(self, grad, stop_at=(), inputs=None, allow_unused=False, create_graph=False, replays=None):
        """Propagate gradients and return contributions at the given graph boundary.

        Without stop_at but with inputs, return the total gradients of the inputs instead.
        With both, inputs only select the paths and stop_at names the boundary.
        Nested passes share replays so their boundary gradients keep the same nodes.
        """
        order = self._topological_order(grad_only=True, stop_at=stop_at)
        # A released node can hide a path to an input, even with allow_unused.
        if any(t._graph_released for t in order):
            raise RuntimeError(
                "Cannot run backward through a graph that an earlier backward() released. "
                "Call the earlier backward with retain_graph=True or repeat the forward pass."
            )
        needed = None
        if inputs is not None:
            # A checkpoint dispatches all its outputs together, but each output
            # reaches only its own inputs. Trace these paths before running hooks.
            reachable = {self}
            for t in reversed(order):
                if t in reachable and t not in stop_at:
                    reachable.update(t._gradient_inputs())
            needed = set()
            results = {}
            for t in order:
                if t not in reachable:
                    continue
                if t in inputs:
                    needed.add(t)
                if t not in stop_at and any(p in needed for p in t._gradient_inputs()):
                    needed.add(t)
                    # Route the selected seeds to the shared segment.
                    if t._dependencies is not None:
                        needed.update(t._prev)
            if not allow_unused and not inputs <= needed:
                raise RuntimeError("An input was not used. Pass allow_unused=True to return None.")
            order = [t for t in order if t in needed]
        # Check before the first hook or gradient, so that a rejected pass changes neither
        if grad.dtype.kind == "c" or any(t.data.dtype.kind == "c" for t in order):
            raise RuntimeError(
                "Backward through complex tensors is unsupported. Use real inputs and intermediates."
            )
        # dL/dt of this pass only. Tensor.grad may also hold the results of earlier passes,
        # which were already propagated.
        pass_grads = {self: grad if create_graph else grad.astype(self.dtype, copy=False)}
        if create_graph and replays is None:
            replays = {}

        for t in reversed(order):
            if t in stop_at:
                # The outer pass runs hooks and stores gradients for these tensors.
                continue
            grad = pass_grads.pop(t, None)
            if grad is None:
                continue

            if t._grad_hooks and not create_graph:
                grad = grad.copy()  # a hook may modify it in place
            for hook in t._grad_hooks:
                new_grad = hook(grad)
                if new_grad is None:
                    continue
                if create_graph and not isinstance(new_grad, Tensor):
                    raise TypeError("With create_graph=True a gradient hook must return a Tensor or None.")
                array = new_grad.data if create_graph else new_grad
                if np.iscomplexobj(array):
                    # A leaf would store it, and a cast further on would drop the imaginary part
                    raise RuntimeError(
                        "A gradient hook returned a complex array. Gradients of real tensors must be real."
                    )
                grad = new_grad

            if inputs is not None:
                if t in inputs:
                    results[t] = _keep_replays(grad, replays.get(t)) if create_graph else grad
                    if not any(p in needed for p in t._gradient_inputs()):
                        continue
            elif t.is_leaf or t._retain_grad:
                # Always a new array, as other tensors may share this one
                xp = backend.get_array_module(t.data)
                if create_graph:
                    stored = _keep_replays(grad, replays.get(t)) if not stop_at else grad
                    t.grad_tensor = stored if t.grad_tensor is None else t.grad_tensor + stored
                    array = grad.data
                else:
                    if t.grad_tensor is not None:
                        t.grad_tensor = None
                    array = grad
                t.grad = xp.array(array if t.grad is None else t.grad + array)

            if create_graph:
                parents = t._parent_grad_tensors(grad, needed, replays)
                # Pass ownership along the same paths as the contributions.
                # A higher derivative may outlive the one being differentiated.
                if t._replays:
                    replays.setdefault(t, set()).update(t._replays)
                owners = replays.pop(t, None)
            else:
                parents = t._parent_grads(grad, needed)
                owners = None
            for p, contribution in parents:
                if needed is not None and p not in needed:
                    continue
                pass_grads[p] = pass_grads[p] + contribution if p in pass_grads else contribution
                if owners:
                    replays.setdefault(p, set()).update(owners)

        return pass_grads if inputs is None or stop_at else results


# ======================================================
# Deferred imports
# ======================================================
# ops and utils import Tensor, so load them after the class is defined.
from . import ops
from .utils import ensure_tensor
