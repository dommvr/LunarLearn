from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache, partialmethod

import numpy as np

import lunarlearn.core.backend.backend as backend
from .tensor import Tensor, _checkpoint_scope, _CheckpointScope, _external_inputs
from .parameter import Parameter


def ensure_tensor(obj, dtype=None, like=None, device=None):
    """
    Ensure the input is a Tensor.
    Scalars, lists, numpy/cupy arrays get wrapped automatically.

    Args:
        obj (Tensor, Parameter or array-like): Object to wrap. A Tensor is returned unchanged
            and a Parameter is replaced with its master tensor.
        dtype (str or np.dtype, optional): Dtype of the new tensor. Defaults to the backend dtype.
        like (Tensor or Parameter, optional): Other operand of a binary operation. When
            dtype is omitted, arrays and NumPy scalars keep their own dtype. Untyped
            values use the dtype of `like` or promote to a higher numeric kind.
        device (str, optional): Device for a new tensor. A tensor or parameter
            supplied as `like` takes precedence. Existing tensors never move.

    Returns:
        Tensor: `obj` as a tensor.

    Raises:
        RuntimeError: If a CuPy array would be implicitly moved to the CPU.
    """
    if isinstance(obj, Tensor):
        return obj
    if isinstance(obj, Parameter):
        return obj.master
    if isinstance(like, (Tensor, Parameter)):
        like = ensure_tensor(like)
        device = like.device
        if dtype is None:
            if backend.is_array(obj) or isinstance(obj, np.generic):
                dtype = obj.dtype
            else:
                dtype = _operand_dtype(obj, like)
            if type(obj) is int and np.dtype(dtype).kind in "iu":
                # Integer arithmetic wraps only when the operand dtype is inferred.
                obj = np.asarray(obj).astype(dtype, copy=False)
    if device is not None and backend.device_of(obj) == "gpu" and backend.normalize_device(device) == "cpu":
        raise RuntimeError(backend._MIXED_DEVICE_ERROR)
    return Tensor(obj, dtype=dtype, device=device)

def _operand_dtype(value, tensor):
    """
    Choose the dtype of a number, list or array used in an operation with `tensor`.

    The value takes the dtype of the tensor, so 0.5 * x stays float16 for a float16 x.
    It keeps its own kind only if that is higher (bool < integer < float < complex). As in PyTorch,
    integers then become int64, e.g. in 1 - mask, and floats get the backend dtype.
    A complex literal uses complex128 for float64 and complex64 for float32 or float16
    (NumPy has no complex32). For integer and bool tensors the backend float dtype
    determines the complex precision. Explicit casts do not use these rules.
    """
    rank = {"b": 0, "u": 1, "i": 1, "f": 2}
    kind = np.asarray(value).dtype.kind
    if rank.get(kind, 3) <= rank.get(tensor.dtype.kind, 3):
        return tensor.dtype
    if kind == "c":
        precision = tensor.dtype if tensor.dtype.kind == "f" else backend.DTYPE
        return np.complex128 if precision == np.float64 else np.complex64
    return np.int64 if kind in "ui" else backend.DTYPE

def normalize_index(idx):
    if isinstance(idx, Tensor):
        arr = idx.data
        if arr.shape == ():
            if arr.dtype.kind == "b":
                return bool(arr)
            if arr.dtype.kind in "iu":
                return int(arr)
        return arr
    
    if isinstance(idx, (tuple, list)):
        return tuple(normalize_index(i) for i in idx)
    
    return idx

def promote_dtype(*dtypes):
    """
    Promote multiple dtypes to a common dtype, as PyTorch does.

    Rules:
        - The result is the smallest dtype that holds every input dtype,
          e.g. float32 and float64 give float64.
        - Integer and bool dtypes do not widen floating-point ones,
          e.g. int32 and float32 give float32.

    Args:
        *dtypes (str, np.dtype or Tensor): Dtypes or tensors whose dtypes should be promoted.

    Returns:
        str: Name of the promoted dtype (e.g. 'float32').
    """
    # Scalar types such as np.float32 also have a `dtype` attribute, but it is not a dtype
    dtype_list = [
        np.dtype(d.dtype if hasattr(d, "dtype") and not isinstance(d, type) else d)
        for d in dtypes
    ]

    # NumPy alone would promote int32 and float32 to float64
    inexact = [d for d in dtype_list if d.kind in "fc"]
    return np.result_type(*(inexact or dtype_list)).name

def unbroadcast(grad, shape):
    """
    Reduce `grad` back to `shape` (the original tensor shape before broadcasting).
    """
    # Drop leading dims that got added
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    # For broadcasted axes (dim=1), sum along that axis
    for i, dim in enumerate(shape):
        if dim == 1:
            grad = grad.sum(axis=i, keepdims=True)

    return grad

def trace_graph(tensor, depth=0, visited=None):
    """
    Print each tensor of the autograd graph once, indented below the tensor computed from it.

    Args:
        tensor (Tensor): Tensor whose graph should be printed.
        depth (int): Indentation level of `tensor`. Defaults to 0.
        visited (set, optional): Tensors to leave out. Printed tensors are added to it.
    """
    if visited is None:
        visited = set()

    # A stack instead of recursion, as deep graphs would exceed Python's recursion limit
    stack = [(tensor, depth)]
    while stack:
        t, level = stack.pop()
        if t in visited:
            continue
        visited.add(t)
        print("  " * level + f"Tensor(id={id(t)}, grad_fn={t.grad_fn}, shape={t.shape})")
        stack.extend((p, level + 1) for p in reversed(tuple(t._prev)))

def debug_topo(tensor: Tensor):
    """
    Prints the autograd graph in topological order.
    Shows each node's grad_fn and shape.
    """
    for node in tensor._topological_order():
        print(f"{node.grad_fn} -> {node.shape}")

# ======================================================
# Gradient checkpointing
# ======================================================
@cache
def _cupy_draw_log():
    """
    Build the class that stands in for CuPy's global generator during a checkpointed segment.

    NumPy can copy the state of its generator, so a recomputation starts from that copy. CuPy
    draws from a cuRAND generator, whose state cannot be read. Its seed and position would not
    be enough either. The default generator interleaves 4096 subsequences, and a float64 or
    normal draw can move some of them further than others, so no single position describes the
    state. The log therefore keeps the drawn values. They are stored in host memory, because
    checkpointing is meant to save memory on the GPU.

    Returns:
        type: Subclass of cupy.random.RandomState, created on first use as CuPy is optional.
    """
    import cupy

    class DrawLog(cupy.random.RandomState):
        """Record draws from `source`, or repeat `draws` if `source` is None."""

        def __init__(self, source, draws=()):
            # The base initializer would create another cuRAND generator
            self.source = source
            self.draws = list(draws)

        def _draw(self, name, *args, **kwargs):
            # Arguments may be arrays, which have no single truth value, so compare their text
            call = f"{name}{args}{kwargs}"
            if self.source is not None:
                values = getattr(self.source, name)(*args, **kwargs)
                self.draws.append((call, cupy.asnumpy(values)))
                return values

            while self.draws:
                recorded_call, values = self.draws.pop(0)
                if recorded_call == call:
                    return cupy.asarray(values)
                # Skip draws that are not repeated, such as the initial values of lazy weights
            raise RuntimeError(
                f"Checkpoint recomputation called cupy.random.{name} with arguments that the forward "
                "pass did not use. Make the function repeat its draws or pass preserve_rng_state=False."
            )

        def seed(self, seed=None):
            # The recorded values already follow any seed set inside the segment
            if self.source is not None:
                self.source.seed(seed)

        def shuffle(self, a):
            # Works in place, so record the permutation instead of the result
            a[:] = a[self.permutation(len(a))]

    for name, member in vars(cupy.random.RandomState).items():
        if callable(member) and not name.startswith("_") and name not in ("seed", "shuffle"):
            setattr(DrawLog, name, partialmethod(DrawLog._draw, name))
    return DrawLog

@contextmanager
def _cupy_generator(generator):
    """Make `generator` the global CuPy generator and restore the previous one on exit."""
    import cupy

    previous = cupy.random.get_random_state()
    cupy.random.set_random_state(generator)
    try:
        yield
    finally:
        cupy.random.set_random_state(previous)

@dataclass
class _RngState:
    """Generator state at segment entry, with a draw log added on first GPU use."""

    numpy_state: tuple
    seed: int
    pending: bool
    cupy_draws: list | None = None


@contextmanager
def _record_rng():
    """Record nested segments from the outside in, restoring generators in reverse order."""
    recorded = _RngState(np.random.get_state(), backend.SEED, backend._CUPY_SEED_PENDING)
    with ExitStack() as stack:
        def start_recording():
            if recorded.cupy_draws is not None:
                return
            import cupy

            log = _cupy_draw_log()(cupy.random.get_random_state())
            stack.enter_context(_cupy_generator(log))
            recorded.cupy_draws = log.draws

        if not recorded.pending:
            # CuPy is already active. A direct random draw may precede any tensor operation.
            start_recording()
        else:
            # A transfer, device scope or captured GPU tensor may activate CuPy later.
            recorders = backend._gpu_recorders
            token = recorders.set((*recorders.get(), start_recording))
            stack.callback(recorders.reset, token)
        yield recorded

@contextmanager
def _replay_rng(recorded):
    """
    Repeat the recorded draws in this block without changing the global generators.

    Args:
        recorded (_RngState or None): Result of `_record_rng`. None draws new values.
    """
    if recorded is None:
        yield
        return

    if recorded.cupy_draws:
        # Apply the caller's seed once before replaying draws. An empty log can
        # belong to a CPU-only segment and must not consume a pending GPU seed.
        backend._apply_pending_seed()
    current_seed = backend.SEED, backend._CUPY_SEED_PENDING
    current_state = np.random.get_state()
    try:
        np.random.set_state(recorded.numpy_state)
        backend.SEED, backend._CUPY_SEED_PENDING = recorded.seed, recorded.pending
        if recorded.cupy_draws is None:
            yield
        else:
            with _cupy_generator(_cupy_draw_log()(None, recorded.cupy_draws)):
                yield
    finally:
        backend.SEED, backend._CUPY_SEED_PENDING = current_seed
        np.random.set_state(current_state)

def _backend_settings():
    """Capture the device and precision fields managed by _BackendScope."""
    return (
        backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
        backend.GLOBAL_DTYPE, backend.MIXED_PRECISION,
    )

def _set_backend_settings(settings):
    """Restore the fields directly so switching scopes cannot consume a pending seed."""
    (
        backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
        backend.GLOBAL_DTYPE, backend.MIXED_PRECISION,
    ) = settings

@contextmanager
def _replay_backend(settings):
    """Use the forward device and precision only while recomputing the segment."""
    previous = _backend_settings()
    try:
        _set_backend_settings(settings)
        yield
    finally:
        _set_backend_settings(previous)

@contextmanager
def _replay_autocast(enabled, compute_dtype):
    """
    Apply the casting policy of the forward pass in this block.

    `amp.autocast` does not fit here, because leaving the outermost one also decides whether
    later losses are scaled. Recomputation is not a new forward pass, so it must not affect that.

    Args:
        enabled (bool): Whether operations cast their operands.
        compute_dtype (dtype or None): Dtype override of FP16-safe operations.
    """
    # Import here because amp imports Tensor
    from lunarlearn.amp import amp

    state = amp.STATE
    previous = state.enabled, state.compute_dtype
    state.enabled, state.compute_dtype = enabled, compute_dtype
    state.depth += 1  # an autocast inside the segment stays nested, as in the forward pass
    try:
        yield
    finally:
        state.depth -= 1
        state.enabled, state.compute_dtype = previous

def _checkpoint_forward(scope, fn, args, kwargs):
    """Run fn in the given scope and find the differentiable tensors it reads from the outer graph."""
    token = _checkpoint_scope.set(scope)
    try:
        out = fn(*args, **kwargs)
    finally:
        _checkpoint_scope.reset(token)

    if not isinstance(out, Tensor) or out.dtype.kind not in "fc":
        return out, ()

    # Positional arguments, keyword arguments and captured parameters can all be
    # dependencies of the same checkpoint.
    return out, _external_inputs(out, scope)

def checkpoint(fn, *args, preserve_rng_state=True, **kwargs):
    """
    Compute `fn(*args, **kwargs)` and recompute its intermediates during backward.

    Forward runs with autograd off. Each operation carries its external differentiable
    inputs forward so intermediate tensors can be freed as soon as they are unused.
    Results computed under no_grad() inside `fn` are constants, as without checkpointing.
    During backward, recomputation stops gradient propagation at those inputs. The outer
    pass combines their contributions before running hooks or visiting their parents.

    Initialize lazy weights before calling checkpoint. It cannot discover layers
    inside an arbitrary callable. Random draws used only to initialize weights
    during forward would shift subsequent draws (such as dropout) during replay.

    The gradient is correct only if recomputation repeats the forward pass. For y = x * r
    with a random r, dy/dx = r, so a new draw would give the derivative of another function.
    Recomputation uses the device, precision and `autocast` settings of the forward pass,
    wherever `backward()` is called. Draws from `np.random` are repeated
    from a saved state. Draws from `cupy.random` are copied to host memory, e.g. 8 bytes per
    element of a dropout mask. Recording starts when LunarLearn first uses the GPU, including
    through a captured tensor, transfer or device scope. If CuPy is already seeded, recording
    starts at segment entry. CPU-only runs do not initialize CUDA. Separate generators are
    not covered.

    `backward()` rejects a graph with complex tensors before it changes any gradient. A complex
    intermediate inside `fn` is not a part of this graph, so only recomputation finds it. Other
    leaves may then already hold gradients of the interrupted pass. Clear them before another
    `backward()`.

    Activity penalties (`activity_regularizer`) of layers inside `fn` are not supported until
    F8 (D-008, D-136). The forward pass builds no graph for them, and recomputation comes after
    the loss. Such a layer raises NotImplementedError in training mode, and recomputation
    adds no penalty. A penalty on the output of the whole segment, e.g. on a `CheckpointBlock`,
    works.

    Args:
        fn (callable): Function/layer to run with checkpointing.
        *args: Positional Tensor/non-Tensor arguments.
        preserve_rng_state (bool): Repeat the random draws of the forward pass and leave the
            global generators unchanged by recomputation. False saves the copies if `fn` is
            deterministic. Defaults to True.
        **kwargs: Keyword arguments.

    Returns:
        Tensor: Result with the same shape and dtype as the function output. Bool and
            integer results are detached.

    Raises:
        TypeError: If the function returns a non-Tensor during differentiation.
        RuntimeError: During backward, if recomputation uses different differentiable inputs,
            changes the output shape, finds a complex intermediate or makes different draws
            from CuPy's generator.
        NotImplementedError: In the forward pass, from a layer with an `activity_regularizer`
            in training mode inside `fn`.
    """
    outer = _checkpoint_scope.get()
    if not backend.is_grad_enabled() or (outer is not None and not outer.recomputing):
        # The forward pass of an outer checkpoint collects the inputs of this segment itself,
        # even under enabled_grad(), where its earlier results have inputs but no graph.
        return fn(*args, **kwargs)

    # Import here because amp imports Tensor
    from lunarlearn.amp import amp

    autocast_settings = amp.STATE.enabled, amp.STATE.compute_dtype
    settings = _backend_settings()
    recording = _record_rng() if preserve_rng_state else nullcontext()
    with backend._grad_mode(False, by_checkpoint=True), recording as recorded_rng:
        out, inputs = _checkpoint_forward(_CheckpointScope(recomputing=False), fn, args, kwargs)

    if not isinstance(out, Tensor):
        if any(isinstance(a, Tensor) and a.requires_grad for a in (*args, *kwargs.values())):
            raise TypeError("checkpoint(fn, ...) currently supports a single Tensor output.")
        return out

    if not inputs:
        return out.detach()

    out_cp = Tensor(out.data, dtype=out.dtype, device=out.device)
    out_cp._inherit_grad(*inputs)
    out_cp.is_leaf = False
    out_cp.grad_fn = "checkpoint"
    output_shape = out_cp.shape

    def _backward(grad_out):
        scope = _CheckpointScope(recomputing=True)
        try:
            with backend.enabled_grad():
                with _replay_backend(settings), _replay_rng(recorded_rng), _replay_autocast(*autocast_settings):
                    re_out, re_inputs = _checkpoint_forward(scope, fn, args, kwargs)
                if not isinstance(re_out, Tensor):
                    raise TypeError("Recomputed output must be a Tensor.")
                if re_out.shape != output_shape:
                    raise RuntimeError(
                        f"Checkpoint recomputed shape {re_out.shape}, expected {output_shape}."
                    )
                boundary = {t for t in inputs if t.requires_grad}
                if set(re_inputs) != boundary:
                    raise RuntimeError("Checkpoint recomputation used different differentiable inputs.")
                if re_out.requires_grad:
                    contributions = re_out._backpropagate(grad_out, stop_at=boundary)
                    for parent, contribution in contributions.items():
                        parent._accumulate_grad(contribution)
        finally:
            # Another pass recomputes the segment, so this graph is never reused, also if fn
            # raised halfway. The outer backward() releases only its own graph, which ends
            # at the boundary.
            scope.release_graph()

    out_cp._backward = _backward
    out_cp._prev = inputs
    return out_cp


def _to_tuple(x, dim, *, name="value", minimum=None):
    """Expand a spatial option, optionally checking layer arguments before conversion."""
    if isinstance(x, (int, np.integer)):
        values = (x,) * dim
    elif isinstance(x, (tuple, list)) and len(x) == dim:
        values = x
    else:
        raise ValueError(f"{name} must be an int or tuple/list of length {dim}, got {x!r}")

    if minimum is not None and any(
        not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < minimum
        for v in values
    ):
        raise ValueError(f"{name} must contain only integers >= {minimum}, got {x!r}")
    return tuple(int(v) for v in values)


def _window_padding(kernel_size, dilation, padding):
    """Return (left, right) per axis for a window or its transpose's crop origin."""
    if padding != "same":
        return tuple((p, p) for p in _to_tuple(padding, len(kernel_size)))

    widths = []
    for k, d in zip(kernel_size, dilation, strict=True):
        total = d * (k - 1)
        left = total // 2
        widths.append((left, total - left))
    return tuple(widths)


def _window_geometry(spatial, kernel_size, strides, padding, dilation=1):
    """Return spatial padding pairs and output sizes for convolution or pooling."""
    dim = len(spatial)
    kernel = _to_tuple(kernel_size, dim)
    stride = _to_tuple(strides, dim)
    dilation = _to_tuple(dilation, dim)
    widths = _window_padding(kernel, dilation, padding)
    output = []
    for n, k, s, d, (left, right) in zip(spatial, kernel, stride, dilation, widths, strict=True):
        effective = d * (k - 1) + 1
        # With 'same', left + right = effective - 1, giving ceil(n / s).
        output.append((n + left + right - effective) // s + 1)
    return widths, tuple(output)


def _prod(xs):
    p = 1
    for v in xs:
        p *= int(v)
    return int(p)


def _scatter_sum_dtype(dtype):
    """Return the dtype in which to accumulate repeated indices for a buffer of `dtype`.

    A float16 buffer (`backend.C_DTYPE`, used under AMP) accumulates in the master
    dtype `backend.DTYPE`. The caller casts the finished sum back once. Other dtypes
    accumulate directly.

    Args:
        dtype (np.dtype): Dtype of the result.

    Returns:
        np.dtype: Dtype for the buffer passed to `add.at`.
    """
    # Accuracy: float16 has 11 significant bits, so 2048 + 1 rounds back to 2048 and
    # a sum of thousands of ones stops growing. Partial sums can also overflow.
    # Speed: float16 atomic additions to the same address queue up on the GPU. The
    # backward pass of an embedding with text-like IDs was about 200 times slower
    # in float16 than in float32 (K-645).
    return np.dtype(backend.DTYPE if dtype == backend.C_DTYPE else dtype)


def _scatter_add_flat(dst_flat, flat_idx, vals):
    """Add vals to dst_flat in place at flat_idx, rounding a float16 sum only once."""
    xp = backend.get_array_module(dst_flat, flat_idx, vals)
    total = dst_flat.astype(_scatter_sum_dtype(dst_flat.dtype), copy=False)
    # Repeated indices represent overlapping windows on both CPU and GPU.
    xp.add.at(total, flat_idx, vals)
    if total is not dst_flat:
        dst_flat[...] = total


def _halve_on_memory_error(run, m):
    """Call run(batch_size), halving the batch after each MemoryError."""
    batch, first_error = m, None
    while True:
        try:
            return run(batch)
        except MemoryError as error:
            # The traceback would keep the failed attempt's arrays alive.
            error = error.with_traceback(None)
            first_error = error if first_error is None else first_error
        # Retry outside the except block, when those arrays are already free.
        if batch <= 1:
            raise first_error
        batch = (batch + 1) // 2


def _im2col_batched(vectorized, X, kernel_size, s, dilation):
    """Extract windows in batches, keeping the sample index last in each row."""
    m = X.shape[0]

    def run(batch):
        if batch == m:
            return vectorized(X, kernel_size, s, dilation)

        xp = backend.get_array_module(X)
        dim = X.ndim - 2
        kernel = _to_tuple(kernel_size, dim)
        stride = _to_tuple(s, dim)
        dilations = _to_tuple(dilation, dim)
        rows = X.shape[1] * _prod(kernel)
        positions = _prod(
            (size - (d * (k - 1) + 1)) // step + 1
            for size, k, d, step in zip(X.shape[2:], kernel, dilations, stride, strict=True)
        )
        # Reserve the contiguous output before temporary arrays fragment the pool.
        result = xp.empty((rows, positions, m), dtype=X.dtype)
        for start in range(0, m, batch):
            end = min(start + batch, m)
            cols = vectorized(X[start:end], kernel_size, s, dilation)
            result[:, :, start:end] = cols.reshape(rows, positions, end - start)
            del cols
        return result.reshape(rows, positions * m)

    return _halve_on_memory_error(run, m)


def _col2im_batched(vectorized, cols, input_shape, kernel_size, s, dilation, output_shape=None, padding=0):
    """Fold columns in batches, adjusting both shapes for transposed convolutions."""
    m = input_shape[0]

    def fold(data, shape, target):
        if target is None:
            return vectorized(data, shape, kernel_size, s, dilation)
        return vectorized(data, shape, kernel_size, s, target, padding, dilation)

    def run(batch):
        if batch == m:
            return fold(cols, input_shape, output_shape)

        xp = backend.get_array_module(cols)
        result = xp.empty(input_shape if output_shape is None else output_shape, dtype=cols.dtype)
        positions = cols.shape[1] // m
        for start in range(0, m, batch):
            end = min(start + batch, m)
            shape = (end - start, *input_shape[1:])
            target = None if output_shape is None else (end - start, *output_shape[1:])
            chunk = _slice_col_batch(cols, positions, m, start, end)
            images = fold(chunk, shape, target)
            result[start:end] = images
            del chunk, images
        return result

    return _halve_on_memory_error(run, m)


def _slice_col_batch(cols, positions, m, start, end):
    """Select samples [start, end) at every position and flatten the columns."""
    rows = cols.shape[0]
    cols = cols.reshape(rows, positions, m)
    return cols[:, :, start:end].reshape(rows, positions * (end - start))


# -------------------------
# 1D
# -------------------------
def _im2col1d_vectorized(X, kernel_size, s, dilation=1):
    xp = backend.get_array_module(X)
    # X: (m, C, L)
    m, n_C, n_L = X.shape
    (kL,) = _to_tuple(kernel_size, 1)
    (sL,) = _to_tuple(s, 1)
    (dL,) = _to_tuple(dilation, 1)

    eff_kL = dL * (kL - 1) + 1
    out_L = (n_L - eff_kL) // sL + 1

    i0 = xp.tile(xp.arange(kL) * dL, n_C)                 # (C*kL,)
    i1 = sL * xp.arange(out_L)                            # (out_L,)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)            # (C*kL, out_L)

    k = xp.repeat(xp.arange(n_C), kL).reshape(-1, 1)      # (C*kL, 1)

    k = k.astype(xp.int32)
    i = i.astype(xp.int32)

    cols = X[:, k, i]                                     # (m, C*kL, out_L)
    cols = cols.transpose(1, 2, 0).reshape(n_C * kL, -1)  # (C*kL, m*out_L)
    return cols


def im2col1d(X, kernel_size, s, dilation=1):
    return _im2col_batched(_im2col1d_vectorized, X, kernel_size, s, dilation)


def im2col1d_grouped(X, kernel_size, s, groups, dilation=1):
    """
    X: (m, C, L)
    Returns:
      cols shape (C/group * kL * groups, out_L * m)
    """
    xp = backend.get_array_module(X)
    m, C, L = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    gc = C // groups
    cols_list = []
    for g in range(groups):
        start = g * gc
        end = (g + 1) * gc
        Xg = X[:, start:end, :]
        cols_list.append(im2col1d(Xg, kernel_size, s, dilation))
    return xp.concatenate(cols_list, axis=0)


def _col2im1d_vectorized(cols, X_shape, kernel_size, s, dilation=1):
    """
    Channel-first col2im1d: X_shape = (m, C, L)
    cols shape (C*kL, outL*m)
    """
    xp = backend.get_array_module(cols)
    m, C, L = X_shape
    (kL,) = _to_tuple(kernel_size, 1)
    (sL,) = _to_tuple(s, 1)
    (dL,) = _to_tuple(dilation, 1)

    eff_kL = dL * (kL - 1) + 1
    outL = (L - eff_kL) // sL + 1

    # indices like im2col1d
    i0 = xp.tile(xp.arange(kL) * dL, C)                  # (C*kL,)
    i1 = sL * xp.arange(outL)                             # (outL,)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)            # (C*kL, outL)
    k = xp.repeat(xp.arange(C), kL).reshape(-1, 1)        # (C*kL, 1)

    # reshape cols to (m, C*kL, outL)
    cols_r = cols.reshape(C * kL, outL, m).transpose(2, 0, 1)  # (m, C*kL, outL)

    # Flatten scatter indices into X_flat
    batch_idx = xp.repeat(xp.arange(m), i.size)           # m * (C*kL*outL)

    k_idx = xp.tile(xp.tile(k, (1, outL)).ravel(), m)     # repeated per batch
    i_idx = xp.tile(i, (m, 1)).ravel()

    batch_idx = batch_idx.astype(xp.int32)
    k_idx = k_idx.astype(xp.int32)
    i_idx = i_idx.astype(xp.int32)

    vals = cols_r.ravel()
    flat_idx = xp.ravel_multi_index((batch_idx, k_idx, i_idx), X_shape)

    X_flat = xp.zeros(m * C * L, dtype=cols.dtype)
    _scatter_add_flat(X_flat, flat_idx, vals)

    return X_flat.reshape(X_shape)


def col2im1d(cols, X_shape, kernel_size, s, dilation=1):
    return _col2im_batched(_col2im1d_vectorized, cols, X_shape, kernel_size, s, dilation)


def col2im1d_grouped(cols, X_shape, kernel_size, s, groups, dilation=1):
    xp = backend.get_array_module(cols)
    m, C, L = X_shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    gc = C // groups
    rows_per_group = cols.shape[0] // groups

    X = xp.zeros(X_shape, dtype=cols.dtype)
    for g in range(groups):
        rs = g * rows_per_group
        re = (g + 1) * rows_per_group
        cs = g * gc
        ce = (g + 1) * gc
        cols_g = cols[rs:re, :]
        X[:, cs:ce, :] += col2im1d(cols_g, (m, gc, L), kernel_size, s, dilation)
    return X


def _im2col_transpose1d_vectorized(X, kernel_size, s, output_shape, padding=0, dilation=1):
    # X: (m, C, L) -> (C, L*m) with batch last (consistent with your reshape conventions)
    m, C, L = X.shape
    cols = X.transpose(1, 2, 0).reshape(C, -1)
    return cols


def im2col_transpose1d(X, kernel_size, s, output_shape, padding=0, dilation=1):
    return _im2col_transpose1d_vectorized(X, kernel_size, s, output_shape, padding, dilation)


def im2col_transpose1d_grouped(X, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(X)
    m, C, L = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")
    gc = C // groups
    cols_list = []
    for g in range(groups):
        cs, ce = g * gc, (g + 1) * gc
        cols_list.append(im2col_transpose1d(X[:, cs:ce, :], kernel_size, s, output_shape, padding, dilation))
    return xp.concatenate(cols_list, axis=0)


def _col2im_transpose1d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    """
    input_shape : (m, C_in, L_in)   (only m and L_in are used)
    output_shape: (m, C_out, L_out)
    cols shape  : (C_out*kL, L_in*m)
    returns     : (m, C_out, L_out)
    """
    xp = backend.get_array_module(cols)
    m, _, L_in = input_shape
    m2, C_out, L_out = output_shape
    if m2 != m:
        raise ValueError("output_shape batch must match input_shape batch")

    (kL,) = _to_tuple(kernel_size, 1)
    (sL,) = _to_tuple(s, 1)
    (pL,) = _to_tuple(padding, 1)
    (dL,) = _to_tuple(dilation, 1)

    # indices
    # kernel offsets
    i0 = xp.arange(kL) * dL                                # (kL,)
    # input positions
    x1 = xp.arange(L_in) * sL - pL                         # (L_in,)
    i = i0.reshape(-1, 1) + x1.reshape(1, -1)              # (kL, L_in)

    # replicate for channels
    i_full = xp.tile(i, (C_out, 1))                        # (C_out*kL, L_in)
    c = xp.repeat(xp.arange(C_out), kL).reshape(-1, 1)      # (C_out*kL, 1)

    rows = C_out * kL
    patches = L_in

    cols_r = cols.reshape(rows, patches, m).transpose(2, 0, 1)  # (m, rows, patches)
    vals = cols_r.ravel()

    # build indices in the same ravel order: batch -> row -> patch
    row_patch = xp.tile(c, (1, patches)).ravel()            # (rows*patches,)
    c_idx = xp.tile(row_patch, m)                           # (m*rows*patches,)

    i_idx = xp.tile(i_full.ravel(), m)                      # (m*rows*patches,)
    b_idx = xp.repeat(xp.arange(m), rows * patches)

    # mask valid
    valid = (i_idx >= 0) & (i_idx < L_out)
    if valid.ndim != 0:
        b_idx = b_idx[valid]
        c_idx = c_idx[valid]
        i_idx = i_idx[valid]
        vals  = vals[valid]

    b_idx = b_idx.astype(xp.int32)
    c_idx = c_idx.astype(xp.int32)
    i_idx = i_idx.astype(xp.int32)

    flat_idx = xp.ravel_multi_index((b_idx, c_idx, i_idx), output_shape)

    out_flat = xp.zeros(_prod(output_shape), dtype=cols.dtype)
    _scatter_add_flat(out_flat, flat_idx, vals)
    return out_flat.reshape(output_shape)


def col2im_transpose1d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    return _col2im_batched(
        _col2im_transpose1d_vectorized, cols, input_shape, kernel_size, s, dilation, output_shape, padding
    )


def col2im_transpose1d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, C_out, L_out = output_shape
    if C_out % groups != 0:
        raise ValueError(f"Output channels ({C_out}) must be divisible by groups ({groups})")
    (kL,) = _to_tuple(kernel_size, 1)
    Cout_g = C_out // groups
    rows_per_group = Cout_g * kL

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for g in range(groups):
        rs, re = g * rows_per_group, (g + 1) * rows_per_group
        cs, ce = g * Cout_g, (g + 1) * Cout_g
        cols_g = cols[rs:re, :]
        out[:, cs:ce, :] = col2im_transpose1d(cols_g, input_shape, kernel_size, s, (m, Cout_g, L_out), padding, dilation)
    return out


# -------------------------
# 2D
# -------------------------
def _im2col2d_vectorized(X, kernel_size, s, dilation=1):
    xp = backend.get_array_module(X)
    # X: (m, C, H, W)
    m, n_C, n_H, n_W = X.shape
    kH, kW = _to_tuple(kernel_size, 2)
    sH, sW = _to_tuple(s, 2)
    dH, dW = _to_tuple(dilation, 2)

    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    out_H = (n_H - eff_kH) // sH + 1
    out_W = (n_W - eff_kW) // sW + 1
    outN = out_H * out_W

    # Same index generation pattern as your original, generalized to tuple stride
    i0 = xp.repeat(xp.arange(kH) * dH, kW)          # (kH*kW,)
    i0 = xp.tile(i0, n_C)                            # (C*kH*kW,)
    i1 = sH * xp.repeat(xp.arange(out_H), out_W)     # (outN,)

    j0 = xp.tile(xp.arange(kW) * dW, kH * n_C)       # (C*kH*kW,)
    j1 = sW * xp.tile(xp.arange(out_W), out_H)       # (outN,)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)        # (C*kH*kW, outN)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)        # (C*kH*kW, outN)
    k = xp.repeat(xp.arange(n_C), kH * kW).reshape(-1, 1)  # (C*kH*kW, 1)

    k = k.astype(xp.int32)
    i = i.astype(xp.int32)
    j = j.astype(xp.int32)

    cols = X[:, k, i, j]                              # (m, C*kH*kW, outN)
    cols = cols.transpose(1, 2, 0).reshape(n_C * kH * kW, -1)  # (C*kH*kW, m*outN)
    return cols


def im2col2d(X, kernel_size, s, dilation=1):
    return _im2col_batched(_im2col2d_vectorized, X, kernel_size, s, dilation)


def im2col2d_grouped(X, kernel_size, s, groups, dilation=1):
    """
    Group-aware im2col.

    Args:
        X: Input tensor (m, C, H, W)
        f: kernel size
        s: stride
        groups: number of groups (C must be divisible by groups)

    Returns:
        cols: im2col output with shape (C/group * f * f * groups, H_out * W_out * m)
    """
    xp = backend.get_array_module(X)
    m, C, H, W = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    group_channels = C // groups
    cols_list = []

    # Split channel dimension and process each group
    for g in range(groups):
        start = g * group_channels
        end = (g + 1) * group_channels
        X_group = X[:, start:end, :, :]  # slice channels for this group
        cols_group = im2col2d(X_group, kernel_size, s, dilation)
        cols_list.append(cols_group)

    # Concatenate along the first dimension (channel*k*k axis)
    cols = xp.concatenate(cols_list, axis=0)
    return cols


def _col2im2d_vectorized(cols, X_shape, kernel_size, s, dilation=1):
    """
    Channel-first col2im2d: X_shape = (m, C, H, W)
    cols shape: (C*kH*kW, H_out*W_out*m)
    Consistent with col2im1d/col2im3d:
      - supports tuple/int stride
      - supports tuple/int dilation
      - uses effective kernel sizes
      - clean scatter-add indexing
    """
    xp = backend.get_array_module(cols)
    m, C, H, W = X_shape
    kH, kW = _to_tuple(kernel_size, 2)
    sH, sW = _to_tuple(s, 2)
    dH, dW = _to_tuple(dilation, 2)

    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    H_out = (H - eff_kH) // sH + 1
    W_out = (W - eff_kW) // sW + 1
    outN = H_out * W_out

    # Same index generation scheme as im2col (generalized for tuple stride)
    i0 = xp.repeat(xp.arange(kH) * dH, kW)             # (kH*kW,)
    i0 = xp.tile(i0, C)                                # (C*kH*kW,)
    i1 = sH * xp.repeat(xp.arange(H_out), W_out)        # (outN,)

    j0 = xp.tile(xp.arange(kW) * dW, kH * C)            # (C*kH*kW,)
    j1 = sW * xp.tile(xp.arange(W_out), H_out)          # (outN,)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)           # (C*kH*kW, outN)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)           # (C*kH*kW, outN)
    k = xp.repeat(xp.arange(C), kH * kW).reshape(-1, 1)  # (C*kH*kW, 1)

    # Reshape cols -> (m, rows, outN)
    rows = C * kH * kW
    cols_r = cols.reshape(rows, outN, m).transpose(2, 0, 1)  # (m, rows, outN)

    # Build flat scatter indices
    batch_idx = xp.repeat(xp.arange(m), i.size)               # m * (rows*outN)

    k_idx = xp.tile(xp.tile(k, (1, outN)).ravel(), m)         # (m*rows*outN,)
    i_idx = xp.tile(i, (m, 1)).ravel()
    j_idx = xp.tile(j, (m, 1)).ravel()

    batch_idx = batch_idx.astype(xp.int32)
    k_idx = k_idx.astype(xp.int32)
    i_idx = i_idx.astype(xp.int32)
    j_idx = j_idx.astype(xp.int32)

    vals = cols_r.ravel()
    flat_idx = xp.ravel_multi_index((batch_idx, k_idx, i_idx, j_idx), X_shape)

    X_flat = xp.zeros(m * C * H * W, dtype=cols.dtype)
    _scatter_add_flat(X_flat, flat_idx, vals)
    return X_flat.reshape(X_shape)


def col2im2d(cols, X_shape, kernel_size, s, dilation=1):
    return _col2im_batched(_col2im2d_vectorized, cols, X_shape, kernel_size, s, dilation)


def col2im2d_grouped(cols, X_shape, kernel_size, s, groups, dilation=1):
    """
    Group-aware col2im.

    Args:
        cols: im2col-style matrix from grouped convolution
        X_shape: original input shape (m, C, H, W)
        f: kernel size
        s: stride
        groups: number of groups

    Returns:
        X_reconstructed: Reconstructed input tensor (m, C, H, W)
    """
    xp = backend.get_array_module(cols)
    m, C, H, W = X_shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    group_channels = C // groups
    cols_per_group = cols.shape[0] // groups

    X_reconstructed = xp.zeros(X_shape, dtype=cols.dtype)

    # Split cols and scatter for each group
    for g in range(groups):
        start_cols = g * cols_per_group
        end_cols = (g + 1) * cols_per_group
        start_ch = g * group_channels
        end_ch = (g + 1) * group_channels

        cols_group = cols[start_cols:end_cols, :]
        X_reconstructed[:, start_ch:end_ch, :, :] += col2im2d(cols_group, (m, group_channels, H, W), kernel_size, s, dilation)

    return X_reconstructed


def _im2col_transpose2d_vectorized(X, kernel_size, s, output_shape, padding=0, dilation=1):
    # X: (m, C, H, W) -> (C, H*W*m)
    m, C, H, W = X.shape
    cols = X.transpose(1, 2, 3, 0).reshape(C, -1)
    return cols


def im2col_transpose2d(X, kernel_size, s, output_shape, padding=0, dilation=1):
    return _im2col_transpose2d_vectorized(X, kernel_size, s, output_shape, padding, dilation)
    

def im2col_transpose2d_grouped(X, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(X)
    m, C, H, W = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")
    gc = C // groups
    cols_list = []
    for g in range(groups):
        cs, ce = g * gc, (g + 1) * gc
        cols_list.append(im2col_transpose2d(X[:, cs:ce, :, :], kernel_size, s, output_shape, padding, dilation))
    return xp.concatenate(cols_list, axis=0)


def _col2im_transpose2d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    """
    input_shape : (m, C_in, H_in, W_in)
    output_shape: (m, C_out, H_out, W_out)
    cols shape  : (C_out*kH*kW, (H_in*W_in)*m)
    returns     : (m, C_out, H_out, W_out)
    """
    xp = backend.get_array_module(cols)
    m, _, H_in, W_in = input_shape
    m2, C_out, H_out, W_out = output_shape
    if m2 != m:
        raise ValueError("output_shape batch must match input_shape batch")

    kH, kW = _to_tuple(kernel_size, 2)
    sH, sW = _to_tuple(s, 2)
    pH, pW = _to_tuple(padding, 2)
    dH, dW = _to_tuple(dilation, 2)

    # kernel offsets
    i0 = xp.repeat(xp.arange(kH) * dH, kW)                  # (kH*kW,)
    j0 = xp.tile(xp.arange(kW) * dW, kH)                    # (kH*kW,)

    # input positions (flattened)
    h_in = xp.repeat(xp.arange(H_in), W_in)                 # (H_in*W_in,)
    w_in = xp.tile(xp.arange(W_in), H_in)                   # (H_in*W_in,)

    i1 = h_in * sH - pH
    j1 = w_in * sW - pW

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)               # (kH*kW, patches)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)               # (kH*kW, patches)

    kK = kH * kW
    patches = H_in * W_in
    rows = C_out * kK

    # replicate for channels
    i_full = xp.tile(i, (C_out, 1))                         # (rows, patches)
    j_full = xp.tile(j, (C_out, 1))                         # (rows, patches)
    c = xp.repeat(xp.arange(C_out), kK).reshape(-1, 1)       # (rows, 1)

    cols_r = cols.reshape(rows, patches, m).transpose(2, 0, 1)  # (m, rows, patches)
    vals = cols_r.ravel()

    row_patch_c = xp.tile(c, (1, patches)).ravel()           # (rows*patches,)
    c_idx = xp.tile(row_patch_c, m)

    i_idx = xp.tile(i_full.ravel(), m)
    j_idx = xp.tile(j_full.ravel(), m)
    b_idx = xp.repeat(xp.arange(m), rows * patches)

    valid = (i_idx >= 0) & (i_idx < H_out) & (j_idx >= 0) & (j_idx < W_out)
    if valid.ndim != 0:
        b_idx = b_idx[valid]
        c_idx = c_idx[valid]
        i_idx = i_idx[valid]
        j_idx = j_idx[valid]
        vals  = vals[valid]

    b_idx = b_idx.astype(xp.int32)
    c_idx = c_idx.astype(xp.int32)
    i_idx = i_idx.astype(xp.int32)
    j_idx = j_idx.astype(xp.int32)

    flat_idx = xp.ravel_multi_index((b_idx, c_idx, i_idx, j_idx), output_shape)

    out_flat = xp.zeros(_prod(output_shape), dtype=cols.dtype)
    _scatter_add_flat(out_flat, flat_idx, vals)
    return out_flat.reshape(output_shape)


def col2im_transpose2d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    return _col2im_batched(
        _col2im_transpose2d_vectorized, cols, input_shape, kernel_size, s, dilation, output_shape, padding
    )


def col2im_transpose2d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, C_out, H_out, W_out = output_shape
    if C_out % groups != 0:
        raise ValueError(f"Output channels ({C_out}) must be divisible by groups ({groups})")
    kH, kW = _to_tuple(kernel_size, 2)
    Cout_g = C_out // groups
    rows_per_group = Cout_g * (kH * kW)

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for g in range(groups):
        rs, re = g * rows_per_group, (g + 1) * rows_per_group
        cs, ce = g * Cout_g, (g + 1) * Cout_g
        cols_g = cols[rs:re, :]
        out[:, cs:ce, :, :] = col2im_transpose2d(cols_g, input_shape, kernel_size, s, (m, Cout_g, H_out, W_out), padding, dilation)
    return out


# -------------------------
# 3D
# -------------------------
def _im2col3d_vectorized(X, kernel_size, s, dilation=1):
    xp = backend.get_array_module(X)
    # X: (m, C, D, H, W)
    m, n_C, n_D, n_H, n_W = X.shape

    kD, kH, kW = _to_tuple(kernel_size, 3)
    sD, sH, sW = _to_tuple(s, 3)
    dD, dH, dW = _to_tuple(dilation, 3)

    eff_kD = dD * (kD - 1) + 1
    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    out_D = (n_D - eff_kD) // sD + 1
    out_H = (n_H - eff_kH) // sH + 1
    out_W = (n_W - eff_kW) // sW + 1

    # Kernel offsets (per channel)
    # Build (kD*kH*kW,) offsets, then tile over channels
    d0 = xp.repeat(xp.arange(kD) * dD, kH * kW)                  # (kD*kH*kW,)
    h0 = xp.tile(xp.repeat(xp.arange(kH) * dH, kW), kD)          # (kD*kH*kW,)
    w0 = xp.tile(xp.arange(kW) * dW, kD * kH)                    # (kD*kH*kW,)

    d0 = xp.tile(d0, n_C)                                        # (C*kD*kH*kW,)
    h0 = xp.tile(h0, n_C)
    w0 = xp.tile(w0, n_C)

    # Output positions
    d1 = sD * xp.repeat(xp.arange(out_D), out_H * out_W)         # (out_D*out_H*out_W,)
    h1 = sH * xp.tile(xp.repeat(xp.arange(out_H), out_W), out_D)
    w1 = sW * xp.tile(xp.arange(out_W), out_D * out_H)

    dd = d0.reshape(-1, 1) + d1.reshape(1, -1)                   # (C*kD*kH*kW, outN)
    hh = h0.reshape(-1, 1) + h1.reshape(1, -1)
    ww = w0.reshape(-1, 1) + w1.reshape(1, -1)

    k = xp.repeat(xp.arange(n_C), kD * kH * kW).reshape(-1, 1)   # (C*kD*kH*kW, 1)

    k = k.astype(xp.int32)
    dd = dd.astype(xp.int32)
    hh = hh.astype(xp.int32)
    ww = ww.astype(xp.int32)

    # Fancy indexing: result (m, C*kD*kH*kW, outN)
    cols = X[:, k, dd, hh, ww]
    cols = cols.transpose(1, 2, 0).reshape(n_C * kD * kH * kW, -1)  # (C*kD*kH*kW, m*outN)
    return cols


def im2col3d(X, kernel_size, s, dilation=1):
    return _im2col_batched(_im2col3d_vectorized, X, kernel_size, s, dilation)


def im2col3d_grouped(X, kernel_size, s, groups, dilation=1):
    """
    X: (m, C, D, H, W)
    Returns:
      cols shape (C/group * kD*kH*kW * groups, out_D*out_H*out_W * m)
    """
    xp = backend.get_array_module(X)
    m, C, D, H, W = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    gc = C // groups
    cols_list = []
    for g in range(groups):
        start = g * gc
        end = (g + 1) * gc
        Xg = X[:, start:end, :, :, :]
        cols_list.append(im2col3d(Xg, kernel_size, s, dilation))
    return xp.concatenate(cols_list, axis=0)


def _col2im3d_vectorized(cols, X_shape, kernel_size, s, dilation=1):
    """
    Channel-first col2im3d: X_shape = (m, C, D, H, W)
    cols shape (C*kD*kH*kW, outD*outH*outW*m)
    """
    xp = backend.get_array_module(cols)
    m, C, D, H, W = X_shape
    kD, kH, kW = _to_tuple(kernel_size, 3)
    sD, sH, sW = _to_tuple(s, 3)
    dD, dH, dW = _to_tuple(dilation, 3)

    eff_kD = dD * (kD - 1) + 1
    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    outD = (D - eff_kD) // sD + 1
    outH = (H - eff_kH) // sH + 1
    outW = (W - eff_kW) // sW + 1
    outN = outD * outH * outW

    # same indices as im2col3d
    d0 = xp.repeat(xp.arange(kD) * dD, kH * kW)
    h0 = xp.tile(xp.repeat(xp.arange(kH) * dH, kW), kD)
    w0 = xp.tile(xp.arange(kW) * dW, kD * kH)

    d0 = xp.tile(d0, C)
    h0 = xp.tile(h0, C)
    w0 = xp.tile(w0, C)

    d1 = sD * xp.repeat(xp.arange(outD), outH * outW)
    h1 = sH * xp.tile(xp.repeat(xp.arange(outH), outW), outD)
    w1 = sW * xp.tile(xp.arange(outW), outD * outH)

    dd = d0.reshape(-1, 1) + d1.reshape(1, -1)          # (C*kD*kH*kW, outN)
    hh = h0.reshape(-1, 1) + h1.reshape(1, -1)
    ww = w0.reshape(-1, 1) + w1.reshape(1, -1)
    k = xp.repeat(xp.arange(C), kD * kH * kW).reshape(-1, 1)

    cols_r = cols.reshape(C * kD * kH * kW, outN, m).transpose(2, 0, 1)  # (m, rows, outN)

    batch_idx = xp.repeat(xp.arange(m), dd.size)
    k_idx = xp.tile(xp.tile(k, (1, outN)).ravel(), m)
    d_idx = xp.tile(dd, (m, 1)).ravel()
    h_idx = xp.tile(hh, (m, 1)).ravel()
    w_idx = xp.tile(ww, (m, 1)).ravel()

    batch_idx = batch_idx.astype(xp.int32)
    k_idx = k_idx.astype(xp.int32)
    d_idx = d_idx.astype(xp.int32)
    h_idx = h_idx.astype(xp.int32)
    w_idx = w_idx.astype(xp.int32)

    vals = cols_r.ravel()
    flat_idx = xp.ravel_multi_index((batch_idx, k_idx, d_idx, h_idx, w_idx), X_shape)

    X_flat = xp.zeros(m * C * D * H * W, dtype=cols.dtype)
    _scatter_add_flat(X_flat, flat_idx, vals)
    return X_flat.reshape(X_shape)


def col2im3d(cols, X_shape, kernel_size, s, dilation=1):
    return _col2im_batched(_col2im3d_vectorized, cols, X_shape, kernel_size, s, dilation)


def col2im3d_grouped(cols, X_shape, kernel_size, s, groups, dilation=1):
    xp = backend.get_array_module(cols)
    m, C, D, H, W = X_shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")

    gc = C // groups
    rows_per_group = cols.shape[0] // groups

    X = xp.zeros(X_shape, dtype=cols.dtype)
    for g in range(groups):
        rs = g * rows_per_group
        re = (g + 1) * rows_per_group
        cs = g * gc
        ce = (g + 1) * gc
        cols_g = cols[rs:re, :]
        X[:, cs:ce, :, :, :] += col2im3d(cols_g, (m, gc, D, H, W), kernel_size, s, dilation)
    return X


def _im2col_transpose3d_vectorized(X, kernel_size, s, output_shape, padding=0, dilation=1):
    # X: (m, C, D, H, W) -> (C, D*H*W*m)
    m, C, D, H, W = X.shape
    cols = X.transpose(1, 2, 3, 4, 0).reshape(C, -1)
    return cols


def im2col_transpose3d(X, kernel_size, s, output_shape, padding=0, dilation=1):
    return _im2col_transpose3d_vectorized(X, kernel_size, s, output_shape, padding, dilation)


def im2col_transpose3d_grouped(X, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(X)
    m, C, D, H, W = X.shape
    if C % groups != 0:
        raise ValueError(f"Number of channels ({C}) must be divisible by groups ({groups})")
    gc = C // groups
    cols_list = []
    for g in range(groups):
        cs, ce = g * gc, (g + 1) * gc
        cols_list.append(im2col_transpose3d(X[:, cs:ce, :, :, :], kernel_size, s, output_shape, padding, dilation))
    return xp.concatenate(cols_list, axis=0)


def _col2im_transpose3d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    """
    input_shape : (m, C_in, D_in, H_in, W_in)
    output_shape: (m, C_out, D_out, H_out, W_out)
    cols shape  : (C_out*kD*kH*kW, (D_in*H_in*W_in)*m)
    returns     : (m, C_out, D_out, H_out, W_out)
    """
    xp = backend.get_array_module(cols)
    m, _, D_in, H_in, W_in = input_shape
    m2, C_out, D_out, H_out, W_out = output_shape
    if m2 != m:
        raise ValueError("output_shape batch must match input_shape batch")

    kD, kH, kW = _to_tuple(kernel_size, 3)
    sD, sH, sW = _to_tuple(s, 3)
    pD, pH, pW = _to_tuple(padding, 3)
    dD, dH, dW = _to_tuple(dilation, 3)

    # kernel offsets
    d0 = xp.repeat(xp.arange(kD) * dD, kH * kW)                     # (kD*kH*kW,)
    h0 = xp.tile(xp.repeat(xp.arange(kH) * dH, kW), kD)             # (kD*kH*kW,)
    w0 = xp.tile(xp.arange(kW) * dW, kD * kH)                       # (kD*kH*kW,)

    # input positions (flattened)
    # order: d major, then h, then w
    d_in = xp.repeat(xp.arange(D_in), H_in * W_in)
    h_in = xp.tile(xp.repeat(xp.arange(H_in), W_in), D_in)
    w_in = xp.tile(xp.arange(W_in), D_in * H_in)

    d1 = d_in * sD - pD
    h1 = h_in * sH - pH
    w1 = w_in * sW - pW

    dd = d0.reshape(-1, 1) + d1.reshape(1, -1)                      # (kK, patches)
    hh = h0.reshape(-1, 1) + h1.reshape(1, -1)
    ww = w0.reshape(-1, 1) + w1.reshape(1, -1)

    kK = kD * kH * kW
    patches = D_in * H_in * W_in
    rows = C_out * kK

    dd_full = xp.tile(dd, (C_out, 1))
    hh_full = xp.tile(hh, (C_out, 1))
    ww_full = xp.tile(ww, (C_out, 1))
    c = xp.repeat(xp.arange(C_out), kK).reshape(-1, 1)

    cols_r = cols.reshape(rows, patches, m).transpose(2, 0, 1)      # (m, rows, patches)
    vals = cols_r.ravel()

    row_patch_c = xp.tile(c, (1, patches)).ravel()
    c_idx = xp.tile(row_patch_c, m)

    d_idx = xp.tile(dd_full.ravel(), m)
    h_idx = xp.tile(hh_full.ravel(), m)
    w_idx = xp.tile(ww_full.ravel(), m)
    b_idx = xp.repeat(xp.arange(m), rows * patches)

    valid = (
        (d_idx >= 0) & (d_idx < D_out) &
        (h_idx >= 0) & (h_idx < H_out) &
        (w_idx >= 0) & (w_idx < W_out)
    )
    if valid.ndim != 0:
        b_idx = b_idx[valid]
        c_idx = c_idx[valid]
        d_idx = d_idx[valid]
        h_idx = h_idx[valid]
        w_idx = w_idx[valid]
        vals  = vals[valid]

    b_idx = b_idx.astype(xp.int32)
    c_idx = c_idx.astype(xp.int32)
    d_idx = d_idx.astype(xp.int32)
    h_idx = h_idx.astype(xp.int32)
    w_idx = w_idx.astype(xp.int32)

    flat_idx = xp.ravel_multi_index((b_idx, c_idx, d_idx, h_idx, w_idx), output_shape)

    out_flat = xp.zeros(_prod(output_shape), dtype=cols.dtype)
    _scatter_add_flat(out_flat, flat_idx, vals)
    return out_flat.reshape(output_shape)


def col2im_transpose3d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    return _col2im_batched(
        _col2im_transpose3d_vectorized, cols, input_shape, kernel_size, s, dilation, output_shape, padding
    )


def col2im_transpose3d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, C_out, D_out, H_out, W_out = output_shape
    if C_out % groups != 0:
        raise ValueError(f"Output channels ({C_out}) must be divisible by groups ({groups})")
    kD, kH, kW = _to_tuple(kernel_size, 3)
    Cout_g = C_out // groups
    rows_per_group = Cout_g * (kD * kH * kW)

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for g in range(groups):
        rs, re = g * rows_per_group, (g + 1) * rows_per_group
        cs, ce = g * Cout_g, (g + 1) * Cout_g
        cols_g = cols[rs:re, :]
        out[:, cs:ce, :, :, :] = col2im_transpose3d(cols_g, input_shape, kernel_size, s, (m, Cout_g, D_out, H_out, W_out), padding, dilation)
    return out


# -------------------------
# Dispatcher
# -------------------------
def _validate_window(spatial, kernel_size, dilation):
    """Check that at least one full window fits before dispatching to a fallback."""
    kernel = _to_tuple(kernel_size, len(spatial))
    dilation = _to_tuple(dilation, len(spatial))
    effective = tuple(d * (k - 1) + 1 for k, d in zip(kernel, dilation, strict=True))
    if any(window > size for window, size in zip(effective, spatial, strict=True)):
        raise ValueError(f"Effective window {effective} must fit image size {spatial}")


def _normalize_groups(groups):
    """Use a Python integer for channel counts and slice indices."""
    if isinstance(groups, bool) or not isinstance(groups, (int, np.integer)) or groups < 1:
        raise ValueError(f"groups must be a positive integer, got {groups!r}")
    return int(groups)


def im2col(X, kernel_size, s, dilation=1, groups=1):
    """
    Extract 1D, 2D or 3D windows as columns, stacking channel groups by row.

    Args:
        X (ndarray): Input of shape (N, C, *spatial).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        ndarray: Shape (C * prod(kernel_size), prod(grid) * N), batch index last.

    Raises:
        ValueError: If the input rank or channel grouping is invalid, or the
            dilated window exceeds the input size on any spatial axis.
    """
    groups = _normalize_groups(groups)
    _validate_window(X.shape[2:], kernel_size, dilation)

    if X.ndim == 3:
        if groups == 1:
            return im2col1d(X, kernel_size, s, dilation)
        return im2col1d_grouped(X, kernel_size, s, groups, dilation)

    if X.ndim == 4:
        if groups == 1:
            return im2col2d(X, kernel_size, s, dilation)
        return im2col2d_grouped(X, kernel_size, s, groups, dilation)

    if X.ndim == 5:
        if groups == 1:
            return im2col3d(X, kernel_size, s, dilation)
        return im2col3d_grouped(X, kernel_size, s, groups, dilation)

    raise ValueError(f"Unsupported X.ndim={X.ndim}. Expected 3, 4, or 5.")


def col2im(cols, X_shape, kernel_size, s, dilation=1, groups=1):
    """
    Sum overlapping 1D, 2D or 3D windows in the row order used by im2col.

    Args:
        cols (ndarray): Windows of shape (C * prod(kernel_size), prod(grid) * N).
        X_shape (tuple): Target shape (N, C, *spatial).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        ndarray: Array of shape X_shape with contributions summed at each position.

    Raises:
        ValueError: If the target rank or channel grouping is invalid, or the
            dilated window exceeds the target size on any spatial axis.
    """
    groups = _normalize_groups(groups)
    _validate_window(X_shape[2:], kernel_size, dilation)

    ndim = len(X_shape)
    if ndim == 3:
        if groups == 1:
            return col2im1d(cols, X_shape, kernel_size, s, dilation)
        return col2im1d_grouped(cols, X_shape, kernel_size, s, groups, dilation)

    if ndim == 4:
        if groups == 1:
            return col2im2d(cols, X_shape, kernel_size, s, dilation)
        return col2im2d_grouped(cols, X_shape, kernel_size, s, groups, dilation)

    if ndim == 5:
        if groups == 1:
            return col2im3d(cols, X_shape, kernel_size, s, dilation)
        return col2im3d_grouped(cols, X_shape, kernel_size, s, groups, dilation)

    raise ValueError(f"Unsupported X_shape rank {ndim}. Expected 3, 4, or 5.")


def im2col_transpose(X, kernel_size, s, output_shape, padding=0, dilation=1, groups=1):
    """
    Flatten a 1D, 2D or 3D input grid for transposed convolution.
    Window geometry and output shape only affect the subsequent scatter.

    Args:
        X (ndarray): Input of shape (N, C_in, *grid).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        output_shape (tuple): Target shape (N, C_out, *spatial).
        padding (int or tuple): Border removed from each side, default 0.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        ndarray: Shape (C_in, prod(grid) * N), batch index last.

    Raises:
        ValueError: If the input rank is outside 3–5 or groups is not a
            positive integer dividing C_in.
    """
    groups = _normalize_groups(groups)

    if X.ndim == 3:
        if groups == 1:
            return im2col_transpose1d(X, kernel_size, s, output_shape, padding, dilation)
        return im2col_transpose1d_grouped(X, kernel_size, s, output_shape, groups, padding, dilation)

    if X.ndim == 4:
        if groups == 1:
            return im2col_transpose2d(X, kernel_size, s, output_shape, padding, dilation)
        return im2col_transpose2d_grouped(X, kernel_size, s, output_shape, groups, padding, dilation)

    if X.ndim == 5:
        if groups == 1:
            return im2col_transpose3d(X, kernel_size, s, output_shape, padding, dilation)
        return im2col_transpose3d_grouped(X, kernel_size, s, output_shape, groups, padding, dilation)

    raise ValueError(f"Unsupported X.ndim={X.ndim}. Expected 3, 4, or 5.")


def col2im_transpose(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1, groups=1):
    """
    Scatter weighted windows for a 1D, 2D or 3D transposed convolution.

    Args:
        cols (ndarray): Shape (C_out * prod(kernel_size), prod(grid) * N).
        input_shape (tuple): Input shape (N, C_in, *grid).
        kernel_size (int or tuple): Window size per spatial axis.
        s (int or tuple): Stride between windows.
        output_shape (tuple): Target shape (N, C_out, *spatial).
        padding (int or tuple): Border removed from each side, default 0.
        dilation (int or tuple): Spacing within windows, default 1.
        groups (int or np.integer): Number of channel groups, default 1.

    Returns:
        ndarray: Shape output_shape, summing overlapping contributions.

    Raises:
        ValueError: If the input rank is outside 3–5 or groups is not a
            positive integer dividing C_out.
    """
    groups = _normalize_groups(groups)

    ndim = len(input_shape)
    if ndim == 3:
        if groups == 1:
            return col2im_transpose1d(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
        return col2im_transpose1d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding, dilation)

    if ndim == 4:
        if groups == 1:
            return col2im_transpose2d(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
        return col2im_transpose2d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding, dilation)

    if ndim == 5:
        if groups == 1:
            return col2im_transpose3d(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
        return col2im_transpose3d_grouped(cols, input_shape, kernel_size, s, output_shape, groups, padding, dilation)

    raise ValueError(f"Unsupported input_shape rank {ndim}. Expected 3, 4, or 5.")


def _im2col_transpose_grad(dout, input_shape, kernel_size, s, padding, dilation, groups):
    """Gather the upstream gradient at the 1D, 2D or 3D scatter positions."""
    xp = backend.get_array_module(dout)
    grid = input_shape[2:]
    dim = len(grid)
    kernel = _to_tuple(kernel_size, dim)
    stride = _to_tuple(s, dim)
    dilation = _to_tuple(dilation, dim)
    padding = _to_tuple(padding, dim)

    # The scatter at grid index i and kernel offset j writes to i*s + j*d - p.
    # Pad the discarded positions with zero and extract exactly the input grid.
    widths = [(0, 0), (0, 0)]
    region = []
    axes = zip(grid, kernel, stride, dilation, padding, dout.shape[2:], strict=True)
    for n, k, step, d, p, size in axes:
        extent = (n - 1) * step + (k - 1) * d + 1
        widths.append((p, max(0, extent - p - size)))
        region.append(slice(0, extent))
    padded = xp.pad(dout, widths)
    return im2col(padded[(..., *region)], kernel, stride, dilation, groups)


def im2col_transpose_grad_from_dout_2d(dout, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    """Gather gradients for the 2D transposed-convolution column layout.

    Args:
        dout (ndarray): Gradient of shape (N, C_out, H_out, W_out).
        input_shape (tuple): Input shape (N, C_in, H_in, W_in).
        kernel_size (int or tuple): Spatial extent of a window.
        s (int or tuple): Stride between windows.
        output_shape (tuple): Shape of the transposed-convolution output.
        padding (int or tuple): Border removed from each side, default 0.
        dilation (int or tuple): Spacing within windows, default 1.

    Returns:
        ndarray: Shape (C_out * kH * kW, H_in * W_in * N).

    Raises:
        ValueError: If the input and output batch sizes differ.
    """
    if input_shape[0] != output_shape[0]:
        raise ValueError(f"Expected output batch size {input_shape[0]}, got {output_shape[0]}")
    return _im2col_transpose_grad(dout, input_shape, kernel_size, s, padding, dilation, groups=1)


def _linear_resize(x, axis, size, scale, align_corners, *, backward=False):
    """Apply one axis of bilinear interpolation or its transpose."""
    xp = backend.get_array_module(x)
    length = size * scale
    positions = xp.arange(length, dtype=xp.float64)
    if align_corners:
        positions *= (size - 1) / max(length - 1, 1)
    else:
        # Half-pixel centers extend the edge pixels beyond the image.
        positions = xp.clip((positions + 0.5) / scale - 0.5, 0, size - 1)
    left = positions.astype(xp.int64)
    right = xp.minimum(left + 1, size - 1)
    weight = (positions - left).astype(xp.result_type(x.dtype, xp.float32))

    values = xp.moveaxis(x, axis, -1)
    if backward:
        # Every output contributes to its two neighbors with the forward weights.
        result = xp.zeros((*values.shape[:-1], size), dtype=_scatter_sum_dtype(x.dtype))
        xp.add.at(result, (..., left), values * (1 - weight))
        xp.add.at(result, (..., right), values * weight)
        result = result.astype(x.dtype, copy=False)
    else:
        result = values[..., left] * (1 - weight) + values[..., right] * weight
    return xp.moveaxis(result, -1, axis)


def upsample(x, scale_factor, mode, align_corners):
    """Enlarge the two spatial axes of a channels-first array.

    Args:
        x (ndarray): Input of shape (N, C, H, W).
        scale_factor (int): Positive integer multiplier for both axes.
        mode (str): 'nearest' or 'bilinear'.
        align_corners (bool): Match corner pixel centers in bilinear mode.

    Returns:
        ndarray: Shape (N, C, H * scale_factor, W * scale_factor).

    Raises:
        ValueError: If the mode or scale factor is invalid.
    """
    xp = backend.get_array_module(x)
    if not isinstance(scale_factor, (int, np.integer)) or scale_factor < 1:
        raise ValueError(f"scale_factor must be a positive integer, got {scale_factor!r}")
    if mode == "nearest":
        data = xp.repeat(x, scale_factor, axis=2)
        return xp.repeat(data, scale_factor, axis=3)
    if mode == "bilinear":
        data = _linear_resize(x, 2, x.shape[2], scale_factor, align_corners)
        return _linear_resize(data, 3, x.shape[3], scale_factor, align_corners)
    raise ValueError(f"mode must be 'bilinear' or 'nearest', got {mode!r}")

class RecurrentDropout:
    """
    Recurrent dropout with fixed mask across timesteps.

    Training returns h * Bernoulli(keep_prob) / keep_prob with a single
    mask per sequence. Evaluation returns h unchanged.

    Args:
        mask_shape (tuple[int, ...]): Shape of one hidden state, including batch.
        keep_prob (float): Probability of retaining a unit in (0, 1].
        training (bool): Enable dropout (default True).

    Raises:
        ValueError: If keep_prob is outside (0, 1].

    Usage:
        dropout = RecurrentDropout((batch_size, hidden_size), keep_prob, training=True)
        for t in range(T):
            h = dropout(h)  # same mask every step
    """
    def __init__(self, mask_shape: tuple[int, ...], keep_prob: float, training: bool = True):
        from lunarlearn.amp import amp

        if not 0 < keep_prob <= 1:
            raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")

        xp = backend.xp
        self.training = training
        dtype = backend.DTYPE
        if amp.STATE.enabled:
            dtype = backend.C_DTYPE if amp.STATE.compute_dtype is None else amp.STATE.compute_dtype

        if self.training and keep_prob < 1:
            mask = (xp.random.rand(*mask_shape) < keep_prob).astype(dtype)
            mask = Tensor(mask, requires_grad=False, dtype=dtype)

            # Scaling factor
            scale = Tensor(1.0 / keep_prob, requires_grad=False, dtype=dtype)
        else:
            mask = None
            scale = None

        self.mask = mask
        self.scale = scale

    def __call__(self, a: Tensor):
        if self.mask is not None:
            return a * self.mask * self.scale
        else:
            return a
