import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache, partialmethod

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.backend import kernels
from .tensor import Tensor, _checkpoint_scope, _CheckpointScope, _external_inputs, _gradient_root
from .parameter import Parameter, _compute_transform, _transform_compute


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
    """Capture the device, precision and kernel choice for recomputation."""
    return (
        backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
        backend.GLOBAL_DTYPE, backend.MIXED_PRECISION, backend.CUSTOM_KERNELS,
    )

def _set_backend_settings(settings):
    """Restore the fields directly so switching scopes cannot consume a pending seed."""
    (
        backend.xp, backend.USING, backend.DTYPE, backend.C_DTYPE,
        backend.GLOBAL_DTYPE, backend.MIXED_PRECISION, backend.CUSTOM_KERNELS,
    ) = settings

@contextmanager
def _replay_backend(settings):
    """Restore forward settings only while recomputing the segment."""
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

def _checkpoint_forward(scope, fn, args, kwargs, penalty_layers):
    """Collect scalar penalties in call order, including those of nested segments."""
    scope.penalty_layers = penalty_layers
    scope.penalties = []
    scope.nested_inputs = []
    token = _checkpoint_scope.set(scope)
    try:
        out = fn(*args, **kwargs)
    finally:
        _checkpoint_scope.reset(token)
        # Each temporary tensor points to its scope. Leave no reverse references.
        penalties, nested_inputs = scope.penalties, scope.nested_inputs
        del scope.penalties, scope.penalty_layers, scope.nested_inputs

    inputs = _external_inputs(out, scope) if isinstance(out, Tensor) and out.dtype.kind in "fc" else ()
    if not penalties:
        return out, inputs, penalties, ()
    # A penalty may be the only path to a weight or even an entire branch.
    dependencies = [inputs, *(_external_inputs(p, scope) for _, p in penalties)]
    inputs = tuple(dict.fromkeys(t for group in (*dependencies, nested_inputs) for t in group))
    return out, inputs, penalties, dependencies


@dataclass(eq=False)
class _Replay:
    """Recomputed outputs shared by the live derivatives of one segment."""

    outputs: tuple

    def seeds(self, grad):
        if len(self.outputs) == 1:
            return [(self.outputs[0], grad)]
        return [(self.outputs[i], g) for i, g in grad]


class _CheckpointSegment(Tensor):
    """Expose a live replay to the outer pass so each hook sees the full sum."""

    def _live_replay(self):
        return self._replay_ref() if self._replay_ref else None

    @property
    def _prev(self):
        # With a live derivative, a path through y and a path through dy/dx
        # must reach the very same intermediates in one topological order.
        replay = self._live_replay()
        return replay.outputs if replay is not None else self._boundary

    @_prev.setter
    def _prev(self, parents):
        self._boundary = parents
        self._replay_ref = None

    def _parent_grads(self, grad, needed=None):
        replay = self._live_replay()
        return replay.seeds(grad) if replay is not None else self._backward(grad, needed)

    def _parent_grad_tensors(self, grad, needed, replays):
        replay = self._live_replay()
        if replay is None:
            contributions, replay = self._backward(grad, needed, replays)
            self._replay_ref = weakref.ref(replay)
        else:
            contributions = replay.seeds(grad)
        replays.setdefault(self, set()).add(replay)
        return contributions


class _CheckpointOutput(Tensor):
    """One result of a segment with several outputs (the return value and penalties)."""

    def __init__(self, value, segment, index, dependencies):
        super().__init__(value.data, dtype=value.dtype, device=value.device, requires_grad=True)
        self.is_leaf = False
        self.grad_fn = "checkpoint"
        self._prev = (segment,)
        self._index = index
        self._dependencies = dependencies

    def _gradient_inputs(self):
        segment, = self._prev
        replay = segment._live_replay()
        return (replay.outputs[self._index],) if replay is not None else self._dependencies

    def _unlink(self):
        self._dependencies = ()
        super()._unlink()

    def _parent_grads(self, grad, needed=None):
        # Tensor._backpropagate combines contributions with + before visiting the
        # shared segment. Concatenate lists of (output index, gradient) here:
        # shapes and dtypes may differ, and unused outputs contribute nothing.
        # This keeps the gradients local to one backward, even with retain_graph.
        return [(self._prev[0], [(self._index, grad)])]

    def _parent_grad_tensors(self, grad, needed, replays):
        # The engine skips a parent that is not needed, so it can ignore the filter here.
        return self._parent_grads(grad)


def _checkpoint_gradients(outputs, gradients, boundary, **options):
    """Seed one reverse pass with dL/dy and each dL/dp, including any loss scaling."""
    # A single root lets autograd add all paths before a shared activation's
    # hook runs. This is the VJP of (y, p1, ..., pn) without packing the arrays.
    create_graph = options.get("create_graph", False)
    root = _gradient_root(outputs, gradients, create_graph)
    return root._backpropagate(root if create_graph else root.data, stop_at=boundary, **options)


def _result_has_inputs(result, scope):
    """Look for differentiable dependencies even in shared or cyclic containers."""
    pending = [result]
    seen = set()
    while pending:
        value = pending.pop()
        if isinstance(value, Tensor):
            if _external_inputs(value, scope):
                return True
        elif isinstance(value, (tuple, list, dict)) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(value.values() if isinstance(value, dict) else value)
    return False


def _check_constant_result(out, scope, args, kwargs, has_penalties):
    """A non-Tensor cannot carry the backward node for the segment or its penalties."""
    if (has_penalties or any(isinstance(a, Tensor) and a.requires_grad for a in (*args, *kwargs.values()))
            or _result_has_inputs(out, scope)):
        raise TypeError("checkpoint(fn, ...) currently supports a single Tensor output.")


def checkpoint(fn, *args, preserve_rng_state=True, **kwargs):
    """
    Compute `fn(*args, **kwargs)` and recompute its intermediates during backward.

    Forward runs with autograd off. Each operation carries its external differentiable
    inputs forward so intermediate tensors can be freed as soon as they are unused.
    Results computed under no_grad() inside `fn` are constants, as without checkpointing.
    During backward, recomputation stops gradient propagation at those inputs. The outer
    pass combines their contributions before running hooks or visiting their parents.

    Recomputation also reads the arrays that `fn` uses (inputs, masks, indices) again, so do
    not change them before backward: operations inside `fn` cannot keep their own copies.

    Initialize lazy weights before calling checkpoint. It cannot discover layers
    inside an arbitrary callable. Random draws used only to initialize weights
    during forward would shift subsequent draws (such as dropout) during replay.

    The gradient is correct only if recomputation repeats the forward pass. For y = x * r
    with a random r, dy/dx = r, so a new draw would give the derivative of another function.
    Recomputation uses the device, precision, kernel, `autocast` and weight quantization settings
    of the forward pass, wherever `backward()` is called. Draws from `np.random` are repeated
    from a saved state. Draws from `cupy.random` are copied to host memory, e.g. 8 bytes per
    element of a dropout mask. Recording starts when LunarLearn first uses the GPU, including
    through a captured tensor, transfer or device scope. If CuPy is already seeded, recording
    starts at segment entry. CPU-only runs do not initialize CUDA. Separate generators are
    not covered.

    `backward()` rejects a graph with complex tensors before it changes any gradient. A complex
    intermediate inside `fn` is not a part of this graph, so only recomputation finds it. Other
    leaves may then already hold gradients of the interrupted pass. Clear them before another
    `backward()`.

    In training, layers inside `fn` queue their activity penalties once. Include them
    in the loss via `Module.pop_activity_penalties()` as usual. Backward recomputes
    the scalars and propagates the sum of the output and penalty contributions in
    one pass. A real number returned by an activity hook is a constant penalty.
    Keep the regularizers and layer modes unchanged until backward.

    A gradient with create_graph=True can be differentiated through the segment, e.g. for
    a gradient penalty. Its rules read the recomputed intermediates, so these stay in memory
    until the backward pass of that gradient or until it is dropped. Such a pass therefore
    saves no memory over an ordinary call and still pays for the second forward.
    Live derivatives share this replay. A later pass adds contributions through
    the output and through its derivatives before running each gradient hook.
    Replay rebuilds every path tracked in the original forward, even if an input
    has since been frozen. This can retain extra intermediates during replay.
    Each backward pass uses the current input flags to decide which gradients to compute.
    Compute gradients with create_graph=True outside checkpoint, never inside `fn`.

    Args:
        fn (callable): Function/layer to run with checkpointing.
        *args: Positional Tensor/non-Tensor arguments.
        preserve_rng_state (bool): Repeat the random draws of the forward pass and leave the
            global generators unchanged by recomputation. False saves the copies if `fn` is
            deterministic. Defaults to True.
        **kwargs: Keyword arguments.

    Returns:
        Tensor: Result with the same shape and dtype as the function output. Bool and
            integer results are detached. Other constant results pass through unchanged.

    Raises:
        TypeError: If the result is not a single Tensor and an argument requires
            gradients, a returned tensor (including in nested tuples, lists or
            dictionaries) depends on external differentiable tensors, or the
            segment collected activity penalties. Explicit no_grad() bypasses this check.
            Also raised if an activity penalty is neither a Tensor nor a real number.
        RuntimeError: If `fn` computes a gradient with create_graph=True.
            Also during backward, if recomputation uses different differentiable inputs,
            changes the output shape or activity penalties, finds a complex intermediate
            or makes different draws from CuPy's generator.
    """
    outer = _checkpoint_scope.get()
    if outer is not None and not outer.recomputing:
        # The forward pass of an outer checkpoint collects the inputs of this segment itself,
        # even under enabled_grad(), where its earlier results have inputs but no graph.
        start = len(outer.penalties)
        input_start = len(outer.nested_inputs)
        out = fn(*args, **kwargs)
        if not isinstance(out, Tensor):
            if backend.is_grad_enabled() or backend._CHECKPOINT_NO_GRAD:
                # The caller may catch TypeError and continue the outer segment.
                has_penalties = len(outer.penalties) > start
                if has_penalties:
                    del outer.penalties[start:]
                    del outer.nested_inputs[input_start:]
                _check_constant_result(out, outer, args, kwargs, has_penalties)
            return out
        if (len(outer.penalties) > start and out.dtype.kind in "fc"
                and any(_external_inputs(p, outer) for _, p in outer.penalties[start:])):
            # On replay the inner output and its penalties share one node. Even
            # if the caller discards the output, a penalty reaches all its parents.
            outer.nested_inputs.extend(_external_inputs(out, outer))
        return out
    if not backend.is_grad_enabled():
        return fn(*args, **kwargs)

    # Import here because amp imports Tensor and ops imports this module
    from lunarlearn.amp import amp
    from .ops import _suppress_activation_hooks

    autocast_settings = amp.STATE.enabled, amp.STATE.compute_dtype
    compute_transform = _compute_transform.get()
    settings = _backend_settings()
    recording = _record_rng() if preserve_rng_state else nullcontext()
    # During outer replay, an inner checkpoint sees only the remaining calls.
    # Its scalar outputs join the outer replay graph, never the public queue.
    expected = None if outer is None else outer.penalty_layers[len(outer.penalties):]
    forward_scope = _CheckpointScope(recomputing=False)
    with backend._grad_mode(False, by_checkpoint=True), recording as recorded_rng:
        out, inputs, penalties, dependencies = _checkpoint_forward(
            forward_scope, fn, args, kwargs, expected
        )

    if not isinstance(out, Tensor):
        _check_constant_result(out, forward_scope, args, kwargs, bool(penalties))
        return out

    penalty_layers = tuple(layer for layer, _ in penalties)
    if penalties:
        segment = _CheckpointSegment(0.0, device=out.device, requires_grad=bool(inputs))
        for i, (layer, value) in enumerate(penalties, start=1):
            penalty = _CheckpointOutput(value, segment, i, dependencies[i]) if dependencies[i] else value.detach()
            if outer is None:
                layer._activity_penalties.append(penalty)
            else:
                outer.penalties.append((layer, penalty))
        out_cp = _CheckpointOutput(out, segment, 0, dependencies[0]) if dependencies[0] else out.detach()
    else:
        if not inputs:
            return out.detach()
        out_cp = segment = _CheckpointSegment(out.data, dtype=out.dtype, device=out.device)
        segment._inherit_grad(*inputs)

    segment.is_leaf = False
    segment.grad_fn = "checkpoint"
    output_shape = out_cp.shape

    def _replay(grad_out, needed=None, replays=None):
        create_graph = replays is not None
        scope = _CheckpointScope(recomputing=True)
        keep_graph = False
        try:
            with backend.enabled_grad():
                # A differentiable pass suppresses hooks and AMP casts in its rules,
                # but the repeated forward needs both, like the original one.
                frozen = [t for t in inputs if not t.requires_grad]
                boundary = set(inputs)
                try:
                    # Preserve paths such as w -> w² in d(x²w²)/dx, even when w
                    # is frozen now and only unfrozen for a later derivative.
                    for t in frozen:
                        t.requires_grad = True
                    with (_replay_backend(settings), _replay_rng(recorded_rng),
                          _replay_autocast(*autocast_settings), _transform_compute(compute_transform),
                          _suppress_activation_hooks(False)):
                        re_out, re_inputs, replay, _ = _checkpoint_forward(scope, fn, args, kwargs, penalty_layers)
                    if not isinstance(re_out, Tensor):
                        raise TypeError("Recomputed output must be a Tensor.")
                    if re_out.shape != output_shape:
                        raise RuntimeError(
                            f"Checkpoint recomputed shape {re_out.shape}, expected {output_shape}."
                        )
                    if tuple(layer for layer, _ in replay) != penalty_layers:
                        raise RuntimeError("Checkpoint recomputation changed the activity penalties.")
                    if set(re_inputs) != boundary:
                        raise RuntimeError("Checkpoint recomputation used different differentiable inputs.")
                finally:
                    for t in frozen:
                        t.requires_grad = False
                options = {"create_graph": create_graph, "replays": replays}
                if needed is not None:
                    # Follow only the paths to the requested inputs. An operation without
                    # a differentiable rule outside these paths is then no error.
                    options.update(inputs=boundary & needed, allow_unused=True)
                outputs = (re_out, *(value for _, value in replay))
                if penalty_layers:
                    contributions = _checkpoint_gradients(outputs, grad_out, boundary, **options)
                elif re_out.requires_grad:
                    contributions = re_out._backpropagate(grad_out, stop_at=boundary, **options)
                else:
                    contributions = {}
                keep_graph = create_graph
                if create_graph:
                    return contributions.items(), _Replay(outputs)
                return contributions.items()
        finally:
            # Ordinary and failed passes release even side results retained by fn.
            if not keep_graph:
                scope.release_graph()

    segment._backward = _replay
    segment._prev = inputs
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


# Elements of the last axis copied together by `_pack_sample_last`. Typical L1 data caches
# have 8 to 12 ways, so 8 cache lines whose addresses map to the same set still fit at once.
# With 16, a gradient of shape (128, 32, 32, 32) took 30 times longer on an 8-way cache.
_COPY_BLOCK = 8


def _pack_sample_last(a):
    """Copy a CPU view with widely spaced elements on its last axis into C order, in blocks.

    A gradient (N, C, H, W) transposed to (C, H, W, N) is such a view. Neighbors on its
    last axis lie C*H*W elements apart. NumPy copies in the order of the result, so it
    reads one element from each of the N samples before it returns to the first one.
    Each read needs a different cache line, and when the distance is a power of two, all
    these lines compete for the same few places in the cache. They evict one another
    before their remaining elements are read, so almost every read goes to slower memory.

    A block of a few samples keeps all its lines in the cache, and each line then serves
    several consecutive positions. The values do not change, only the order of copying.

    Args:
        a (xp.ndarray): Array to copy.

    Returns:
        xp.ndarray: New C-contiguous array, or `a` itself when blocks would not help: on
            the GPU, for a contiguous array and when another axis has a larger stride.
    """
    if backend.get_array_module(a) is not np or a.flags.c_contiguous:
        return a
    # The stride of an axis with one element is never used.
    others = [abs(step) for step, size in zip(a.strides[:-1], a.shape[:-1], strict=True) if size > 1]
    if not others or abs(a.strides[-1]) <= max(others):
        return a
    out = np.empty(a.shape, dtype=a.dtype)
    for start in range(0, a.shape[-1], _COPY_BLOCK):
        block = slice(start, start + _COPY_BLOCK)
        out[..., block] = a[..., block]
    return out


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
    """Extract windows, in smaller batches of samples if memory runs out.

    This is only a safeguard. Besides its result, im2col needs a rearranged copy of its
    input on the CPU and nothing on the GPU. The retry reserves the whole result as well,
    plus the columns and the copied input of one batch. On the CPU this can be less than
    the first attempt needed. On the GPU it is always more, so the retry can succeed there
    only if memory was freed in the meantime. The sample index stays last in each row.
    """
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
    """Fold columns into images, in smaller batches of samples if memory runs out.

    This is only a safeguard. The sum is built with the sample index last, (C, ..., N), and
    exists together with its rearranged copy (N, C, ...), so col2im needs about twice the
    memory of the image. The retry reserves the whole result, plus the columns, the sum and
    the images of one batch. This can be less than the first attempt needed, so the retry can
    succeed even if no memory was freed in the meantime, unlike for im2col on the GPU. Both
    shapes are adjusted to each batch, also for transposed convolutions.
    """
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


def _window_slice(offset, stride, count):
    """Select offset, offset + stride, ..., the same kernel offset in `count` windows."""
    return slice(offset, offset + stride * (count - 1) + 1, stride)


def _cropped_slices(offset, stride, count, size):
    """Match grid indices with the output positions they reach at one kernel offset.

    Grid index i writes to offset + i*stride. Only positions inside [0, size) exist in
    the output, because a transposed convolution discards the padded border.

    Args:
        offset (int): Position reached from grid index 0, negative inside the left border.
        stride (int): Distance between the positions of neighboring grid indices.
        count (int): Number of grid indices.
        size (int): Output size on this axis.

    Returns:
        tuple[slice, slice]: Grid indices to read and output positions to update.
            Both are empty when the border covers every position.
    """
    first = max(0, -(offset // stride))                       # ceil(-offset / stride)
    last = min(count - 1, (size - 1 - offset) // stride)
    if last < first:
        return slice(0), slice(0)
    return slice(first, last + 1), _window_slice(offset + first * stride, stride, last - first + 1)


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

    out_L = (n_L - (dL * (kL - 1) + 1)) // sL + 1

    # One strided slice per kernel offset, as explained in _im2col2d_vectorized.
    X = _pack_sample_last(X.transpose(1, 2, 0))  # (m, C, L) -> (C, L, m)
    cols = xp.empty((n_C, kL, out_L, m), dtype=X.dtype)
    for ki in range(kL):
        cols[:, ki] = X[:, _window_slice(ki * dL, sL, out_L)]
    return cols.reshape(n_C * kL, out_L * m)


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

    outL = (L - (dL * (kL - 1) + 1)) // sL + 1

    # One addition per kernel offset, as explained in _col2im2d_vectorized.
    blocks = cols.reshape(C, kL, outL, m)
    total = xp.zeros((C, L, m), dtype=_scatter_sum_dtype(cols.dtype))
    for ki in range(kL):
        region = total[:, _window_slice(ki * dL, sL, outL)]
        region += blocks[:, ki]
    return total.transpose(2, 0, 1).astype(cols.dtype, order="C")  # (C, L, m) -> (m, C, L)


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

    # One addition per kernel offset, as explained in _col2im2d_vectorized.
    blocks = cols.reshape(C_out, kL, L_in, m)
    total = xp.zeros((C_out, L_out, m), dtype=_scatter_sum_dtype(cols.dtype))
    for ki in range(kL):
        grid, positions = _cropped_slices(ki * dL - pL, sL, L_in, L_out)
        region = total[:, positions]
        region += blocks[:, ki, grid]
    return total.transpose(2, 0, 1).astype(cols.dtype, order="C")  # (C, L, m) -> (m, C, L)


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

    out_H = (n_H - (dH * (kH - 1) + 1)) // sH + 1
    out_W = (n_W - (dW * (kW - 1) + 1)) // sW + 1

    # Window (h, w) reads pixel (h*sH + ki*dH, w*sW + kj*dW) at kernel offset (ki, kj).
    # For a fixed offset, all windows together read a regular grid of pixels, which is one
    # strided slice of X. So kH*kW slice copies build the columns, and no arrays with
    # the indices of every element are needed.
    #
    # The columns keep the sample on the last axis, the images on the first. Moving that axis
    # inside the loop would repeat the slow part kH*kW times on the CPU: neighboring samples
    # lie C*H*W elements apart, and at some distances they evict one another from the cache
    # (see `_pack_sample_last`). Moving it once lets every slice read whole runs of samples
    # from contiguous memory. On the GPU this is a view, and each slice copy moves the axis.
    X = _pack_sample_last(X.transpose(1, 2, 3, 0))  # (m, C, H, W) -> (C, H, W, m)
    cols = xp.empty((n_C, kH, kW, out_H, out_W, m), dtype=X.dtype)
    for ki in range(kH):
        rows = _window_slice(ki * dH, sH, out_H)
        for kj in range(kW):
            cols[:, ki, kj] = X[:, rows, _window_slice(kj * dW, sW, out_W)]
    return cols.reshape(n_C * kH * kW, out_H * out_W * m)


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
      - adds one strided slice per kernel offset
    """
    xp = backend.get_array_module(cols)
    m, C, H, W = X_shape
    kH, kW = _to_tuple(kernel_size, 2)
    sH, sW = _to_tuple(s, 2)
    dH, dW = _to_tuple(dilation, 2)

    H_out = (H - (dH * (kH - 1) + 1)) // sH + 1
    W_out = (W - (dW * (kW - 1) + 1)) // sW + 1

    dims = (m, C, H, W, kH, kW, H_out, W_out, sH, sW, dH, dW)
    if (kH * kW > 1 and kernels._window_usable(cols, dims)
            and cols.shape == (C * kH * kW, H_out * W_out * m)):
        total = xp.empty((C, H, W, m), dtype=_scatter_sum_dtype(cols.dtype))
        kernels._col2im_kernel()(cols, *dims, total)
        return total.transpose(3, 0, 1, 2).astype(cols.dtype, order="C")

    # Windows overlap, so one pixel can collect values from many columns. But for a fixed
    # kernel offset (ki, kj), different windows write to different pixels, because
    # h*sH + ki*dH and w*sW + kj*dW never repeat. Adding all columns of one offset is then
    # an ordinary addition to a strided slice, without collisions. The overlaps are summed
    # by the kH*kW successive additions, so neither `add.at` with its atomic additions
    # on the GPU nor index arrays are needed.
    #
    # The sum keeps the sample on the last axis, like the columns, so on the CPU each addition
    # reads and writes whole runs of samples in contiguous memory. Writing straight to an
    # image layout would jump C*H*W elements from one sample to the next in every addition
    # (see `_pack_sample_last` for why this is slow). The axis is moved once, after the loop.
    blocks = cols.reshape(C, kH, kW, H_out, W_out, m)
    # float16 columns are summed in the master dtype and rounded once at the end (K-645).
    total = xp.zeros((C, H, W, m), dtype=_scatter_sum_dtype(cols.dtype))
    for ki in range(kH):
        rows = _window_slice(ki * dH, sH, H_out)
        for kj in range(kW):
            # `total[...] += x` would also copy the slice onto itself. Update a view instead.
            region = total[:, rows, _window_slice(kj * dW, sW, W_out)]
            region += blocks[:, ki, kj]
    return total.transpose(3, 0, 1, 2).astype(cols.dtype, order="C")  # (C, H, W, m) -> (m, C, H, W)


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

    # Grid index (h, w) adds its patch at (h*sH + ki*dH - pH, w*sW + kj*dW - pW).
    # One addition per kernel offset has no collisions, as explained in _col2im2d_vectorized.
    blocks = cols.reshape(C_out, kH, kW, H_in, W_in, m)
    total = xp.zeros((C_out, H_out, W_out, m), dtype=_scatter_sum_dtype(cols.dtype))
    for ki in range(kH):
        grid_h, rows = _cropped_slices(ki * dH - pH, sH, H_in, H_out)
        for kj in range(kW):
            grid_w, columns = _cropped_slices(kj * dW - pW, sW, W_in, W_out)
            region = total[:, rows, columns]
            region += blocks[:, ki, kj, grid_h, grid_w]
    return total.transpose(3, 0, 1, 2).astype(cols.dtype, order="C")  # (C, H, W, m) -> (m, C, H, W)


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

    out_D = (n_D - (dD * (kD - 1) + 1)) // sD + 1
    out_H = (n_H - (dH * (kH - 1) + 1)) // sH + 1
    out_W = (n_W - (dW * (kW - 1) + 1)) // sW + 1

    # One strided slice per kernel offset, as explained in _im2col2d_vectorized.
    X = _pack_sample_last(X.transpose(1, 2, 3, 4, 0))  # (m, C, D, H, W) -> (C, D, H, W, m)
    cols = xp.empty((n_C, kD, kH, kW, out_D, out_H, out_W, m), dtype=X.dtype)
    for kd in range(kD):
        depths = _window_slice(kd * dD, sD, out_D)
        for ki in range(kH):
            rows = _window_slice(ki * dH, sH, out_H)
            for kj in range(kW):
                cols[:, kd, ki, kj] = X[:, depths, rows, _window_slice(kj * dW, sW, out_W)]
    return cols.reshape(n_C * kD * kH * kW, out_D * out_H * out_W * m)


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

    outD = (D - (dD * (kD - 1) + 1)) // sD + 1
    outH = (H - (dH * (kH - 1) + 1)) // sH + 1
    outW = (W - (dW * (kW - 1) + 1)) // sW + 1

    # One addition per kernel offset, as explained in _col2im2d_vectorized.
    blocks = cols.reshape(C, kD, kH, kW, outD, outH, outW, m)
    total = xp.zeros((C, D, H, W, m), dtype=_scatter_sum_dtype(cols.dtype))
    for kd in range(kD):
        depths = _window_slice(kd * dD, sD, outD)
        for ki in range(kH):
            rows = _window_slice(ki * dH, sH, outH)
            for kj in range(kW):
                region = total[:, depths, rows, _window_slice(kj * dW, sW, outW)]
                region += blocks[:, kd, ki, kj]
    return total.transpose(4, 0, 1, 2, 3).astype(cols.dtype, order="C")  # (C, D, H, W, m) -> (m, C, D, H, W)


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

    # One addition per kernel offset, as explained in _col2im2d_vectorized.
    blocks = cols.reshape(C_out, kD, kH, kW, D_in, H_in, W_in, m)
    total = xp.zeros((C_out, D_out, H_out, W_out, m), dtype=_scatter_sum_dtype(cols.dtype))
    for kd in range(kD):
        grid_d, depths = _cropped_slices(kd * dD - pD, sD, D_in, D_out)
        for ki in range(kH):
            grid_h, rows = _cropped_slices(ki * dH - pH, sH, H_in, H_out)
            for kj in range(kW):
                grid_w, columns = _cropped_slices(kj * dW - pW, sW, W_in, W_out)
                region = total[:, depths, rows, columns]
                region += blocks[:, kd, ki, kj, grid_d, grid_h, grid_w]
    return total.transpose(4, 0, 1, 2, 3).astype(cols.dtype, order="C")  # (C, D, H, W, m) -> (m, C, D, H, W)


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


def _linear_resize(x, axis, size, scale, align_corners, *, length=None, backward=False):
    """Interpolate one axis from size to length, or apply the transpose in backward."""
    xp = backend.get_array_module(x)
    if length is None:
        length = size * scale
    positions = xp.arange(length, dtype=xp.float64)
    if align_corners:
        # A single output samples the first input pixel (position zero).
        positions *= (size - 1) / max(length - 1, 1)
    else:
        # Keep division by the integer scale bitwise identical to the original path.
        centers = (positions + 0.5) / scale if scale is not None else (positions + 0.5) * size / length
        positions = xp.clip(centers - 0.5, 0, size - 1)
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


def _nearest_indices(xp, source, size):
    """Broadcast two index vectors to a grid with source index floor(i * n / m)."""
    rows = xp.arange(size[0]) * source[0] // size[0]
    cols = xp.arange(size[1]) * source[1] // size[1]
    return rows[:, None], cols


def upsample(x, scale_factor=None, mode="bilinear", align_corners=True, size=None):
    """Resize the two spatial axes of a channels-first array.

    Args:
        x (ndarray): Input of shape (N, C, H, W).
        scale_factor (int, optional): Positive integer multiplier for both axes.
            Defaults to 2 when size is omitted.
        mode (str): 'nearest' or 'bilinear' (default).
        align_corners (bool): Match corner pixel centers in bilinear mode (default True).
        size (pair of int, optional): Positive output height and width instead of a scale.

    Returns:
        ndarray: Shape (N, C, *size) or (N, C, H * scale_factor, W * scale_factor).

    Raises:
        ValueError: For invalid mode, scale or size, or when both size and scale are given.
    """
    xp = backend.get_array_module(x)
    height = width = None
    if size is not None:
        if scale_factor is not None:
            raise ValueError("Specify either size or scale_factor, not both.")
        if not isinstance(size, (tuple, list)) or len(size) != 2 or any(
            isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in size
        ):
            raise ValueError(f"size must contain two positive integers, got {size!r}")
        if min(x.shape[2:]) < 1:
            raise ValueError(f"Cannot resize empty spatial axes, got shape {x.shape}")
        height, width = map(int, size)
    elif scale_factor is None:
        scale_factor = 2
    elif isinstance(scale_factor, bool) or not isinstance(scale_factor, (int, np.integer)) or scale_factor < 1:
        raise ValueError(f"scale_factor must be a positive integer, got {scale_factor!r}")
    if mode == "nearest":
        if size is not None:
            rows, cols = _nearest_indices(xp, x.shape[2:], (height, width))
            return x[..., rows, cols]
        data = xp.repeat(x, scale_factor, axis=2)
        return xp.repeat(data, scale_factor, axis=3)
    if mode == "bilinear":
        data = _linear_resize(x, 2, x.shape[2], scale_factor, align_corners, length=height)
        return _linear_resize(data, 3, x.shape[3], scale_factor, align_corners, length=width)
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
