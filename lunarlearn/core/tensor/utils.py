import numpy as np

import lunarlearn.core.backend.backend as backend
from .tensor import Tensor, _checkpoint_scope
from .parameter import Parameter
from . import ops

SAFE_FACTOR = backend.SAFE_FACTOR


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
    It keeps its own kind only if that is higher (bool < integer < float). As in PyTorch,
    integers then become int64, e.g. in 1 - mask, and floats get the backend dtype.
    """
    rank = {"b": 0, "u": 1, "i": 1, "f": 2}
    kind = np.asarray(value).dtype.kind
    if rank.get(kind, 3) <= rank.get(tensor.dtype.kind, 3):
        return tensor.dtype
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

def _checkpoint_forward(fn, args, kwargs):
    """Run fn and find the differentiable tensors it reads from the outer graph."""
    scope = object()
    token = _checkpoint_scope.set(scope)
    try:
        out = fn(*args, **kwargs)
    finally:
        _checkpoint_scope.reset(token)

    if not isinstance(out, Tensor) or out.dtype.kind not in "fc":
        return out, ()

    # Stop at tensors created outside fn. Positional arguments, keyword arguments
    # and captured parameters can all be dependencies of the same checkpoint.
    inputs, seen = [], set()
    stack = [out]
    while stack:
        tensor = stack.pop()
        if tensor in seen:
            continue
        seen.add(tensor)
        if getattr(tensor, "_checkpoint_scope", None) is scope:
            # Recomputation builds a graph. No-grad results carry only external inputs.
            if tensor.requires_grad and tensor._prev:
                dependencies = tuple(tensor._prev)
            else:
                dependencies = tensor._checkpoint_inputs
            stack.extend(reversed(dependencies))
        elif tensor.requires_grad:
            inputs.append(tensor)
    return out, tuple(inputs)

def checkpoint(fn, *args, **kwargs):
    """
    Compute `fn(*args, **kwargs)` and recompute its intermediates during backward.

    Forward runs under no_grad(). Each operation carries its external differentiable
    inputs forward so intermediate tensors can be freed as soon as they are unused.
    During backward, recomputation stops gradient propagation at those inputs. The outer
    pass combines their contributions before running hooks or visiting their parents.

    Args:
        fn (callable): Function/layer to run with checkpointing.
        *args: Positional Tensor/non-Tensor arguments.
        **kwargs: Keyword arguments.

    Returns:
        Tensor: Result with the same shape and dtype as the function output. Bool and
            integer results are detached.

    Raises:
        TypeError: If the function returns a non-Tensor during differentiation.
        RuntimeError: If recomputation uses different differentiable inputs.
    """
    if not backend.is_grad_enabled():
        return fn(*args, **kwargs)

    with backend.no_grad():
        out, inputs = _checkpoint_forward(fn, args, kwargs)

    if not isinstance(out, Tensor):
        if any(isinstance(a, Tensor) and a.requires_grad for a in (*args, *kwargs.values())):
            raise TypeError("checkpoint(fn, ...) currently supports a single Tensor output.")
        return out

    if not inputs:
        return out.detach()

    out_cp = Tensor(out.data, requires_grad=True, dtype=out.dtype, device=out.device)
    out_cp.is_leaf = False
    out_cp.grad_fn = "checkpoint"

    def _backward():
        with backend.enabled_grad():
            re_out, re_inputs = _checkpoint_forward(fn, args, kwargs)
            if not isinstance(re_out, Tensor):
                raise TypeError("Recomputed output must be a Tensor.")
            if re_out.shape != out_cp.shape:
                raise RuntimeError(
                    f"Checkpoint recomputed shape {re_out.shape}, expected {out_cp.shape}."
                )
            boundary = {t for t in inputs if t.requires_grad}
            if set(re_inputs) != boundary:
                raise RuntimeError("Checkpoint recomputation used different differentiable inputs.")
            if re_out.requires_grad:
                for parent, contribution in re_out._backpropagate(out_cp.grad, stop_at=boundary).items():
                    parent._accumulate_grad(contribution)

    out_cp._backward = _backward
    out_cp._prev = inputs
    return out_cp


def _to_tuple(x, dim):
    if isinstance(x, (int, np.integer)):
        return (int(x),) * dim
    if isinstance(x, (tuple, list)) and len(x) == dim:
        return tuple(int(v) for v in x)
    raise ValueError(f"Expected int or tuple/list of length {dim}, got {x!r}")


def _prod(xs):
    p = 1
    for v in xs:
        p *= int(v)
    return int(p)


def _scatter_add_flat(dst_flat, flat_idx, vals):
    xp = backend.get_array_module(dst_flat, flat_idx, vals)
    # Repeated indices represent overlapping windows on both CPU and GPU.
    xp.add.at(dst_flat, flat_idx, vals)


def _safe_batch_size(X_shape, kernel_size, s, dilation=1, safety_factor=SAFE_FACTOR, *, xp):
    """
    Estimate safe batch size based on free GPU memory for im2col.

    Supports:
      1D: X_shape = (m, C, L)
      2D: X_shape = (m, C, H, W)
      3D: X_shape = (m, C, D, H, W)

    kernel_size:
      - int (for 1D), or tuple/list length = spatial dims
    s (stride):
      - int or tuple/list length = spatial dims
    dilation:
      - int or tuple/list length = spatial dims

    Returns:
      batch_size: int in [1, m]
    """
    if len(X_shape) < 3 or len(X_shape) > 5:
        raise ValueError(f"Unsupported X_shape {X_shape}. Expected (m,C,L) / (m,C,H,W) / (m,C,D,H,W).")

    m = int(X_shape[0])
    C = int(X_shape[1])
    spatial = tuple(int(v) for v in X_shape[2:])
    dim = len(spatial)

    k = _to_tuple(kernel_size, dim)
    s = _to_tuple(s, dim)
    d = _to_tuple(dilation, dim)

    # Effective kernel per dim with dilation
    eff_k = [d[i] * (k[i] - 1) + 1 for i in range(dim)]

    # Output spatial sizes
    out_spatial = []
    for i in range(dim):
        out_i = (spatial[i] - eff_k[i]) // s[i] + 1
        # If out_i <= 0, im2col will be nonsense anyway, but don't crash here
        out_spatial.append(max(0, int(out_i)))

    # Elements produced by im2col per image:
    # (C * prod(kernel)) * prod(out_spatial)
    prod_k = 1
    for v in k:
        prod_k *= v

    prod_out = 1
    for v in out_spatial:
        prod_out *= v

    cols_per_image = C * prod_k * prod_out
    bytes_per_image = int(cols_per_image * np.dtype(backend.DTYPE).itemsize)

    # If bytes_per_image is 0 (e.g., invalid shapes), fall back to 1
    if bytes_per_image <= 0:
        return 1

    if xp.__name__ == "cupy":
        free_bytes, _ = xp.cuda.runtime.memGetInfo()
        avail = int(free_bytes * safety_factor)
    else:
        # CPU: assume we can handle full batch (or whatever the caller asked for)
        avail = bytes_per_image * m

    batch_size = max(1, min(m, avail // bytes_per_image))
    return int(batch_size)


def _im2col_safe_batch(X, batch, vectorized, kernel_size, s, dilation):
    """Assemble batches of columns in position-major order, preserving dtype."""
    xp = backend.get_array_module(X)
    m = X.shape[0]
    column_batches = []
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols = vectorized(X[start:end], kernel_size, s, dilation)
        rows, width = cols.shape
        samples = end - start
        column_batches.append(cols.reshape(rows, width // samples, samples))

    # Column p * m + n stores sample n at position p.
    cols = xp.concatenate(column_batches, axis=2)
    rows, positions, samples = cols.shape
    return cols.reshape(rows, positions * samples)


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


def _im2col1d_safe_batch(X, kernel_size, s, dilation=1):
    batch = _safe_batch_size(X.shape, kernel_size, s, dilation, xp=backend.get_array_module(X))
    return _im2col_safe_batch(X, batch, _im2col1d_vectorized, kernel_size, s, dilation)


def im2col1d(X, kernel_size, s, dilation=1):
    try:
        return _im2col1d_vectorized(X, kernel_size, s, dilation)
    except Exception:
        return _im2col1d_safe_batch(X, kernel_size, s, dilation)
    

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


def _col2im1d_safe_batch(cols, X_shape, kernel_size, s, dilation=1):
    xp = backend.get_array_module(cols)
    m, C, L = X_shape
    (kL,) = _to_tuple(kernel_size, 1)

    batch = _safe_batch_size(X_shape, kernel_size=kL, s=s, dilation=dilation, xp=xp)
    (sL,) = _to_tuple(s, 1)
    (dL,) = _to_tuple(dilation, 1)

    eff_kL = dL * (kL - 1) + 1
    outL = (L - eff_kL) // sL + 1
    patches = outL

    X = xp.zeros(X_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        X_batch = _col2im1d_vectorized(cols_batch, (end - start, C, L), kL, s, dilation)
        X[start:end] = X_batch
    return X


def col2im1d(cols, X_shape, kernel_size, s, dilation=1):
    try:
        return _col2im1d_vectorized(cols, X_shape, kernel_size, s, dilation)
    except Exception:
        return _col2im1d_safe_batch(cols, X_shape, kernel_size, s, dilation)
    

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


def _col2im_transpose1d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, _, L_in = input_shape
    patches = L_in
    batch = _safe_batch_size(input_shape, kernel_size=1, s=1, dilation=1, xp=xp)  # conservative, cheap op

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        out_batch = _col2im_transpose1d_vectorized(
            cols_batch,
            (end - start, input_shape[1], L_in),
            kernel_size, s,
            (end - start, output_shape[1], output_shape[2]),
            padding, dilation
        )
        out[start:end] = out_batch
    return out


def col2im_transpose1d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    try:
        return _col2im_transpose1d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
    except Exception:
        return _col2im_transpose1d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
    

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


def _im2col2d_safe_batch(X, kernel_size, s, dilation=1):
    batch = _safe_batch_size(X.shape, kernel_size=kernel_size, s=s, dilation=dilation, xp=backend.get_array_module(X))
    return _im2col_safe_batch(X, batch, _im2col2d_vectorized, kernel_size, s, dilation)


def im2col2d(X, kernel_size, s, dilation=1):
    # Normalize kernel_size to tuple(len=2) like 1D/3D style
    try:
        return _im2col2d_vectorized(X, kernel_size, s, dilation)
    except Exception:
        return _im2col2d_safe_batch(X, kernel_size, s, dilation)
    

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


def _col2im2d_safe_batch(cols, X_shape, kernel_size, s, dilation=1):
    xp = backend.get_array_module(cols)
    m, C, H, W = X_shape

    # normalize kernel/stride/dilation like 1d/3d
    kH, kW = _to_tuple(kernel_size, 2)
    sH, sW = _to_tuple(s, 2)
    dH, dW = _to_tuple(dilation, 2)

    # IMPORTANT: include dilation in safe batch estimate
    batch = _safe_batch_size(X_shape, kernel_size=(kH, kW), s=(sH, sW), dilation=(dH, dW), xp=xp)

    # effective kernel sizes
    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    # output spatial sizes
    H_out = (H - eff_kH) // sH + 1
    W_out = (W - eff_kW) // sW + 1
    patches = H_out * W_out

    X = xp.zeros(X_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        X_batch = _col2im2d_vectorized(cols_batch, (end - start, C, H, W), (kH, kW), (sH, sW), (dH, dW))
        X[start:end] = X_batch
    return X


def col2im2d(cols, X_shape, kernel_size, s, dilation=1):
    try:
        return _col2im2d_vectorized(cols, X_shape, kernel_size, s, dilation)
    except Exception:
        return _col2im2d_safe_batch(cols, X_shape, kernel_size, s, dilation)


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


def _col2im_transpose2d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, _, H_in, W_in = input_shape
    patches = H_in * W_in
    batch = _safe_batch_size(input_shape, kernel_size=(1, 1), s=(1, 1), dilation=(1, 1), xp=xp)  # conservative

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        out_batch = _col2im_transpose2d_vectorized(
            cols_batch,
            (end - start, input_shape[1], H_in, W_in),
            kernel_size, s,
            (end - start, output_shape[1], output_shape[2], output_shape[3]),
            padding, dilation
        )
        out[start:end] = out_batch
    return out


def col2im_transpose2d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    try:
        return _col2im_transpose2d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
    except Exception:
        return _col2im_transpose2d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding, dilation)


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


def _im2col3d_safe_batch(X, kernel_size, s, dilation=1):
    batch = _safe_batch_size(X.shape, kernel_size, s, dilation, xp=backend.get_array_module(X))
    return _im2col_safe_batch(X, batch, _im2col3d_vectorized, kernel_size, s, dilation)


def im2col3d(X, kernel_size, s, dilation=1):
    try:
        return _im2col3d_vectorized(X, kernel_size, s, dilation)
    except Exception:
        return _im2col3d_safe_batch(X, kernel_size, s, dilation)
    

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


def _col2im3d_safe_batch(cols, X_shape, kernel_size, s, dilation=1):
    xp = backend.get_array_module(cols)
    m, C, D, H, W = X_shape
    batch = _safe_batch_size(X_shape, kernel_size=kernel_size, s=s, dilation=dilation, xp=xp)

    kD, kH, kW = _to_tuple(kernel_size, 3)
    sD, sH, sW = _to_tuple(s, 3)
    dD, dH, dW = _to_tuple(dilation, 3)

    eff_kD = dD * (kD - 1) + 1
    eff_kH = dH * (kH - 1) + 1
    eff_kW = dW * (kW - 1) + 1

    outD = (D - eff_kD) // sD + 1
    outH = (H - eff_kH) // sH + 1
    outW = (W - eff_kW) // sW + 1
    patches = outD * outH * outW

    X = xp.zeros(X_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        X_batch = _col2im3d_vectorized(cols_batch, (end - start, C, D, H, W), kernel_size, s, dilation)
        X[start:end] = X_batch
    return X


def col2im3d(cols, X_shape, kernel_size, s, dilation=1):
    try:
        return _col2im3d_vectorized(cols, X_shape, kernel_size, s, dilation)
    except Exception:
        return _col2im3d_safe_batch(cols, X_shape, kernel_size, s, dilation)
    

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


def _col2im_transpose3d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    xp = backend.get_array_module(cols)
    m, _, D_in, H_in, W_in = input_shape
    patches = D_in * H_in * W_in
    batch = _safe_batch_size(input_shape, kernel_size=(1, 1, 1), s=(1, 1, 1), dilation=(1, 1, 1), xp=xp)  # conservative

    out = xp.zeros(output_shape, dtype=cols.dtype)
    for start in range(0, m, batch):
        end = min(start + batch, m)
        cols_batch = _slice_col_batch(cols, patches, m, start, end)
        out_batch = _col2im_transpose3d_vectorized(
            cols_batch,
            (end - start, input_shape[1], D_in, H_in, W_in),
            kernel_size, s,
            (end - start, output_shape[1], output_shape[2], output_shape[3], output_shape[4]),
            padding, dilation
        )
        out[start:end] = out_batch
    return out


def col2im_transpose3d(cols, input_shape, kernel_size, s, output_shape, padding=0, dilation=1):
    try:
        return _col2im_transpose3d_vectorized(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
    except Exception:
        return _col2im_transpose3d_safe_batch(cols, input_shape, kernel_size, s, output_shape, padding, dilation)
    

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
    if not isinstance(groups, (int, np.integer)) or groups < 1:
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
        result = xp.zeros((*values.shape[:-1], size), dtype=x.dtype)
        xp.add.at(result, (..., left), values * (1 - weight))
        xp.add.at(result, (..., right), values * weight)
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

    During training, generates a single mask of shape (1, batch_size, *feature_dims)
    and reuses it for every timestep. During evaluation, acts as identity.

    Usage:
        dropout = RecurrentDropout((batch_size, hidden_size), keep_prob, training=True)
        for t in range(T):
            h = dropout(h)  # same mask every step
    """
    def __init__(self, mask_shape: tuple[int, ...], keep_prob: float, training: bool = True):
        xp = backend.xp
        self.training = training
        dtype = backend.C_DTYPE if backend.MIXED_PRECISION else backend.DTYPE

        if self.training and 0 < keep_prob < 1.0:
            mask = (xp.random.rand(*mask_shape) < keep_prob).astype(dtype)
            mask = Tensor(mask, requires_grad=False, dtype=dtype)

            # Scaling factor
            scale = Tensor(1.0 / keep_prob, requires_grad=False, dtype=dtype)
        elif self.training and keep_prob < 0:
            mask = ops.zeros(mask_shape, dtype=dtype)
            scale = ops.zeros((), dtype=dtype)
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
