import lunarlearn.core.backend.backend as backend


def row_scatter_add(arr, idx, updates):
    """Add updates in place along the first axis, accumulating repeated indices.

    Args:
        arr (ndarray): NumPy or CuPy array of shape (N,) or (N, K).
        idx (ndarray): Row indices of shape (M,) on the same device as arr.
        updates (ndarray): Values of shape (M,) or (M, K) on the same device.
    """
    xp = backend.get_array_module(arr)
    xp.add.at(arr, idx, updates)