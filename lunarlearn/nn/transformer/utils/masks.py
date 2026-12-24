from functools import lru_cache

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor


def make_pad_mask(seq: Tensor, pad_idx=0):
    """Return a (B, 1, 1, L) keep mask for IDs (B, L), or None without padding."""
    if pad_idx is None:
        return None
    xp = backend.get_array_module(seq.data)
    mask = (seq != pad_idx).astype(backend.DTYPE)
    return mask[:, xp.newaxis, xp.newaxis, :]  # (B,1,1,L)

@lru_cache(maxsize=4)
def _causal_mask(xp, device_id, L, dtype):
    """Build the mask for one length, dtype and device, and keep the last few.

    Training uses the same length in every step. The cache is small because a
    mask holds L**2 values and decoding asks for a longer one at each token.
    """
    mask = xp.tril(xp.ones((L, L), dtype=dtype))[xp.newaxis, xp.newaxis, :, :]
    if device_id is None:
        # NumPy can enforce that callers only read it. CuPy has no read-only arrays.
        mask.flags.writeable = False
    return mask

def make_causal_mask(L):
    """Keep keys j <= i for L queries, returning shape (1, 1, L, L).

    Calls with the same length, dtype and device share one array. Copy the mask
    before modifying it.
    """
    xp = backend.xp
    return _causal_mask(xp, backend._device_id(xp), L, backend.DTYPE)

def merge_masks(pad_mask=None, causal_mask=None):
    """Intersect broadcastable keep masks, treating None as unrestricted."""
    if pad_mask is None:
        return causal_mask
    if causal_mask is None:
        return pad_mask
    return pad_mask * causal_mask

def _window_partition(x, window_size):
    """Group grid axes before local axes for both tokens and region IDs."""
    B, H, W, C = x.shape
    x = x.reshape(B, H // window_size, window_size, W // window_size, window_size, C)
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, window_size, window_size, C)
    return x

def get_shifted_window_mask(H: int, W: int, window_size: int, shift_size: int) -> Tensor:
    """
    Generate attention mask for shifted windows in Swin Transformer.
    
    Args:
        H (int): Height of feature map.
        W (int): Width of feature map.
        window_size (int): Local window size.
        shift_size (int): Shift size for SW-MSA.
    
    Returns:
        Tensor: Attention mask of shape (num_windows, N, N) where N = window_size ** 2.
    """
    # Create image mask with region IDs
    xp = backend.xp
    img_mask = xp.zeros((1, H, W, 1), dtype=xp.int32)
    
    # Define slices for regions created by shift
    h_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    w_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    
    # Partition into windows (same as input partitioning)
    mask_windows = _window_partition(img_mask, window_size)  # (num_windows, ws, ws, 1)
    mask_windows = mask_windows.reshape(-1, window_size * window_size)  # (num_windows, N)
    
    # Compute mask: -100 where different regions, 0 where same
    blocked = mask_windows[:, None, :] != mask_windows[:, :, None]
    return Tensor(xp.where(blocked, -100.0, 0.0), dtype=backend.DTYPE)
