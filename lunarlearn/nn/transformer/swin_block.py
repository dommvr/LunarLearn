from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.layers import BaseLayer, Dense, LayerNorm
from lunarlearn.nn.layers.rmsnorm import RMSNorm
from lunarlearn.nn.transformer._norm import _make_norm
from lunarlearn.nn.transformer.attention import WindowAttention
from lunarlearn.nn.transformer.utils.masks import _window_partition, get_shifted_window_mask
from lunarlearn.core import Tensor, ops


def _swin_norm(norm_layer, dim):
    """Pass width to RMSNorm and preserve Swin's no-argument norm factories."""
    if isinstance(norm_layer, type) and issubclass(norm_layer, RMSNorm):
        return _make_norm(norm_layer, dim)
    return norm_layer()


class SwinBlock(BaseLayer):
    """Apply pre-normalized window attention and an MLP with residuals.

    Parameters
    ----------
    dim, num_heads : int
        Token width and number of attention heads.
    window_size, shift_size : int, defaults 7 and 0
        Window side and cyclic shift along both grid axes, in tokens.
    norm_layer : class, default=LayerNorm
        Normalization used before each residual branch. RMSNorm takes
        the token width. Other factories are called without arguments.
    mlp_ratio : float, default=4.0
        Hidden width as a multiple of dim.

    Raises
    ------
    ValueError
        If the input length differs from H * W or either grid side
        cannot be tiled by whole windows of the configured size.

    Notes
    -----
    Following Liu et al. (2021) and the authors' SwinTransformerBlock
    in microsoft/Swin-Transformer, a window spanning the shorter side
    disables both shifts and the attention mask for this call. The window
    size and configured shift stay fixed across calls.
    """

    def __init__(self, dim, num_heads, window_size=7, shift_size=0, norm_layer=LayerNorm, mlp_ratio=4.0):
        super().__init__(trainable=True)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = _swin_norm(norm_layer, dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.norm2 = _swin_norm(norm_layer, dim)
        self.mlp = ModuleList([Dense(int(dim * mlp_ratio), activation="gelu"), Dense(dim)])

    _window_partition = staticmethod(_window_partition)

    @staticmethod
    def _window_reverse(windows, window_size, H, W):
        B = windows.shape[0] // ((H // window_size) * (W // window_size))
        x = windows.reshape(B, H // window_size, W // window_size, window_size, window_size, -1)
        x = ops.transpose(x, (0, 1, 3, 2, 4, 5)).reshape(B, H, W, -1)
        return x

    def forward(self, x: Tensor, H, W):
        """Preserve (B, H * W, dim) on a grid tiled by whole windows."""
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"Got {L} tokens for grid {H}x{W} with window_size={self.window_size}. "
                             "Provide one token per grid cell.")
        if H < self.window_size or W < self.window_size or H % self.window_size or W % self.window_size:
            raise ValueError(f"Cannot tile grid {H}x{W} with window_size={self.window_size}. "
                             "Choose an image size that fits whole windows at every stage.")

        shift = 0 if min(H, W) <= self.window_size else self.shift_size
        shortcut = x
        x = self.norm1(x)
        x = x.reshape(B, H, W, C)

        if shift > 0:
            shifted_x = ops.roll(x, shift=(-shift, -shift), axis=(1, 2))
            mask = get_shifted_window_mask(H, W, self.window_size, shift)
        else:
            shifted_x = x
            mask = None

        x_windows = self._window_partition(shifted_x, self.window_size)
        x_windows = x_windows.reshape(-1, self.window_size ** 2, C)

        attn_windows = self.attn(x_windows, mask=mask)
        attn_windows = attn_windows.reshape(-1, self.window_size, self.window_size, C)
        shifted_x = self._window_reverse(attn_windows, self.window_size, H, W)

        if shift > 0:
            x = ops.roll(shifted_x, shift=(shift, shift), axis=(1, 2))
        else:
            x = shifted_x

        x = x.reshape(B, H * W, C)
        x = shortcut + x
        out = x + self.mlp(self.norm2(x))
        return out
