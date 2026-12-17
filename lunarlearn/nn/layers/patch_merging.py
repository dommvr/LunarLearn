from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.layernorm import LayerNorm
from lunarlearn.core import Tensor, ops


class PatchMerging(BaseLayer):
    """Concatenate each 2 x 2 patch group and project it to twice the width.

    Parameters
    ----------
    input_resolution : int or tuple of int
        Nominal grid size. Forward uses the supplied height and width.
    dim : int
        Input channel count.
    norm : bool, default=True
        Apply layer normalization before the linear projection.
    """

    def __init__(self, input_resolution, dim, norm: bool = True):
        super().__init__(trainable=True)
        self.input_resolution = input_resolution if isinstance(input_resolution, tuple) else (input_resolution, input_resolution)
        self.dim = dim
        self.reduction = Dense(2 * dim, bias=False)
        self.norm = LayerNorm() if norm else None

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:
        """Merge x (B, L, dim) on an H by W grid, zero-padding odd edges.

        Return (B, ceil(H/2) * ceil(W/2), 2 * dim). Raise ValueError if
        the sequence length differs from the number of grid cells.
        """
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"Expected L=H*W, got L={L}, H={H}, W={W}")
        x = x.reshape(B, H, W, C)

        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = ops.pad(x, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)))

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = ops.concatenate([x0, x1, x2, x3], axis=-1)
        x = x.reshape(B, -1, 4 * C)

        if self.norm is not None:
            x = self.norm(x)
        out = self.reduction(x)
        return out