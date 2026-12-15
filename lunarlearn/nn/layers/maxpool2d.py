from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops
from lunarlearn.core.tensor.utils import _window_geometry


class MaxPool2D(BaseLayer):
    """
    Reduce each square spatial window independently per sample and channel.

    The maximum ignores padding (-inf). Tied maxima share the gradient equally.

    Args:
        pool_size (int): Positive side length k of the pooling window.
        strides (int): Positive step s along both axes.
        padding (int or str, optional): Symmetric padding p in [0, k // 2],
            default 0. Output length is (n + 2*p - k) // s + 1.
            'same' splits k - 1 cells between the two sides, with any extra
            cell on the right or bottom, giving ceil(n / s).

    Raises:
        ValueError: If the window, stride or padding is invalid.
    """
    def __init__(self, pool_size: int, strides: int, padding=0):
        if not isinstance(pool_size, int) or pool_size <= 0:
            raise ValueError("pool_size must be a positive integer")
        if not isinstance(strides, int) or strides <= 0:
            raise ValueError("strides must be a positive integer")
        if not (padding == 'same' or isinstance(padding, int)):
            raise ValueError("padding must be either 'same' or an integer")
        if isinstance(padding, int) and not 0 <= padding <= pool_size // 2:
            raise ValueError(f"padding must be between 0 and {pool_size // 2}, got {padding}")

        super().__init__(trainable=False)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding
        self.output_shape = None

    def initialize(self, input_shape):
        """Set padding widths and output_shape for a (C, H, W) input tuple."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")

        self.input_shape = input_shape
        self.n_C, height, width = input_shape
        self.pad, (self.n_H, self.n_W) = _window_geometry(
            (height, width), self.pool_size, self.strides, self.padding
        )
        self.output_shape = (self.n_C, self.n_H, self.n_W)

    def forward(self, A_prev: Tensor) -> Tensor:
        """
        Compute the spatial maximum for the current input size.

        Args:
            A_prev (Tensor): Input of shape (N, C, H, W).

        Returns:
            Tensor: Pooled values of shape (N, C, H_out, W_out).
        """
        self.initialize(A_prev.shape[1:])
        self.m = A_prev.shape[0]
        f = self.pool_size
        padded = ops.pad(A_prev, ((0, 0), (0, 0), *self.pad), constant_values=float("-inf"))
        cols = ops.im2col(padded, f, self.strides)

        # Each channel occupies f*f consecutive rows. Batch varies fastest in columns.
        windows = cols.reshape(self.n_C, f * f, -1)
        out = ops.max(windows, axis=1)
        return out.reshape(self.n_C, self.n_H, self.n_W, self.m).transpose(3, 0, 1, 2)
