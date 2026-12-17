from numbers import Integral

from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops
from lunarlearn.core.tensor.utils import _window_geometry


def _pool_options(pool_size, strides, padding):
    for name, value in (("pool_size", pool_size), ("strides", strides)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if not (isinstance(padding, str) and padding == "same"):
        limit = int(pool_size) // 2
        if isinstance(padding, bool) or not isinstance(padding, Integral) or not 0 <= padding <= limit:
            raise ValueError(f"padding must be 'same' or an integer between 0 and {limit}, got {padding!r}")
        padding = int(padding)
    return int(pool_size), int(strides), padding


class MaxPool2D(BaseLayer):
    """
    Take the maximum in each square window of a (N, C, H, W) input.

    For each sample and channel, y[i, j] = max(window[i, j]) with padding
    set to negative infinity. Tied maxima share the gradient equally.
    PyTorch MaxPool2d sends the gradient to a single maximum.
    The output has shape (N, C, H_out, W_out).

    Parameters
    ----------
    pool_size : int
        Positive side length k of each window.
    strides : int
        Positive step s along both spatial axes.
    padding : int or 'same', default=0
        Symmetric padding p in [0, k // 2] gives (n + 2*p - k) // s + 1
        outputs per axis of length n. 'same' splits k - 1 cells across both
        sides, with any extra cell on the right or bottom, giving ceil(n / s).

    Attributes
    ----------
    n_C : int
        Number of channels.
    n_H, n_W : int
        Output height and width.
    pad : tuple
        Padding widths ((top, bottom), (left, right)).
    output_shape : tuple
        Latest (C, H_out, W_out), excluding the batch.

    Raises
    ------
    ValueError
        If the window, stride or padding is invalid.
    """
    def __init__(self, pool_size: int, strides: int, padding=0):
        # Each option must be a scalar shared by both spatial axes.
        pool_size, strides, padding = _pool_options(pool_size, strides, padding)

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
