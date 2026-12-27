from numbers import Integral

import numpy as np

from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, ops
from lunarlearn.core.tensor.utils import _window_geometry


def _pool_options(pool_size, strides, padding, ceil_mode):
    """Validate the options shared by the pooling layers and return them as plain Python values."""
    for name, value in (("pool_size", pool_size), ("strides", strides)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if not (isinstance(padding, str) and padding == "same"):
        limit = int(pool_size) // 2
        if isinstance(padding, bool) or not isinstance(padding, Integral) or not 0 <= padding <= limit:
            raise ValueError(f"padding must be 'same' or an integer between 0 and {limit}, got {padding!r}")
        padding = int(padding)
    if not isinstance(ceil_mode, bool):
        raise ValueError(f"ceil_mode must be True or False, got {ceil_mode!r}")
    if ceil_mode and padding == "same":
        raise ValueError("padding='same' already gives ceil(n / strides) outputs. "
                         "Use an integer padding with ceil_mode=True")
    return int(pool_size), int(strides), padding, ceil_mode


def _pool_geometry(spatial, pool_size, strides, padding, ceil_mode):
    """
    Return padding pairs and output sizes for pooling.

    With ceil_mode an axis of length n has ceil((n + 2*p - k) / s) + 1 windows,
    without the last one if it would start in the right padding. The padding on
    the right grows by the cells that a partial last window lacks.
    """
    if not ceil_mode:
        return _window_geometry(spatial, pool_size, strides, padding)

    widths, output = [], []
    for n in spatial:
        length = n + 2 * padding
        count = -((pool_size - length) // strides) + 1  # -(-a // s) = ceil(a / s)
        if (count - 1) * strides >= n + padding:
            count -= 1
        end = (count - 1) * strides + pool_size
        widths.append((padding, padding + max(end - length, 0)))
        output.append(count)
    return tuple(widths), tuple(output)


def _partial_window_scale(spatial, pool_size, strides, padding, output):
    """
    Return k**d / (number of averaged cells) for every output position, or None.

    Cells beyond the requested padding only complete a partial window and do not
    count towards its average. Along each axis the divisor of the last window
    shrinks from k to n + 2*p - start. None means that every window is full.
    """
    scale = np.ones(output)
    for axis, (n, count) in enumerate(zip(spatial, output, strict=True)):
        # Rounding up adds at most one window, so all windows before the last are full.
        cells = n + 2 * padding - (count - 1) * strides
        if cells < pool_size:
            last = (slice(None),) * axis + (-1,)
            scale[last] *= pool_size / cells
    return None if (scale == 1).all() else scale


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
    ceil_mode : bool, default=False
        Round the number of outputs per axis up, to ceil((n + 2*p - k) / s) + 1,
        so that a partial last window covers the remaining cells. A window that
        would start in the right padding is left out, as in PyTorch. Requires
        an integer padding.

    Attributes
    ----------
    n_C : int
        Number of channels.
    n_H, n_W : int
        Output height and width.
    pad : tuple
        Padding widths ((top, bottom), (left, right)).
        With ceil_mode the second width of a pair includes the cells that a
        partial last window lacks.
    output_shape : tuple
        Latest (C, H_out, W_out), excluding the batch.

    Raises
    ------
    ValueError
        If the window, stride, padding or ceil_mode is invalid, or if ceil_mode
        is used with padding='same'.
    """
    def __init__(self, pool_size: int, strides: int, padding=0, ceil_mode=False):
        # Each option must be a scalar shared by both spatial axes.
        pool_size, strides, padding, ceil_mode = _pool_options(pool_size, strides, padding, ceil_mode)

        super().__init__(trainable=False)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.output_shape = None

    def initialize(self, input_shape):
        """Set padding widths and output_shape for a (C, H, W) input tuple."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")

        self.input_shape = input_shape
        self.n_C, height, width = input_shape
        self.pad, (self.n_H, self.n_W) = _pool_geometry(
            (height, width), self.pool_size, self.strides, self.padding, self.ceil_mode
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
        padded = A_prev
        if any(map(any, self.pad)):  # Zero widths would only copy the input.
            padded = ops.pad(A_prev, ((0, 0), (0, 0), *self.pad), constant_values=float("-inf"))
        cols = ops.im2col(padded, f, self.strides)

        # Each channel occupies f*f consecutive rows. Batch varies fastest in columns.
        windows = cols.reshape(self.n_C, f * f, -1)
        out = ops.max(windows, axis=1)
        return out.reshape(self.n_C, self.n_H, self.n_W, self.m).transpose(3, 0, 1, 2)
