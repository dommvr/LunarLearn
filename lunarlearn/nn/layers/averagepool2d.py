from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.maxpool2d import _partial_window_scale, _pool_geometry, _pool_options
from lunarlearn.core import Tensor, ops


class AveragePool2D(BaseLayer):
    """
    Average each square window of a (N, C, H, W) input.

    For each sample and channel, y[i, j] = sum(window[i, j]) / k**2.
    Padded zeros count towards the divisor.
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
        an integer padding. The sum over a partial window is divided by the
        number of its input and padded cells.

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
    def __init__(self, pool_size, strides, padding=0, ceil_mode=False):
        # Each option must be a scalar shared by both spatial axes.
        pool_size, strides, padding, ceil_mode = _pool_options(pool_size, strides, padding, ceil_mode)

        super().__init__(trainable=False)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding
        self.ceil_mode = ceil_mode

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
        Compute the spatial mean for the current input size.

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
            padded = ops.pad(A_prev, ((0, 0), (0, 0), *self.pad))
        cols = ops.im2col(padded, f, self.strides)

        # Each channel occupies f*f consecutive rows. Batch varies fastest in columns.
        windows = cols.reshape(self.n_C, f * f, -1)
        out = ops.mean(windows, axis=1)
        out = out.reshape(self.n_C, self.n_H, self.n_W, self.m).transpose(3, 0, 1, 2)
        if self.ceil_mode:
            # The mean divides every sum by k**2, also in a partial window.
            scale = _partial_window_scale(A_prev.shape[2:], f, self.strides, self.padding, (self.n_H, self.n_W))
            if scale is not None:
                out = out * Tensor(scale, dtype=out.dtype, device=out.device)
        return out
