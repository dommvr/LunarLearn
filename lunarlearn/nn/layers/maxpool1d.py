from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.maxpool2d import _pool_geometry, _pool_options
from lunarlearn.core import Tensor, ops


class MaxPool1D(BaseLayer):
    """
    Take the maximum in each window of a (N, C, L) input.

    For each sample and channel, y[t] = max(x[t*s], ..., x[t*s + k - 1]) with
    padding set to negative infinity. Tied maxima share the gradient equally.
    PyTorch MaxPool1d sends the gradient to a single maximum.
    The output has shape (N, C, L_out).

    Parameters
    ----------
    pool_size : int
        Positive length k of each window.
    strides : int
        Positive step s between windows.
    padding : int or 'same', default=0
        Symmetric padding p in [0, k // 2] gives (L + 2*p - k) // s + 1
        outputs. 'same' splits k - 1 cells across both sides, with any extra
        cell on the right, giving ceil(L / s).
    ceil_mode : bool, default=False
        Round the number of outputs up, to ceil((L + 2*p - k) / s) + 1,
        so that a partial last window covers the remaining cells. A window that
        would start in the right padding is left out, as in PyTorch. Requires
        an integer padding.

    Attributes
    ----------
    n_C : int
        Number of channels.
    n_L : int
        Output length.
    pad : tuple
        Padding widths ((left, right),).
        With ceil_mode the second width of a pair includes the cells that a
        partial last window lacks.
    output_shape : tuple
        Latest (C, L_out), excluding the batch.

    Raises
    ------
    ValueError
        If the window, stride, padding or ceil_mode is invalid, or if ceil_mode
        is used with padding='same'.

    Examples
    --------
    >>> x = Tensor([[[1.0, 3.0, 2.0, 6.0]]])
    >>> MaxPool1D(pool_size=2, strides=2)(x).numpy()
    array([[[3., 6.]]], dtype=float32)
    """
    def __init__(self, pool_size: int, strides: int, padding=0, ceil_mode=False):
        pool_size, strides, padding, ceil_mode = _pool_options(pool_size, strides, padding, ceil_mode)

        super().__init__(trainable=False)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.output_shape = None

    def initialize(self, input_shape):
        """Set padding widths and output_shape for a (C, L) input tuple."""
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")

        self.input_shape = input_shape
        self.n_C, length = input_shape
        self.pad, (self.n_L,) = _pool_geometry(
            (length,), self.pool_size, self.strides, self.padding, self.ceil_mode
        )
        self.output_shape = (self.n_C, self.n_L)

    def forward(self, A_prev: Tensor) -> Tensor:
        """
        Compute the maximum of each window for the current input length.

        Args:
            A_prev (Tensor): Input of shape (N, C, L).

        Returns:
            Tensor: Pooled values of shape (N, C, L_out).

        Raises:
            ValueError: If the input is not (N, C, L) or is shorter than the
                window after padding.
        """
        if A_prev.ndim != 3:
            raise ValueError(f"Expected an input of shape (N, C, L), got {A_prev.shape}")

        self.initialize(A_prev.shape[1:])
        self.m = A_prev.shape[0]
        f = self.pool_size
        padded = A_prev
        if any(map(any, self.pad)):  # Zero widths would only copy the input.
            padded = ops.pad(A_prev, ((0, 0), (0, 0), *self.pad), constant_values=float("-inf"))
        cols = ops.im2col(padded, f, self.strides)  # (C * f, L_out * N)

        # Each channel occupies f consecutive rows. Batch varies fastest in columns.
        windows = cols.reshape(self.n_C, f, -1)
        out = ops.max(windows, axis=1)
        return out.reshape(self.n_C, self.n_L, self.m).transpose(2, 0, 1)
