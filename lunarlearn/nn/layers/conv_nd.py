from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.tensor.utils import _normalize_groups, _to_tuple, _window_geometry
from lunarlearn.nn.activations.activations import get_activation
from lunarlearn.nn.initializations.initializations import get_initialization, initialize_weights
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class ConvND(BaseLayer):
    """
    Apply grouped cross-correlation to a batch of channels-first inputs.

    Within each group, output channel o at position t is the activation of
    b[o] + sum(W[o, c, j] * x_padded[c, t * strides + j * dilation]) over
    input channels c and kernel positions j. Spatial indices are vectors.

    Parameters
    ----------
    dim : int
        Number of spatial axes (1, 2 or 3).
    filters : int
        Number of output channels.
    kernel_size : int or sequence of int
        Positive kernel length, shared or given per spatial axis.
    strides : int or sequence of int, default=1
        Positive step between windows on each axis.
    padding : int, sequence of int or 'same', default=0
        Nonnegative zero padding on both sides of each axis. 'same' splits
        d * (k - 1) cells between the two sides, with any extra cell on the
        right, giving ceil(input_size / stride) outputs on that axis.
    activation : str, callable or None, default='linear'
        Named activation, Tensor function or None for the identity.
    w_init : str or callable, default='auto'
        Initializer for one group in (out, in, *kernel) layout. 'auto' uses
        the named activation or selects Xavier for None and custom functions.
    uniform : bool, default=False
        Use uniform sampling when supported by the initializer.
    gain : float, default=1
        Weight multiplier at initialization.
    groups : int, default=1
        Number of independent groups. Must divide both channel counts.
    dilation : int or sequence of int, default=1
        Positive spacing between kernel elements on each axis.
    bias : bool, default=True
        Learn one offset per output channel.

    Attributes
    ----------
    W : Parameter
        Lazy weights of shape (groups, filters/groups, C_in/groups, *kernel).
    b : Parameter or None
        Bias of shape (filters, 1) when enabled.
    output_shape : tuple
        Latest output shape (filters, *out_spatial), excluding the batch.

    Raises
    ------
    ValueError
        If dimensions, spatial options, activation or initializer are invalid.
    """
    def __init__(self, dim, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        if dim not in (1, 2, 3):
            raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
        if isinstance(filters, bool) or not isinstance(filters, Integral) or filters <= 0:
            raise ValueError(f"filters must be a positive integer, got {filters!r}")

        try:
            get_activation(activation)
            get_initialization(w_init, None if callable(activation) else activation)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

        super().__init__(trainable=True)
        self.dim = dim
        self.filters = int(filters)
        self.kernel_size = _to_tuple(kernel_size, dim, name="kernel_size", minimum=1)
        self.strides = _to_tuple(strides, dim, name="strides", minimum=1)
        self.dilation = _to_tuple(dilation, dim, name="dilation", minimum=1)
        if isinstance(padding, str) and padding == 'same':
            self.padding = padding
        else:
            widths = _to_tuple(padding, dim, name="padding", minimum=0)
            self.padding = widths[0] if isinstance(padding, Integral) else widths
        self.bias = bias
        self.groups = _normalize_groups(groups)

        self.activation = activation
        self.w_init = w_init
        self.uniform = uniform
        self.gain = gain

        self.pad = None
        self.out_spatial = None

    def _update_shape(self, input_shape):
        self.pad, self.out_spatial = _window_geometry(
            input_shape[1:], self.kernel_size, self.strides, self.padding, self.dilation
        )
        self.input_shape = tuple(input_shape)
        self.output_shape = (self.filters, *self.out_spatial)

    def initialize(self, input_shape):
        """
        Allocate independent weights for each channel group and record shapes.

        Args:
            input_shape (tuple[int, ...]): (C_in, *spatial), excluding the batch.

        Raises:
            ValueError: If the rank is incorrect or groups do not divide
                both the input and output channel counts.
        """
        if input_shape is None or len(input_shape) != self.dim + 1:
            raise ValueError(f"Expected channels and {self.dim} spatial axes, got {input_shape!r}")

        C_in = input_shape[0]
        if C_in % self.groups != 0:
            raise ValueError(f"Input channels ({C_in}) must be divisible by groups ({self.groups})")
        if self.filters % self.groups != 0:
            raise ValueError(f"Output filters ({self.filters}) must be divisible by groups ({self.groups})")

        Cin_g = C_in // self.groups
        Cout_g = self.filters // self.groups

        # A filter sees only Cin_g channels. Keep the group axis out of both fans.
        xp = backend.xp
        weights, biases = [], []
        for _ in range(self.groups):
            W, b = initialize_weights(
                (Cout_g, Cin_g, *self.kernel_size), (Cout_g, 1),
                self.w_init, None if callable(self.activation) else self.activation,
                self.uniform, self.gain, bias=self.bias,
            )
            weights.append(W)
            if b is not None:
                biases.append(b)

        self.W = Parameter(xp.stack(weights), requires_grad=True)
        self.W.unit_axes = (0, 1)
        self.b = Parameter(xp.concatenate(biases), requires_grad=True) if self.bias else None
        if self.b is not None:
            self.b.unit_axes = ()
        self._apply_param_settings()
        self._update_shape(input_shape)

    def forward(self, A_prev: Tensor) -> Tensor:
        """Convolve the current input, reusing weights across spatial sizes.

        Args:
            A_prev (Tensor): Input of shape (N, C_in, *spatial).

        Returns:
            Tensor: Activated output of shape (N, filters, *out_spatial).

        Raises:
            ValueError: If the input rank or channel count is incompatible
                or the effective kernel exceeds the padded input.
        """
        if A_prev.ndim != self.dim + 2:
            raise ValueError(f"Expected {self.dim + 2} input axes, got shape {A_prev.shape}")

        m, C_in = A_prev.shape[:2]
        if self.W is None:
            self.initialize(A_prev.shape[1:])
        else:
            expected = self.groups * self.W.shape[2]
            if C_in != expected:
                raise ValueError(f"Expected {expected} input channels, got {C_in}")
            self._update_shape(A_prev.shape[1:])

        W = self.W.to_compute()                          # (G, Cout_g, Cin_g, *k)
        b = self.b.to_compute() if self.b is not None else None

        A_pad = ops.pad(A_prev, ((0, 0), (0, 0), *self.pad), mode='constant')

        # The channel changes slowest in the rows of X_col, so the rows of one group are
        # adjacent. A reshape separates the groups, and one batched product replaces a
        # Python loop with its own im2col, product and transpose for every group.
        X_col = ops.im2col(A_pad, self.kernel_size, self.strides, self.dilation, groups=1)
        # X_col: (C_in * prod(k), positions * m)
        G, Cout_g = W.shape[:2]
        if G == 1:
            Z_col = ops.matmul(W.reshape(Cout_g, -1), X_col)    # (filters, positions * m)
        else:
            X_col = X_col.reshape(G, -1, X_col.shape[1])        # (G, Cin_g * prod(k), positions * m)
            Z_col = ops.matmul(W.reshape(G, Cout_g, -1), X_col)  # (G, Cout_g, positions * m)
            Z_col = Z_col.reshape(self.filters, -1)             # (filters, positions * m)

        if b is not None:
            Z_col += b                                          # (filters, 1) broadcast

        # im2col varies the batch index fastest within each spatial position.
        Z = Z_col.reshape(self.filters, *self.out_spatial, m)
        out = ops.transpose(Z, (self.dim + 1, *range(self.dim + 1)))  # (m, filters, *out_spatial)
        activation = get_activation(self.activation)
        return activation(out)


class Conv1D(ConvND):
    """Apply ConvND to (N, C_in, L), returning (N, filters, L_out).

    See ConvND for parameters and the output formula with dim fixed to 1.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(1, filters, kernel_size, strides, padding, activation,
                         w_init, uniform, gain, groups, dilation, bias)


class Conv2D(ConvND):
    """Apply ConvND to (N, C_in, H, W), returning (N, filters, H_out, W_out).

    See ConvND for parameters and the output formula with dim fixed to 2.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(2, filters, kernel_size, strides, padding, activation,
                         w_init, uniform, gain, groups, dilation, bias)


class Conv3D(ConvND):
    """Apply ConvND to (N, C_in, D, H, W), returning (N, filters, D_out, H_out, W_out).

    See ConvND for parameters and the output formula with dim fixed to 3.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(3, filters, kernel_size, strides, padding, activation,
                         w_init, uniform, gain, groups, dilation, bias)
