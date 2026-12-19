from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.tensor.utils import _normalize_groups, _to_tuple, _window_padding
from lunarlearn.nn.activations.activations import get_activation
from lunarlearn.nn.initializations.initializations import get_initialization, initialize_weights
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class ConvTransposeND(BaseLayer):
    """
    Apply grouped transposed convolution to (N, C_in, *spatial) inputs.

    Within a group, input x[c, i] contributes x[c, i] * W[c, o, j] to
    channel o at i * s + j * d - left. Overlapping contributions add up
    before bias and activation. For input length n on each axis, the output
    length is (n - 1) * s + d * (k - 1) + 1 - left - right.

    Parameters
    ----------
    dim : int
        Number of spatial axes (1, 2 or 3).
    filters : int
        Number of output channels.
    kernel_size : int or sequence of int
        Positive kernel length, shared or given per spatial axis.
    strides : int or sequence of int, default=1
        Positive step between input positions in the output on each axis.
    padding : int, sequence of int or 'same', default=0
        Crop this many positions from both ends. For 'same', remove
        left = d * (k - 1) // 2 and right = d * (k - 1) - left + 1 - s
        to obtain n * s outputs. A negative right crop adds zeros before bias.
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
        Stored as (groups, C_in/groups, filters/groups, *kernel).
        Each group uses fan_in = (C_in/groups) * prod(kernel) and
        fan_out = (filters/groups) * prod(kernel) before swapping axes.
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
        widths = _window_padding(self.kernel_size, self.dilation, self.padding)
        output = []
        for n, k, s, d, (left, right) in zip(
            input_shape[1:], self.kernel_size, self.strides, self.dilation, widths, strict=True
        ):
            if self.padding == 'same':
                # The full scatter spans (n - 1) strides plus one effective kernel.
                right -= s - 1
            size = (n - 1) * s + d * (k - 1) + 1 - left - right
            if size <= 0:
                raise ValueError(f"Output size {size} must be positive, reduce padding={self.padding!r}")
            output.append(size)

        # Scatter uses the left offset and the target extent to enforce both crops.
        self.pad = tuple(left for left, _ in widths)
        self.out_spatial = tuple(output)
        self.input_shape = tuple(input_shape)
        self.output_shape = (self.filters, *self.out_spatial)

    def initialize(self, input_shape):
        """
        Allocate independent weights for each channel group and record shapes.

        Args:
            input_shape (tuple[int, ...]): (C_in, *spatial), excluding the batch.

        Raises:
            ValueError: If the rank is incorrect or groups do not divide
                both channel counts, or cropping leaves an empty output.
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
            weights.append(W.swapaxes(0, 1))
            if b is not None:
                biases.append(b)

        self.W = Parameter(xp.stack(weights), requires_grad=True)
        self.W.unit_axes = (0, 2)
        self.b = Parameter(xp.concatenate(biases), requires_grad=True) if self.bias else None
        if self.b is not None:
            self.b.unit_axes = ()
        self._apply_param_settings()
        self._update_shape(input_shape)

    def forward(self, A_prev: Tensor) -> Tensor:
        """Apply transposed convolution, reusing weights across spatial sizes.

        Args:
            A_prev (Tensor): Input of shape (N, C_in, *spatial).

        Returns:
            Tensor: Activated output of shape (N, filters, *out_spatial).

        Raises:
            ValueError: If the input rank or channel count is incompatible
                or cropping leaves an empty output.
        """
        if A_prev.ndim != self.dim + 2:
            raise ValueError(f"Expected {self.dim + 2} input axes, got shape {A_prev.shape}")

        m, C_in = A_prev.shape[:2]
        if self.W is None:
            self.initialize(A_prev.shape[1:])
        else:
            expected = self.groups * self.W.shape[1]
            if C_in != expected:
                raise ValueError(f"Expected {expected} input channels, got {C_in}")
            self._update_shape(A_prev.shape[1:])

        W = self.W.to_compute()                          # (G, Cin_g, Cout_g, *k)
        b = self.b.to_compute() if self.b is not None else None

        G = self.groups
        Cin_g = C_in // G
        Cout_g = self.filters // G

        output_shape = (m, Cout_g, *self.out_spatial)
        outputs = []
        for g in range(G):
            A_g = A_prev[:, g * Cin_g:(g + 1) * Cin_g]
            X_col = ops.im2col_transpose_flat(
                A_g, kernel_size=self.kernel_size, s=self.strides, output_shape=output_shape,
                padding=self.pad, dilation=self.dilation,
            )
            # One column per input position and sample, one row per output channel and offset.
            W_col = W[g].reshape(Cin_g, -1).T
            out_col = ops.matmul(W_col, X_col)
            z_g = ops.col2im_transpose_gather(
                out_col, X_shape=A_g.shape, kernel_size=self.kernel_size, s=self.strides,
                output_shape=output_shape, padding=self.pad, dilation=self.dilation,
            )
            outputs.append(z_g)

        out = ops.concatenate(outputs, axis=1)
        if b is not None:
            # b is (C_out, 1) -> broadcast to (m, C_out, *out_spatial)
            out += b.reshape(1, self.filters, *([1] * self.dim))

        activation = get_activation(self.activation)
        return activation(out)


class Conv1DTranspose(ConvTransposeND):
    """Apply ConvTransposeND to (N, C_in, L), returning (N, filters, L_out).

    See ConvTransposeND for parameters and the output formula with dim fixed to 1.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(
            dim=1, filters=filters, kernel_size=kernel_size, strides=strides, padding=padding,
            activation=activation, w_init=w_init, uniform=uniform, gain=gain, groups=groups,
            dilation=dilation, bias=bias,
        )


class Conv2DTranspose(ConvTransposeND):
    """Apply ConvTransposeND to (N, C_in, H, W), returning (N, filters, H_out, W_out).

    See ConvTransposeND for parameters and the output formula with dim fixed to 2.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(
            dim=2, filters=filters, kernel_size=kernel_size, strides=strides, padding=padding,
            activation=activation, w_init=w_init, uniform=uniform, gain=gain, groups=groups,
            dilation=dilation, bias=bias,
        )


class Conv3DTranspose(ConvTransposeND):
    """Apply ConvTransposeND to (N, C_in, D, H, W), returning (N, filters, D_out, H_out, W_out).

    See ConvTransposeND for parameters and the output formula with dim fixed to 3.
    """
    def __init__(self, filters, kernel_size, strides=1, padding=0, activation='linear',
                 w_init='auto', uniform=False, gain=1, groups=1, dilation=1, bias=True):
        super().__init__(
            dim=3, filters=filters, kernel_size=kernel_size, strides=strides, padding=padding,
            activation=activation, w_init=w_init, uniform=uniform, gain=gain, groups=groups,
            dilation=dilation, bias=bias,
        )