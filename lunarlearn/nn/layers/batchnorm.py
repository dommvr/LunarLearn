from math import prod
from numbers import Real

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.nn.layers._normalization import _affine_normalize
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter


class BatchNorm(BaseLayer):
    """
    Normalize each channel over the batch and all spatial dimensions.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.
    Training uses the batch variance with divisor n, where n is the number
    of values per channel. Evaluation uses running estimates updated with
    the batch mean and the sample variance with divisor n - 1.

    Empty batches leave both estimates unchanged. The running statistics
    are buffers. Setting frozen or calling freeze() freezes only W and b.
    Call eval() to stop updates to the running statistics.

    Under autocast, normalization and the affine transform use backend.DTYPE
    (normally float32). The input gradient retains the input dtype.

    The layer is one operation in the autograd graph, so an activation hook on
    its input runs once, on the layer output.

    Parameters
    ----------
    ndim : int
        Number of spatial dimensions. BatchNorm1D also accepts (N, C).
    momentum : float, optional
        Fraction of previous statistics retained, in (0, 1). Default is 0.9.
        The current batch contributes 1 - momentum, so momentum=0.9
        corresponds to momentum=0.1 in PyTorch.
    epsilon : float, optional
        Positive constant added to the variance. Default is 1e-5.
    zero_init : bool, optional
        Initialize the scale to zero instead of one. Default is False.

    Attributes
    ----------
    W, b : Parameter
        Scale and shift with shape (1, C) followed by one singleton
        dimension for each spatial axis of the initial input.
    running_mean, running_var : ndarray
        Per-channel estimates with the same shape as W.
    output_shape : tuple
        Input shape without the batch dimension.

    Raises
    ------
    ValueError
        If momentum is outside (0, 1) or epsilon is not positive.

    Methods
    -------
    initialize(input_shape)
        Initialize scale and shift parameters and running statistics.
    forward(Z: Tensor) -> Tensor
        Normalizes input activations, applies scale and shift, and returns the result.
    """
    def __init__(self, ndim, momentum=0.9, epsilon=1e-5, zero_init=False):

        if not isinstance(momentum, Real) or not 0 < momentum < 1:
            raise ValueError(f"momentum must be in (0, 1), got {momentum}")
        if not isinstance(epsilon, Real) or not epsilon > 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        super().__init__(trainable=True)

        self.ndim = ndim

        self.momentum = float(momentum)
        self.epsilon = float(epsilon)
        self.zero_init = zero_init

        self.custom_hook_metrics = ["running_mean", "running_var"]

    def initialize(self, input_shape):
        """
        Allocate parameters and running statistics for each channel.

        Parameters
        ----------
        input_shape : tuple
            Shape (C, *spatial) without the batch dimension.

        Raises
        ------
        ValueError
            If input_shape is None.
        """

        xp = backend.xp
        # Validate input_shape 
        if input_shape is None:
            raise ValueError("input_shape must be provided to initialize the layer")
        
        n_C_prev = input_shape[0]
        shape = (1, n_C_prev) + (1,) * (len(input_shape) - 1)

        W = xp.ones(shape, dtype=backend.DTYPE)
        b = xp.zeros(shape, dtype=backend.DTYPE)

        if self.zero_init:
            W = xp.zeros(shape, dtype=backend.DTYPE)

        self.W = Parameter(W, requires_grad=True)
        self.b = Parameter(b, requires_grad=True)
        self.W.unit_axes = self.b.unit_axes = ()

        self._apply_param_settings()

        self.running_mean = xp.zeros(shape, dtype=backend.DTYPE)
        self.running_var = xp.ones(shape, dtype=backend.DTYPE)

        self.output_shape = input_shape

    def forward(self, Z: Tensor) -> Tensor:
        """
        Normalize the input using batch statistics in training or running
        statistics in evaluation. Only training updates the estimates.

        Parameters
        ----------
        Z : Tensor
            Input of shape (N, C, *spatial), including (N, C) for BatchNorm1D.

        Returns
        -------
        Tensor
            Scaled and shifted activations with the same shape as Z.

        Raises
        ------
        ValueError
            If the rank is invalid or training has exactly one value per channel.
        """
        if Z.ndim != self.ndim + 2 and not (self.ndim == 1 and Z.ndim == 2):
            expected = "2D or 3D" if self.ndim == 1 else f"{self.ndim + 2}D"
            raise ValueError(f"Expected {expected} input, got {Z.ndim}D with shape {Z.shape}")

        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])

        if amp.STATE.enabled:
            with amp.autocast(enabled=False):
                cast = Z.astype(backend.DTYPE, copy=False)
                cast._activation_hooks = Z._activation_hooks.copy()
                return self._normalize(cast)
        return self._normalize(Z)

    def _normalize(self, Z):
        W = self.W.to_compute()
        b = self.b.to_compute()
        # A single BatchNorm1D can alternate between matrices and sequences.
        shape = (1, Z.shape[1]) + (1,) * (Z.ndim - 2)
        if W.shape != shape:
            W = W.reshape(*shape)
            b = b.reshape(*shape)
        running_mean = self.running_mean.reshape(shape)
        running_var = self.running_var.reshape(shape)

        if self.training:
            axis = (0,) + tuple(range(2, Z.ndim))
            n = prod(Z.shape[i] for i in axis)
            if n == 0:
                # Preserve the affine gradient paths without reducing empty axes.
                return W * Z + b
            if n == 1:
                raise ValueError(f"Training requires more than one value per channel, got shape {Z.shape}")

            A, mean, var = _affine_normalize(Z, W, b, self.epsilon, axis=axis, name="batch_norm")

            # Only the population estimate needs Bessel's correction.
            running_mean *= self.momentum
            running_mean += (1 - self.momentum) * mean
            running_var *= self.momentum
            running_var += (1 - self.momentum) * var * (n / (n - 1))

        else:
            # The running estimates are constants here, so the layer is affine in Z.
            A, _, _ = _affine_normalize(
                Z, W, b, self.epsilon, mean=running_mean, var=running_var, name="batch_norm"
            )

        return A
