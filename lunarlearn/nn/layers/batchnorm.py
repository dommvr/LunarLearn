from math import prod

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops


class BatchNorm(BaseLayer):
    """
    Normalize each channel over the batch and all spatial dimensions.

    The output is W * (Z - mean) / sqrt(variance + epsilon) + b.
    Training uses the batch variance with divisor n, where n is the number
    of values per channel. Evaluation uses running estimates updated with
    the batch mean and the sample variance with divisor n - 1.

    Parameters
    ----------
    ndim : int
        Number of spatial dimensions. BatchNorm1D also accepts (N, C).
    momentum : float, optional
        Fraction of previous statistics retained, in (0, 1). Default is 0.9.
        The current batch contributes 1 - momentum.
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
        Initializes scale, shift, running mean, and running variance parameters.
    forward(Z: Tensor) -> Tensor
        Normalizes input activations, applies scale and shift, and returns the result.
    """
    def __init__(self, ndim, momentum=0.9, epsilon=1e-5, zero_init=False):

        xp = backend.xp
        # Validate momentum
        if not isinstance(momentum, (float, int)):
            raise ValueError("momentum must be a float")
        if not (0 < momentum < 1):
            raise ValueError("momentum must be in the range (0, 1)")

        # Validate epsilon
        if not isinstance(epsilon, (float, int)):
            raise ValueError("epsilon must be a float")
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        
        super().__init__(trainable=True)

        self.ndim = ndim

        self.momentum = xp.array(momentum, dtype=backend.DTYPE)
        self.epsilon = xp.array(epsilon, dtype=backend.DTYPE)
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
            If training with a single value per channel.
        """
        if self.W is None or self.b is None:
            self.initialize(Z.shape[1:])
            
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
            if n == 1:
                raise ValueError(f"Training requires more than one value per channel, got shape {Z.shape}")

            mean = ops.mean(Z, axis=axis, keepdims=True)
            var = ops.var(Z, axis=axis, keepdims=True)

            # Only the population estimate needs Bessel's correction.
            running_mean *= self.momentum
            running_mean += (1 - self.momentum) * mean.data
            running_var *= self.momentum
            running_var += (1 - self.momentum) * var.data * (n / (n - 1))

            Z_centered = Z - mean
            std_inv = 1.0 / ops.sqrt(var + self.epsilon)

            Z_norm = Z_centered * std_inv

            A = W * Z_norm + b

        else:
            
            denom = ops.sqrt(running_var + self.epsilon)
            inv_denom = 1.0 / denom
            Z_norm = (Z - running_mean) * inv_denom
            A = W * Z_norm + b

        return A
