from lunarlearn.nn.layers.batchnorm import BatchNorm


class BatchNorm1D(BatchNorm):
    """
    Normalize (N, C) or (N, C, L) inputs per channel, preserving shape.

    Compute W * (x - mean) / sqrt(variance + epsilon) + b. Training
    updates the running statistics for nonempty batches. Setting frozen
    or calling freeze() freezes only W and b. Call eval() to stop updates
    to the running buffers and use them for normalization.

    Parameters
    ----------
    momentum : float, optional
        Fraction of previous statistics retained, in (0, 1). Default is 0.9.
        Here momentum=0.9 corresponds to momentum=0.1 in PyTorch.
    epsilon : float, optional
        Positive constant added to the variance. Default is 1e-5.
    zero_init : bool, optional
        Initialize the scale to zero instead of one. Default is False.

    Raises
    ------
    ValueError
        If momentum, epsilon or input rank is invalid, or training has
        exactly one value per channel.
    """
    def __init__(self, momentum=0.9, epsilon=1e-5, zero_init=False):
        super().__init__(ndim=1, momentum=momentum, epsilon=epsilon, zero_init=zero_init)
