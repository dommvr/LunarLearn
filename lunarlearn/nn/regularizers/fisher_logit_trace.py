from lunarlearn.core import ops
from lunarlearn.nn.regularizers.base_regularizer import ActivityRegularizer, _master_precision


class FisherLogit(ActivityRegularizer):
    """
    Fisher (logit) trace proxy penalty on output probabilities.

    Set it as ``activity_regularizer`` of the layer that outputs probabilities,
    for example ``Dense(C, activation="softmax")`` or ``Dense(1, activation="sigmoid")``.
    For probabilities p of shape (N, C) the trace of the Fisher information
    with respect to the logits is, per sample,

        t_n = sum_k p_nk (1 - p_nk)

    and the penalty is lam * mean_n(t_n) ('mean') or lam * sum_n(t_n) ('sum').
    Only the forward probabilities are needed, no higher-order gradients.

    Args:
        lam (float): Strength of the regularization (default: 1e-4).
        reduce (str): 'mean' (default) or 'sum' over the batch.

    Raises:
        ValueError: If reduce is not 'mean' or 'sum'.
    """
    def __init__(self, lam: float = 1e-4, reduce: str = "mean"):
        super().__init__()
        self.lam = lam
        if reduce not in ("mean", "sum"):
            raise ValueError(f"reduce must be 'mean' or 'sum', got {reduce!r}")
        self.reduce = reduce

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return lam * reduce_n(sum_k p_nk (1 - p_nk)) for probabilities p = output.

        The penalty has the device and dtype of ``output``, whichever backend
        is active (D-136), except under autocast, where the formula uses master
        precision (D-236). Remaining arguments of the layer call are ignored.
        """
        with _master_precision(output) as output:
            # A Python scalar takes the device and dtype of output, unlike Tensor(1.0),
            # which would be created on the active device.
            per_sample = ops.sum(output * (1.0 - output), axis=-1)  # (N, C) -> (N,)
            reg = ops.mean(per_sample) if self.reduce == "mean" else ops.sum(per_sample)
            return reg * self.lam
