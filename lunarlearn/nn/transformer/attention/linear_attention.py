from lunarlearn.nn.layers import BaseLayer
from lunarlearn.core import Tensor, ops


class LinearAttention(BaseLayer):
    """Compute phi(Q) (phi(K)^T V) / (phi(Q) sum_s phi(K_s) + 1e-6).

    Parameters
    ----------
    feature_map : str, default="elu"
        Use ELU + 1 for "elu", ReLU for "relu", and the identity otherwise.
    keep_prob : float, default=1.0
        Probability of retaining an output element during training.
    """

    def __init__(self, feature_map="elu", keep_prob=1.0):
        super().__init__(trainable=False)
        self.keep_prob = keep_prob
        self.feature_map = feature_map

    def _phi(self, x: Tensor) -> Tensor:
        if self.feature_map == "elu":
            return ops.elu(x) + 1.0
        elif self.feature_map == "relu":
            return ops.relu(x)
        else:
            return x  # identity fallback

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, mask=None, pos_mode=None):
        """Return output (B, H, T, dv) and None without materializing weights.

        Q, K and V have shapes (B, H, T, d), (B, H, S, d) and (B, H, S, dv).
        The optional (B, S) mask selects keys. pos_mode is unused.
        """

        Qf = self._phi(Q)
        Kf = self._phi(K)

        # Apply mask (1 for keep, 0 for pad)
        if mask is not None:
            Kf = Kf * mask[:, None, :, None]

        # Compute key-value summary once
        KV = ops.matmul(ops.transpose(Kf, (0, 1, 3, 2)), V)  # (B,H,D,Dv)
        key_sum = ops.sum(Kf, axis=2, keepdims=True)  # (B,H,1,D)
        denom = ops.matmul(Qf, ops.transpose(key_sum, (0, 1, 3, 2)))  # (B,H,T,1)
        numer = ops.matmul(Qf, KV)
        out = numer / (denom + 1e-6)

        out = ops.dropout(out, self.keep_prob, self.training)
        return out, None
