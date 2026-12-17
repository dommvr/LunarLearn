from lunarlearn.core import ops
from lunarlearn.nn.transformer.attention.scaled_dot_product_attention import ScaledDotProductAttention


class LocalAttention(ScaledDotProductAttention):
    """Restrict scaled attention to keys within a symmetric window.

    Parameters
    ----------
    window_size : int, default=64
        Maximum absolute distance between a query and a visible key.
    keep_prob : float, default=1.0
        Probability of retaining an attention weight during training.
    """

    def __init__(self, window_size=64, keep_prob=1.0):
        super().__init__(keep_prob=keep_prob)
        self.window_size = window_size

    def _forward_with_offset(self, Q, K, V, mask, pos_mode, start_pos):
        B, H, T, _ = Q.shape
        S = K.shape[2]
        bias = self._position_bias(Q, K, pos_mode, start_pos)
        if mask is not None:
            mask = ops.expand(mask, (B, H, T, S))

        output = []
        for i in range(T):
            position = start_pos + i
            start = max(0, position - self.window_size)
            end = min(S, position + self.window_size + 1)

            Qi = Q[:, :, i:i+1, :]             # (B,H,1,D)
            Ki = K[:, :, start:end, :]         # (B,H,W,D)
            Vi = V[:, :, start:end, :]         # (B,H,W,D)

            local_bias = None if bias is None else bias[..., i:i+1, start:end]
            local_mask = None if mask is None else mask[..., i:i+1, start:end]
            out, _ = self._attend(Qi, Ki, Vi, local_mask, local_bias)
            output.append(out)

        output = ops.concatenate(output, axis=2)
        return output, None
