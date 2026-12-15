from lunarlearn.core import ops
from lunarlearn.core.tensor.utils import ensure_tensor
from lunarlearn.nn.transformer.attention.scaled_dot_product_attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.utils.masks import merge_masks


class CausalScaledDotProductAttention(ScaledDotProductAttention):
    """Apply scaled attention only to keys at or before each query position.

    The causal mask intersects the optional keep mask. Cached keys precede
    the current queries. Weight dropout uses keep_prob (float, default 1.0).
    """

    def _forward_with_offset(self, Q, K, V, mask, pos_mode, start_pos):
        T, S = Q.shape[2], K.shape[2]
        causal = ops.tril(ops.ones((T, S)), k=start_pos)
        if mask is not None:
            mask = ensure_tensor(mask, like=Q)
        mask = merge_masks(causal_mask=causal, pad_mask=mask)
        return super()._forward_with_offset(Q, K, V, mask, pos_mode, start_pos)
