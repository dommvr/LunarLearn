from lunarlearn.core.tensor.utils import ensure_tensor
from lunarlearn.nn.transformer.attention.scaled_dot_product_attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.utils.masks import make_causal_mask, merge_masks


class CausalScaledDotProductAttention(ScaledDotProductAttention):
    """Apply scaled attention only to keys at or before each query position.

    For T queries and S keys, intersect the optional keep mask with the
    shared causal window j <= start_pos + i. Cached keys precede the
    current queries. Weight dropout uses keep_prob (float, default 1.0).
    """

    def _forward_with_offset(self, Q, K, V, mask, pos_mode, start_pos):
        T, S = Q.shape[2], K.shape[2]
        if mask is not None:
            mask = ensure_tensor(mask, like=Q)
        # Query i can attend to key j iff j <= start_pos + i. If the first query
        # already sees the last key, as in decoding one token at a time, all
        # queries see all keys. An (S, S) mask would then only cost time.
        if S > start_pos + 1:
            # Reuse the shared triangle across layers, including rectangular cache windows.
            end = start_pos + T
            causal = make_causal_mask(max(S, end))[..., start_pos:end, :S]
            mask = merge_masks(causal_mask=causal, pad_mask=mask)
        return super()._forward_with_offset(Q, K, V, mask, pos_mode, start_pos)
