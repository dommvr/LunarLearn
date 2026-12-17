from lunarlearn.core import ops
from lunarlearn.nn.transformer.attention.scaled_dot_product_attention import ScaledDotProductAttention


class FlashAttentionLike(ScaledDotProductAttention):
    """Scaled attention with explicit, numerically stable softmax.

    Subtract the row maximum before exponentiation. This implementation
    materializes the score matrix. Weight dropout uses keep_prob (float,
    default 1.0).
    """

    def _softmax(self, scores):
        max_scores = ops.max(scores, axis=-1, keepdims=True)
        scores_exp = ops.exp(scores - max_scores)
        denom = ops.sum(scores_exp, axis=-1, keepdims=True)
        return scores_exp / denom
