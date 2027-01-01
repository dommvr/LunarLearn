import lunarlearn.core.backend.backend as backend
from lunarlearn.core.backend import kernels
from lunarlearn.nn.layers import BaseLayer
from lunarlearn.core import Tensor, Parameter, ops
from lunarlearn.core.tensor.utils import unbroadcast
from lunarlearn.nn.transformer.utils.positional_encoding import _alibi_bias


class ScaledDotProductAttention(BaseLayer):
    """Compute softmax(Q K^T / sqrt(d) + bias) V for each head.

    Parameters
    ----------
    keep_prob : float, default=1.0
        Probability of retaining an attention weight during training.

    Attributes
    ----------
    rel_bias : Parameter or None
        One learned value per head and signed distance in relative mode.
        The first call sets the range unless initialize is called explicitly.
        Larger distances share the nearest endpoint and accumulate its gradient.
    """

    def __init__(self, keep_prob=1.0):
        super().__init__(trainable=False)
        self.keep_prob = keep_prob
        self.rel_bias = None

    def initialize(self, n_heads, max_len):
        """Learn offsets from 1 - max_len to max_len - 1 for n_heads heads."""
        xp = backend.xp
        # A saved table may cover a longer sequence than the first decoding step.
        saved = getattr(self, "_pending_state", {}).get("rel_bias")
        width = saved["master_data"].shape[1] if saved is not None else 2 * max_len - 1
        self.rel_bias = Parameter(xp.zeros((n_heads, width)), requires_grad=True)
        self.trainable = True
        self._apply_param_settings()

    def _position_bias(self, Q, K, pos_mode, start_pos):
        if pos_mode == "alibi":
            return _alibi_bias(Q, K, start_pos)
        if pos_mode != "relative":
            return None

        xp = backend.get_array_module(Q.data, K.data)
        heads, length = Q.shape[1:3]
        max_len = max(start_pos + length, K.shape[2])
        if self.rel_bias is None:
            self.initialize(heads, max_len)

        table = self.rel_bias.to_compute()
        center = table.shape[1] // 2
        queries = xp.arange(start_pos, start_pos + length)
        offsets = queries[:, None] - xp.arange(K.shape[2])
        return table[:, center + xp.clip(offsets, -center, center)]  # (H, T, S), shared across the batch

    def _softmax(self, scores):
        return ops.softmax(scores, axis=-1)

    def _scores_composite(self, product, scale, mask, bias):
        scores = product * scale
        if bias is not None:
            scores = scores + bias

        # A local window can lie entirely beyond the last key when T > S.
        # An empty weighted sum is zero, but softmax has no maximum here.
        if product.shape[-1] == 0:
            return scores

        if mask is not None:
            # Empty rows need finite logits to avoid -inf - (-inf) in softmax.
            scores = ops.where(mask, scores, -float("inf"))
            scores = ops.where(mask.any(axis=-1, keepdims=True), scores, 0.0)

        attn = self._softmax(scores)
        if mask is not None:
            attn = ops.where(mask, attn, 0.0)
        return attn

    def _scores(self, product, scale, mask, bias):
        cls = type(self)
        if (bias is not None or not product.data.size
                or cls._softmax is not ScaledDotProductAttention._softmax
                or cls._attend is not ScaledDotProductAttention._attend
                or not kernels.usable(product.data, allow_half=True)):
            return self._scores_composite(product, scale, mask, bias)

        if mask is not None:
            xp = ops._array_module(product, mask)
            raw = mask.data if isinstance(mask, (Tensor, Parameter)) else mask
            mask = ops._own_argument(raw, xp, ops._tracks_grad(product), dtype=bool)
        # Round the visible weights once. Save full precision for the projection.
        p = kernels.attention_scores(product.data, scale, mask)
        out = Tensor._from_result(p, product.dtype)
        out.is_leaf = False
        out.grad_fn = "attention_scores"

        def _backward(grad):
            dx = kernels.attention_scores(p, scale, mask, grad.astype(product.dtype, copy=False))
            product._accumulate_grad(unbroadcast(dx, product.shape))

        def replay(value):
            return self._scores_composite(value, scale, mask, None)

        return ops._record_fusion(out, _backward, replay, product)

    def _attend(self, Q, K, V, mask, bias):
        product = ops.matmul(Q, ops.transpose(K, (0, 1, 3, 2)))
        attn = self._scores(product, Q.shape[-1] ** -0.5, mask, bias)
        if K.shape[2] == 0:
            return ops.matmul(attn, V), attn
        attn = ops.dropout(attn, self.keep_prob, self.training)
        return ops.matmul(attn, V), attn

    def _forward_with_offset(self, Q, K, V, mask, pos_mode, start_pos):
        bias = self._position_bias(Q, K, pos_mode, start_pos)
        return self._attend(Q, K, V, mask, bias)

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, mask=None, pos_mode=None):
        """Attend to keys and return output (B, H, T, dv) and weights (B, H, T, S).

        Q, K and V have shapes (B, H, T, d), (B, H, S, d) and (B, H, S, dv).
        The optional keep mask broadcasts to the weights. Fully masked rows
        give zero output and zero gradients. Set pos_mode to "alibi" or
        "relative" for positional bias (default None). Local attention
        returns None for weights.
        """
        return self._forward_with_offset(Q, K, V, mask, pos_mode, 0)

