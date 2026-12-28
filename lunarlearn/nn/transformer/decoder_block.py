import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers import BaseLayer, LayerNorm
from lunarlearn.nn.transformer._norm import _make_norm
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention
from lunarlearn.nn.transformer.feedforward import FeedForward
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention, ScaledDotProductAttention
from lunarlearn.core import Tensor


def _has_weights(state):
    if isinstance(state, dict):
        return any(_has_weights(value) for value in state.values())
    # The loader also accepts a scalar setting as an array without axes.
    return backend.is_array(state) and state.ndim > 0


def _skip_unused_layers(module, plan, state, prefix, names):
    """Remove from state the entries of layers that this module does not have.

    Older versions created every layer and saved the settings of those that
    never ran. Such an entry holds no weights, so nothing is lost. An entry
    with weights is reported as unexpected.
    """
    for name in names:
        if name in state and getattr(module, name) is None:
            if _has_weights(state.pop(name)):
                plan.unexpected.append(prefix + name)


class DecoderBlock(BaseLayer):
    """Apply self-attention, optional source attention and a feed-forward layer.

    Parameters
    ----------
    d_model, n_heads : int
        Token width and number of query heads.
    n_kv_heads : int or None, default=None
        KV heads, defaulting to n_heads.
    pos_mode : str or None, default=None
        Position scheme for self-attention.
    att1_keep_prob, att2_keep_prob, ff_keep_prob : float, default=1.0
        Keep probabilities for self-attention, cross-attention and feed-forward.
    ff_layer1_nodes, ff_layer2_nodes : int, default=2048, 512
        Hidden and output widths. The output must match d_model.
    ff_activation : str, default="relu"
        Hidden activation.
    attention, norm : class, default=ScaledDotProductAttention, LayerNorm
        Attention kernel and normalization layer. With
        CausalScaledDotProductAttention or its subclass, cross-attention uses
        ScaledDotProductAttention. The causal mask hides later target
        positions, but the source is known in full (Vaswani et al., 2017).
    norm_position : str, default="post"
        Use norm(x + s * f(x)) or, for "pre", x + s * f(norm(x)).
    res_scale : float, default=1.0
        Residual branch multiplier s.
    use_cross_attn : bool, default=True
        Include attention over the encoder context. If False, cross_attn and
        its normalization norm2 are None.
    max_len : int or None, default=None
        Positive length for relative self-attention. Each head learns biases
        for distances from 1 - max_len to max_len - 1. None uses the length
        of the first self-attention call.
    bias : bool, default=False
        Add biases to all attention projections.
    """

    def __init__(self,
                 d_model,
                 n_heads,
                 n_kv_heads=None,
                 pos_mode=None,
                 att1_keep_prob=1.0,
                 att2_keep_prob=1.0,
                 ff_layer1_nodes=2048,
                 ff_layer2_nodes=512,
                 ff_activation="relu",
                 ff_keep_prob=1.0,
                 attention=ScaledDotProductAttention,
                 norm=LayerNorm,
                 norm_position="post",
                 res_scale=1.0,
                 use_cross_attn=True,
                 max_len=None,
                 *, bias=False):
        super().__init__(trainable=True)
        self.self_attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, attention, pos_mode,
                                            att1_keep_prob, max_len=max_len, bias=bias)
        # A layer that never runs would stay without weights, so do not create it.
        self.cross_attn = None
        if use_cross_attn:
            # Every target position may read the whole source, so a causal kernel must not cut it.
            causal = isinstance(attention, type) and issubclass(attention, CausalScaledDotProductAttention)
            cross_attention = ScaledDotProductAttention if causal else attention
            self.cross_attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, cross_attention, pos_mode,
                                                 att2_keep_prob, bias=bias)

        self.norm1 = _make_norm(norm, d_model)
        self.norm2 = _make_norm(norm, d_model) if use_cross_attn else None
        self.norm3 = _make_norm(norm, d_model)

        self.feedforward = FeedForward(ff_layer1_nodes, ff_layer2_nodes, ff_activation, ff_keep_prob)

        self.norm_position = norm_position
        self.res_scale = res_scale
        self.use_cross_attn = use_cross_attn

    def _plan_load(self, plan, state, prefix):
        _skip_unused_layers(self, plan, state, prefix, ("cross_attn", "norm2"))
        super()._plan_load(plan, state, prefix)

    def forward(self, x: Tensor, mask=None, context=None, return_attn=False, cache=None, use_cache=False):
        """Return hidden states (B, T, D), optional attention maps and optional cache.

        For input x (B, T, D) and context (B, S, D), mask can be a self-attention
        keep mask or a pair (self_mask, cross_mask). Both maps and cache use
        "self" and "cross" keys. Pass the previous cache for the same source
        and set use_cache=True to obtain the next one.
        """
        self_mask, cross_mask = mask if isinstance(mask, tuple) else (mask, None)
        self_cache = cache["self"] if cache is not None else None
        cross_cache = cache["cross"] if cache is not None else None
        attn2 = cache2 = None
        if self.norm_position == "pre":
            attn1_out, attn1, cache1 = self.self_attn(self.norm1(x), mask=self_mask, cache=self_cache, use_cache=use_cache)
            x = x + attn1_out * self.res_scale

            if self.use_cross_attn:
                attn2_out, attn2, cache2 = self.cross_attn(self.norm2(x), context=context, mask=cross_mask,
                                                         cache=cross_cache, use_cache=use_cache)
                x = x + attn2_out * self.res_scale

            ff_out = self.feedforward(self.norm3(x))
            out = x + ff_out * self.res_scale
        else:
            attn1_out, attn1, cache1 = self.self_attn(x, mask=self_mask, cache=self_cache, use_cache=use_cache)
            x = self.norm1(x + attn1_out * self.res_scale)

            if self.use_cross_attn:
                attn2_out, attn2, cache2 = self.cross_attn(x, context=context, mask=cross_mask,
                                                         cache=cross_cache, use_cache=use_cache)
                x = self.norm2(x + attn2_out * self.res_scale)

            ff_out = self.feedforward(x)
            out = self.norm3(x + ff_out * self.res_scale)

        new_cache = {"self": cache1, "cross": cache2} if use_cache else None
        maps = {"self": attn1, "cross": attn2} if return_attn else None
        return out, maps, new_cache
