from lunarlearn.nn.layers import BaseLayer, LayerNorm
from lunarlearn.nn.transformer._norm import _make_norm
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention
from lunarlearn.nn.transformer.feedforward import FeedForward
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.core import Tensor

class EncoderBlock(BaseLayer):
    """Apply self-attention and a feed-forward layer.

    Parameters
    ----------
    d_model, n_heads : int
        Token width and number of query heads.
    pos_mode : str or None, default=None
        Position scheme for self-attention.
    att_keep_prob, ff_keep_prob : float, default=1.0
        Keep probabilities for self-attention and feed-forward.
    ff_layer1_nodes, ff_layer2_nodes : int, default=2048, 512
        Hidden and output widths. The output must match d_model.
    ff_activation : str, default="relu"
        Hidden activation.
    attention, norm : class, default=ScaledDotProductAttention, LayerNorm
        Attention kernel and normalization layer.
    norm_position : str, default="post"
        Use norm(x + s * f(x)) or, for "pre", x + s * f(norm(x)).
    res_scale : float, default=1.0
        Residual branch multiplier s.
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
                 pos_mode=None,
                 att_keep_prob=1.0,
                 ff_layer1_nodes=2048,
                 ff_layer2_nodes=512,
                 ff_activation="relu",
                 ff_keep_prob=1.0,
                 attention=ScaledDotProductAttention,
                 norm=LayerNorm,
                 norm_position="post",
                 res_scale=1.0,
                 max_len=None,
                 *, bias=False):
        super().__init__(trainable=True)
        self.mhattention = MultiHeadAttention(d_model, n_heads, None, attention, pos_mode,
                                              att_keep_prob, max_len=max_len, bias=bias)
        self.norm1 = _make_norm(norm, d_model)
        self.norm2 = _make_norm(norm, d_model)

        self.feedforward = FeedForward(ff_layer1_nodes, ff_layer2_nodes, ff_activation, ff_keep_prob)

        self.norm_position=norm_position
        self.res_scale = res_scale
    
    def forward(self, x: Tensor, mask=None, return_attn=False) -> Tensor:
        """Return hidden states shaped like x (B, T, D) and optional attention weights."""
        if self.norm_position == "pre":
            attn_out, attn, _ = self.mhattention(self.norm1(x), mask=mask)
            x = x + attn_out * self.res_scale

            ff_out = self.feedforward(self.norm2(x))
            out = x + ff_out * self.res_scale
        else:
            # Multi-head self-attention
            attn_out, attn, _ = self.mhattention(x, mask=mask)
            x = self.norm1(x + attn_out * self.res_scale)

            # Feed-forward network
            ff_out = self.feedforward(x)
            out = self.norm2(x + ff_out * self.res_scale)
        return (out, attn) if return_attn else (out, None)
