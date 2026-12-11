from lunarlearn.nn.layers import BaseLayer, LayerNorm
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention
from lunarlearn.nn.transformer.feedforward import FeedForward
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.core import Tensor

class DecoderBlock(BaseLayer):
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
                 use_cross_attn=True): #pre
        super().__init__(trainable=True)
        self.self_attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, attention, pos_mode, att1_keep_prob)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, attention, pos_mode, att2_keep_prob)

        self.norm1 = norm(axis=-1)
        self.norm2 = norm(axis=-1)
        self.norm3 = norm(axis=-1)

        self.feedforward = FeedForward(ff_layer1_nodes, ff_layer2_nodes, ff_activation, ff_keep_prob)

        self.norm_position = norm_position
        self.res_scale = res_scale
        self.use_cross_attn = use_cross_attn

    def forward(self, x: Tensor, mask=None, context=None, return_attn=False, cache=None, use_cache=False) -> Tensor:
        if self.norm_position == "pre":
            attn1_out, attn1, cache1 = self.self_attn(self.norm1(x), mask=mask, cache=cache, use_cache=use_cache)
            x = x + attn1_out * self.res_scale

            if self.cross_attn:
                attn2_out, attn2, cache2 = self.cross_attn(self.norm2(x), context=context, cache=cache, use_cache=use_cache)
                x = x + attn2_out * self.res_scale

            ff_out = self.feedforward(self.norm3(x))
            out = x + ff_out * self.res_scale
        else:
            attn1_out, attn1, cache1 = self.self_attn(x, mask=mask, cache=cache, use_cache=use_cache)
            x = self.norm1(x + attn1_out * self.res_scale)

            if self.cross_attn:
                attn2_out, attn2, cache2 = self.cross_attn(x, context=context, cache=cache, use_cache=use_cache)
                x = self.norm2(x + attn2_out * self.res_scale)

            ff_out = self.feedforward(x)
            out = self.norm3(x + ff_out * self.res_scale)



        # Only self-attn uses cache
        new_cache = cache1 if use_cache else None

        return (
            out,
            {"self": attn1, "cross": attn2 if self.use_cross_attn else None},
            new_cache
        ) if return_attn else (out, None, new_cache)