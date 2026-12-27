from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from lunarlearn.nn.layers import RMSNorm
from lunarlearn.train.models.nlp._generation import _check_sizes, _DecoderLM


class LLaMA(_DecoderLM):
    """LLaMA language model (Touvron et al., 2023).

    n_layers decoder blocks x = x + attention(norm(x)), x = x + mlp(norm(x))
    use RMSNorm, rotary positions and the gated network
    (swish(x W1) * (x W3)) W2. After one more RMSNorm, a separate matrix
    projects to the vocabulary. No layer has a bias. The defaults give
    LLaMA-7B with 6 738 415 616 parameters.

    Args:
        vocab_size (int): Number of tokens (default 32000).
        d_model (int): Token width (default 4096).
        n_heads (int): Query heads, which must divide d_model (default 32).
        n_kv_heads (int): Key and value heads, which must divide n_heads
            (default 32). Fewer than n_heads gives the grouped-query
            attention of LLaMA 2.
        n_layers (int): Decoder blocks (default 32).
        ff_dim (int): Hidden width of the gated network (default 11008).
        max_len (int): Longest sequence for generate (default 2048).
        keep_prob (float): Dropout keep probability (default 1.0).
        pretrained (bool): Not available yet, must be False.

    Calling the model with IDs (N, T) returns raw logits (N, T, vocab_size), and
    the tuple (logits, attn, cache) only for return_attn=True or use_cache=True.

    Raises:
        ValueError: For sizes that are not positive integers, incompatible
            head counts or keep_prob outside (0, 1].
        NotImplementedError: If pretrained is True.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 4096,
        n_heads: int = 32,
        n_kv_heads: int = 32,
        n_layers: int = 32,
        ff_dim: int = 11008,
        max_len: int = 2048,
        keep_prob: float = 1.0,
        pretrained: bool = False
    ):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        _check_sizes(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
                     n_layers=n_layers, ff_dim=ff_dim, max_len=max_len)

        super().__init__()
        self.transformer = Transformer(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            max_len=max_len,
            pos_mode="rotary",
            n_dec_layers=n_layers,
            ff_dim=ff_dim,
            ff_activation="swiglu",
            keep_prob=keep_prob,
            attention=CausalScaledDotProductAttention,
            norm=RMSNorm,
            norm_position="pre",
            decoder_only=True,
            final_norm=True,
            output_bias=False,
            tie_weights=False
        )


class LLaMA7B(LLaMA):
    """LLaMA with 32 layers of width 4096 and 32 heads."""

    def __init__(self, vocab_size = 32000, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=4096,
                         n_heads=32,
                         n_kv_heads=32,
                         n_layers=32,
                         ff_dim=11008,
                         max_len=2048,
                         pretrained=pretrained)


class LLaMA13B(LLaMA):
    """LLaMA with 40 layers of width 5120 and 40 heads."""

    def __init__(self, vocab_size = 32000, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=5120,
                         n_heads=40,
                         n_kv_heads=40,
                         n_layers=40,
                         ff_dim=13824,
                         max_len=2048,
                         pretrained=pretrained)


class LLaMA30B(LLaMA):
    """LLaMA with 60 layers of width 6656 and 52 heads."""

    def __init__(self, vocab_size = 32000, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=6656,
                         n_heads=52,
                         n_kv_heads=52,
                         n_layers=60,
                         ff_dim=17920,
                         max_len=2048,
                         pretrained=pretrained)


class LLaMA65B(LLaMA):
    """LLaMA with 80 layers of width 8192 and 64 heads."""

    def __init__(self, vocab_size = 32000, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=8192,
                         n_heads=64,
                         n_kv_heads=64,
                         n_layers=80,
                         ff_dim=22016,
                         max_len=2048,
                         pretrained=pretrained)
