from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import CausalScaledDotProductAttention
from lunarlearn.nn.layers import LayerNorm
from lunarlearn.train.models.nlp._generation import _check_sizes, _DecoderLM


class GPT2(_DecoderLM):
    """GPT-2 language model (Radford et al., 2019).

    Token and learned position embeddings feed n_layers decoder blocks
    x = x + attention(norm(x)), x = x + mlp(norm(x)) with biases in all
    projections. After one more LayerNorm, logits = h @ W.T reuse the token
    embedding W without a bias. The defaults give the smallest published
    model with 124 439 808 parameters.

    Differences from the publication: dropout follows the token embedding
    instead of its sum with the positions, and the residual projections are
    not scaled by 1 / sqrt(2 * n_layers) at initialization.

    Args:
        vocab_size (int): Number of tokens (default 50257).
        d_model (int): Token width (default 768). The MLP is 4 * d_model wide.
        n_heads (int): Attention heads, which must divide d_model (default 12).
        n_layers (int): Decoder blocks (default 12).
        max_len (int): Number of learned positions (default 1024).
        keep_prob (float): Dropout keep probability (default 0.9).
        pretrained (bool): Not available yet, must be False.

    Calling the model with IDs (N, T) returns raw logits (N, T, vocab_size), and
    the tuple (logits, attn, cache) only for return_attn=True or use_cache=True.

    Raises:
        ValueError: For sizes that are not positive integers, heads that do not
            divide d_model or keep_prob outside (0, 1].
        NotImplementedError: If pretrained is True.
    """

    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        max_len: int = 1024,
        keep_prob: float = 0.9,
        pretrained: bool = False
    ):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        _check_sizes(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len)

        super().__init__()
        self.transformer = Transformer(
            d_model=d_model,
            n_heads=n_heads,
            vocab_size=vocab_size,
            max_len=max_len,
            pos_mode="learnable",
            n_dec_layers=n_layers,
            ff_dim=d_model * 4,
            ff_activation="gelu",
            keep_prob=keep_prob,
            attention=CausalScaledDotProductAttention,
            norm=LayerNorm,
            norm_position="pre",
            decoder_only=True,
            bias=True,
            final_norm=True,
            output_bias=False
        )


class GPT2Small(GPT2):
    """GPT-2 with 124 439 808 parameters for 50257 tokens (12 layers of width 768)."""

    def __init__(self, vocab_size, pretrained=False):
        super().__init__(vocab_size=vocab_size,
                         d_model=768,
                         n_heads=12,
                         n_layers=12,
                         pretrained=pretrained)


class GPT2Medium(GPT2):
    """GPT-2 with 354 823 168 parameters for 50257 tokens (24 layers of width 1024)."""

    def __init__(self, vocab_size, pretrained=False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1024,
                         n_heads=16,
                         n_layers=24,
                         pretrained=pretrained)


class GPT2Large(GPT2):
    """GPT-2 with 774 030 080 parameters for 50257 tokens (36 layers of width 1280)."""

    def __init__(self, vocab_size, pretrained=False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1280,
                         n_heads=20,
                         n_layers=36,
                         pretrained=pretrained)


class GPT2XL(GPT2):
    """GPT-2 with 1 557 611 200 parameters for 50257 tokens (48 layers of width 1600)."""

    def __init__(self, vocab_size, pretrained=False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1600,
                         n_heads=25,
                         n_layers=48,
                         pretrained=pretrained)
