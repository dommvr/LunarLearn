import numpy as np

from lunarlearn.nn import Module
from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.utils.masks import make_causal_mask, make_pad_mask, merge_masks
from lunarlearn.nn.layers import LayerNorm
from lunarlearn.train.models.nlp._generation import _check_ids, _check_sizes, _generate


class T5(Module):
    """Encoder-decoder for text-to-text tasks in the style of T5 (Raffel et al., 2020).

    Encoder blocks read the whole source. Decoder blocks see earlier target
    tokens and, through cross-attention, the source. Both stacks normalize the
    input of each residual branch and share one token embedding W with the output.

    Differences from the publication: learned absolute positions instead of
    relative position biases, GELU instead of ReLU, LayerNorm with an offset, no
    normalization after the encoder, and logits z @ W.T + b with a dense layer
    z = dropout(gelu(norm(h) A + a)) instead of a scaled z = norm(h). The parameter
    counts therefore differ from the published ones.

    Args:
        vocab_size (int): Number of tokens (default 32128).
        d_model (int): Token width (default 768).
        n_heads (int): Attention heads, which must divide d_model (default 12).
        n_enc_layers (int): Encoder blocks (default 12).
        n_dec_layers (int): Decoder blocks (default 12).
        ff_dim (int): Hidden width of the feed-forward network (default 3072).
        max_len (int): Number of learned positions in each stack (default 512).
        keep_prob (float): Dropout keep probability (default 0.9).
        pretrained (bool): Not available yet, must be False.

    Raises:
        ValueError: For sizes that are not positive integers, heads that do not
            divide d_model or keep_prob outside (0, 1].
        NotImplementedError: If pretrained is True.
    """

    def __init__(
        self,
        vocab_size: int = 32128,
        d_model: int = 768,
        n_heads: int = 12,
        n_enc_layers: int = 12,
        n_dec_layers: int = 12,
        ff_dim: int = 3072,
        max_len: int = 512,
        keep_prob: float = 0.9,
        pretrained: bool = False
    ):
        if pretrained:
            raise NotImplementedError(f"Pretrained weights are not available for {type(self).__name__} yet.")
        _check_sizes(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_enc_layers=n_enc_layers,
                     n_dec_layers=n_dec_layers, ff_dim=ff_dim, max_len=max_len)

        super().__init__()
        self.transformer = Transformer(d_model=d_model,
                                       n_heads=n_heads,
                                       vocab_size=vocab_size,
                                       max_len=max_len,
                                       pos_mode="learnable",
                                       n_enc_layers=n_enc_layers,
                                       n_dec_layers=n_dec_layers,
                                       ff_dim=ff_dim,
                                       ff_activation="gelu",
                                       keep_prob=keep_prob,
                                       attention=ScaledDotProductAttention,
                                       norm=LayerNorm,
                                       norm_position="pre",
                                       use_output_head=True)

    def forward(self, input_ids, decoder_input_ids=None, pad_idx=None, return_attn=False, *,
                cache=None, use_cache=False):
        """Return the logits of the next target token at every position.

        Args:
            input_ids (Tensor): Source IDs (N, S).
            decoder_input_ids (Tensor, optional): Target IDs (N, T), defaulting to
                input_ids. With a cache, only the new tokens.
            pad_idx (int, optional): Token hidden from attention in both sequences. Default is None.
            return_attn (bool): Also return attention maps (default False).
            cache (list, optional): Cache returned by the previous call for the same source.
            use_cache (bool): Also return the updated cache (default False).

        Returns:
            Tensor: Raw logits (N, T, vocab_size). With return_attn=True or
                use_cache=True, the tuple (logits, attn, cache) instead, in
                which the part that was not requested is None or empty.

        Raises:
            IndexError: For an ID outside [0, vocab_size).
            ValueError: If either sequence exceeds max_len.
        """
        if decoder_input_ids is None:
            decoder_input_ids = input_ids
        output = self.transformer(input_ids, tgt=decoder_input_ids, pad_idx=pad_idx, return_attn=return_attn,
                                  cache=cache, use_cache=use_cache)
        return output if return_attn or use_cache else output[0]

    def _project(self, hidden):
        """Map decoder states to logits, as the last part of Transformer.forward."""
        net = self.transformer
        hidden = net.out_head(hidden)
        if net.linear.W is None:
            # Let Dense create its bias and restore a loaded state before tying W.
            net.linear.initialize(hidden.shape[1:])
            net.linear.W = net.enc_embedding.W
        return net.linear(hidden)

    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None, top_p=1.0,
                 do_sample=False, eos_id=None, pad_idx=None, use_cache=True, stream=False,
                 decoder_start_id=0):
        """Write a target for every source, one token at a time.

        The encoder runs once. The target starts with decoder_start_id, which is
        hidden from attention if it equals pad_idx, as in forward. Tokens are
        chosen as in GPT2.generate, and the model gets its training mode back
        after each token.

        Args:
            input_ids (Tensor or array): Integer source IDs (N, S).
            max_new_tokens (int): Limit of new tokens (default 50).
            temperature (float): Positive divisor of the logits (default 1.0).
            top_k (int, optional): Number of candidates. Default is None, no limit.
            top_p (float): Probability of the nucleus in (0, 1] (default 1.0).
            do_sample (bool): Sample instead of taking the maximum (default False).
            eos_id (int, optional): Token that ends a row. A finished row continues
                with pad_idx, or with eos_id if pad_idx is None. Decoding stops
                when all rows have ended.
            pad_idx (int, optional): Token hidden from attention. Default is None.
            use_cache (bool): Feed only the new token and reuse the keys and values
                of earlier ones (default True). False recomputes the whole target.
            stream (bool): Return a generator of new tokens (default False).
            decoder_start_id (int): First target token (default 0, the padding token of T5).

        Returns:
            Tensor: int64 targets (N, 1 + new) including the start token. With
                stream=True, a generator of int64 tensors (N, 1).

        Raises:
            ValueError: Before the first forward pass, for invalid options, IDs that
                are not integers of shape (N, S), S > max_len or 1 + max_new_tokens > max_len.
        """
        input_ids = _check_ids(input_ids)
        # _generate checks the target. The source has a position table of its own.
        length, max_len = input_ids.shape[1], self.transformer.enc_pos_encoding.max_len
        if length > max_len:
            raise ValueError(f"The source has {length} tokens, more than max_len={max_len}. Shorten it.")
        source_mask = make_pad_mask(input_ids, pad_idx)
        source = None

        def step(tokens, prefix, cache):
            nonlocal source
            if source is None:
                source = self.transformer.encoder(input_ids, mask=source_mask)
            # Rows are the new positions, columns also include the cached ones. A single
            # new token follows all the others, so no key lies in its future.
            length = tokens.shape[1]
            causal = make_causal_mask(length)[:, :, prefix:] if length - prefix > 1 else None
            target_mask = merge_masks(make_pad_mask(tokens, pad_idx), causal)
            hidden, _, cache = self.transformer.decoder(tokens[:, prefix:], mask=(target_mask, source_mask),
                                                        context=source, cache=cache, use_cache=use_cache)
            # Only the last position chooses the next token.
            return self._project(hidden[:, -1:]), cache

        first = np.full((input_ids.shape[0], 1), decoder_start_id, dtype=np.int64)
        return _generate(self, step, input_ids, first, max_new_tokens=max_new_tokens,
                         temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
                         eos_id=eos_id, pad_idx=pad_idx, stream=stream)


class T5Small(T5):
    """T5 with 6 layers per stack of width 512 and 8 heads."""

    def __init__(self, vocab_size, pretrained = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=512,
                         n_heads=8,
                         n_enc_layers=6,
                         n_dec_layers=6,
                         ff_dim=2048,
                         pretrained=pretrained)


class T5Base(T5):
    """T5 with 12 layers per stack of width 768 and 12 heads."""

    def __init__(self, vocab_size, pretrained = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=768,
                         n_heads=12,
                         n_enc_layers=12,
                         n_dec_layers=12,
                         ff_dim=3072,
                         pretrained=pretrained)


class T5Large(T5):
    """T5 with 24 layers per stack of width 1024 and 16 heads."""

    def __init__(self, vocab_size, pretrained = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1024,
                         n_heads=16,
                         n_enc_layers=24,
                         n_dec_layers=24,
                         ff_dim=4096,
                         pretrained=pretrained)


class T53B(T5):
    """T5 with 24 layers per stack, width 1024 and ff_dim=16384.

    The published model has 32 heads of 128 dimensions, so its projections are
    4096 wide. MultiHeadAttention always splits d_model between the heads, so
    this class uses 16 heads of 64 dimensions and has fewer parameters.
    """

    def __init__(self, vocab_size, pretrained = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1024,
                         n_heads=16,
                         n_enc_layers=24,
                         n_dec_layers=24,
                         ff_dim=16384,
                         pretrained=pretrained)


class T511B(T5):
    """T5 with 24 layers per stack, width 1024 and ff_dim=65536.

    The published model has 128 heads of 128 dimensions, so its projections are
    16384 wide. MultiHeadAttention always splits d_model between the heads, so
    this class uses 16 heads of 64 dimensions and has fewer parameters.
    """

    def __init__(self, vocab_size, pretrained = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1024,
                         n_heads=16,
                         n_enc_layers=24,
                         n_dec_layers=24,
                         ff_dim=65536,
                         pretrained=pretrained)
