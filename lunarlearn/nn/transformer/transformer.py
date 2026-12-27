from lunarlearn.nn.layers import BaseLayer, LayerNorm, Dense, Embedding, PositionalEncoding
from lunarlearn.nn.container import ModuleList, SharedBlock
from lunarlearn.nn.transformer._norm import _make_norm
from lunarlearn.nn.transformer.encoder_block import EncoderBlock
from lunarlearn.nn.transformer.decoder_block import DecoderBlock, _skip_unused_layers
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.utils.masks import make_pad_mask, make_causal_mask, merge_masks
from lunarlearn.core import Tensor, ops


class Transformer(BaseLayer):
    """Encode and/or decode token IDs with a vocabulary projection.

    Parameters
    ----------
    d_model, n_heads : int, default=512, 8
        Token width and number of attention heads.
    n_kv_heads : int or None, default=None
        Decoder KV heads, defaulting to n_heads.
    vocab_size : int, default=32000
        Number of rows in the embedding and output weights.
    padding_idx : int or None, default=None
        Token excluded from attention keys and lookup gradients.
    max_len, pos_mode : int, str, default=512, "learnable"
        Position table length and encoding scheme. In relative mode each
        self-attention head learns 2 * max_len - 1 biases for distances
        from 1 - max_len to max_len - 1, even on a shorter first call.
        Cross-attention uses no relative bias.
    n_enc_layers, n_dec_layers : int, default=6, 6
        Number of blocks in each stack.
    ff_dim, ff_activation : int, str, default=2048, "relu"
        Feed-forward hidden width and activation. For "swiglu", both
        hidden projections use ff_dim. The optional single Dense head
        uses swish because the gate belongs to the feed-forward block.
    keep_prob : float, default=1.0
        Dropout keep probability.
    attention, norm : class, default=ScaledDotProductAttention, LayerNorm
        Attention kernel and normalization layer. A causal kernel applies to
        self-attention only: cross-attention then uses
        ScaledDotProductAttention, because the source is known in full
        (Vaswani et al., 2017).
    norm_position : str, default="post"
        Normalize before ("pre") or after ("post") each residual branch.
    enc_share_weights, use_output_head : bool, default=False
        Share encoder blocks or add normalization and a dense layer before projection.
    encoder_only, decoder_only : bool, default=False
        Select a single stack. Both flags cannot be true. The position layer
        of the other stack, enc_pos_encoding or dec_pos_encoding, is then None.
    res_scale : float, default=1.0
        Multiplier for residual branches.
    bias : bool, default=False
        Add biases to Q, K, V and attention output projections.
    final_norm : bool, default=False
        Normalize hidden states before vocabulary projection without an
        extra dense layer, as in GPT-2 and LLaMA.
    output_bias : bool, default=True
        Add a learned vocabulary bias to the logits.
    tie_weights : bool, default=True
        Reuse the token embedding for projection. False learns an independent
        matrix of shape (vocab_size, d_model).

    Raises
    ------
    ValueError
        If both final_norm and use_output_head are enabled.
    """

    def __init__(self,
                 d_model=512,
                 n_heads=8,
                 n_kv_heads=None,
                 vocab_size=32000,
                 padding_idx=None,
                 max_len=512,
                 pos_mode="learnable",
                 n_enc_layers=6,
                 n_dec_layers=6,
                 ff_dim=2048,
                 ff_activation="relu",
                 keep_prob=1.0,
                 attention=ScaledDotProductAttention,
                 norm=LayerNorm,
                 norm_position="post",
                 enc_share_weights=False,
                 use_output_head=False,
                 encoder_only=False,
                 decoder_only=False,
                 res_scale=1.0,
                 *,
                 bias=False,
                 final_norm=False,
                 output_bias=True,
                 tie_weights=True
                 ):
        super().__init__(trainable=True)
        if final_norm and use_output_head:
            raise ValueError("final_norm and use_output_head cannot both be True. Select only one.")
        self.tie_weights = tie_weights
        self.enc_embedding = Embedding(vocab_size, d_model, padding_idx, keep_prob)
        self.dec_embedding = self.enc_embedding
        # A layer that never runs would stay without weights, so do not create it.
        self.enc_pos_encoding = None if decoder_only else PositionalEncoding(d_model, max_len, pos_mode)
        self.dec_pos_encoding = None if encoder_only else PositionalEncoding(d_model, max_len, pos_mode)
        if enc_share_weights and not decoder_only:
            shared_encoder = EncoderBlock(d_model,
                                        n_heads,
                                        pos_mode,
                                        keep_prob,
                                        ff_dim,
                                        d_model,
                                        ff_activation,
                                        keep_prob,
                                        attention,
                                        norm,
                                        norm_position,
                                        res_scale,
                                        max_len=max_len, bias=bias)
            self.encoderblock = ModuleList([SharedBlock(shared_encoder) for _ in range(n_enc_layers)])
        elif not enc_share_weights and not decoder_only:
            self.encoderblock = ModuleList([EncoderBlock(d_model,
                                        n_heads,
                                        pos_mode,
                                        keep_prob,
                                        ff_dim,
                                        d_model,
                                        ff_activation,
                                        keep_prob,
                                        attention,
                                        norm,
                                        norm_position,
                                        res_scale,
                                        max_len=max_len, bias=bias) for _ in range(n_enc_layers)])
        if not encoder_only:
            self.decoderblock = ModuleList([DecoderBlock(d_model,
                                        n_heads,
                                        n_kv_heads,
                                        pos_mode,
                                        keep_prob,
                                        keep_prob,
                                        ff_dim,
                                        d_model,
                                        ff_activation,
                                        keep_prob,
                                        attention,
                                        norm,
                                        norm_position,
                                        res_scale,
                                        use_cross_attn=not decoder_only,
                                        max_len=max_len, bias=bias) for _ in range(n_dec_layers)])
        self.linear = Dense(vocab_size, bias=output_bias)

        if use_output_head:
            activation = "swish" if ff_activation == "swiglu" else ff_activation
            self.out_head = ModuleList([_make_norm(norm, d_model),
                                        Dense(d_model, activation=activation, keep_prob=keep_prob)])
        elif final_norm:
            self.out_head = _make_norm(norm, d_model)
        else:
            self.out_head = None

        self.encoder_only = encoder_only
        self.decoder_only = decoder_only

    def _plan_load(self, plan, state, prefix):
        _skip_unused_layers(self, plan, state, prefix, ("enc_pos_encoding", "dec_pos_encoding", "linear"))
        if not self.tie_weights or self.linear is None:
            # Only the two embeddings alias. The regular loader checks shared
            # children and restores the independent projection on first use.
            # BERT has no projection here, because its head replaces it.
            return super()._plan_load(plan, state, prefix)

        # The projection acquires the embedding's Parameter only on the first forward.
        # Check the future alias as well as aliases that already exist.
        names = ("enc_embedding", "dec_embedding", "linear")
        weight = None
        for name in names:
            child = state.get(name)
            if isinstance(child, dict) and "W" in child:
                weight = child["W"]
                plan.check_copy((id(self), "W"), f"{prefix}{name}.W", weight)

        # A partial checkpoint may have only the projection's copy. The first
        # lookup needs that weight before the projection itself is initialized.
        if weight is not None and self.linear.W is None:
            for name in names:
                child = state.get(name)
                if isinstance(child, dict) and "W" not in child and getattr(self, name).W is None:
                    # encoder() alone leaves the projection uninitialized. Its
                    # bias and tied weight first appear together in forward().
                    if name == "linear" and "b" not in child:
                        continue
                    plan.missing.append(f"{prefix}{name}.W")
                    state[name] = {**child, "W": weight}
            if not plan.strict and "enc_embedding" not in state and "dec_embedding" not in state:
                plan.module(self.enc_embedding, {"W": weight}, prefix + "enc_embedding")
        super()._plan_load(plan, state, prefix)

    def encoder(self, src: Tensor, mask=None, return_attn=False):
        """Encode source IDs (B, S) with an optional key mask.

        Return states (B, S, D), paired with layer maps if return_attn=True.
        """
        attn_list = []
        x = self.enc_embedding(src)
        x = self.enc_pos_encoding(x)
        for layer in self.encoderblock:
            x, attn = layer(x, mask=mask, return_attn=return_attn)
            if return_attn:
                attn_list.append(attn)
        return (x, attn_list) if return_attn else x

    def decoder(self, tgt: Tensor, mask=None, context=None, return_attn=False, cache=None, use_cache=False):
        """Decode target IDs (B, T) against optional context (B, S, D).

        Pass a self mask or (self, cross) keep masks and optional layer caches.
        Return states (B, T, D), layer maps if requested and updated caches
        if use_cache=True, with empty lists for unrequested results.
        """
        attn_list = []
        x = self.dec_embedding(tgt)
        prefix = cache[0]["self"][0].shape[2] if cache else 0
        # The new tokens take absolute positions [prefix, prefix + T).
        x = self.dec_pos_encoding(x, _start=prefix)

        new_cache = []

        for i, layer in enumerate(self.decoderblock):
            layer_cache = cache[i] if cache else None
            x, attn, layer_new_cache = layer(x, mask=mask, context=context, return_attn=return_attn,
                                             cache=layer_cache, use_cache=use_cache)
            if return_attn:
                attn_list.append(attn)
            if use_cache:
                new_cache.append(layer_new_cache)
        return x, attn_list, new_cache

    def forward(self, src: Tensor, tgt: Tensor = None, pad_idx=None, return_attn=False, cache=None, use_cache=False):
        """Return logits h @ W.T (plus optional bias), optional attention maps and decoder caches.

        src contains IDs (B, S). Supply tgt (B, T) for two stacks. In decoder-only
        mode src supplies the target. pad_idx overrides the configured padding
        ID for masking. Pass the previous cache for the same source and only
        new target tokens during incremental decoding.

        Logits have shape (B, T, vocab_size), or (B, S, vocab_size) for one
        stack. return_attn=True includes encoder and decoder attention maps.
        use_cache=True returns one cache per decoder layer.

        Raises ValueError for mutually exclusive modes or a missing target.
        """
        if self.encoder_only and self.decoder_only:
            raise ValueError("Cannot enable both encoder_only and decoder_only at once.")
        if self.decoder_only:
            tgt = src
        elif not self.encoder_only and tgt is None:
            raise ValueError("Expected target IDs for encoder-decoder mode, got tgt=None")

        if pad_idx is None:
            pad_idx = self.enc_embedding.padding_idx
        enc_attn = dec_attn = new_cache = None
        enc_out = src_mask = None
        if not self.decoder_only:
            src_mask = make_pad_mask(src, pad_idx)
            encoded = self.encoder(src, mask=src_mask, return_attn=return_attn)
            if return_attn:
                enc_out, enc_attn = encoded
            else:
                enc_out = encoded

        if self.encoder_only:
            out = enc_out
        else:
            prefix = cache[0]["self"][0].shape[2] if cache else 0
            target_pad = make_pad_mask(tgt, pad_idx)
            if prefix and target_pad is not None:
                target_pad = ops.concatenate([cache[0]["padding"], target_pad], axis=-1)
            # A single new token follows all the others, so no key lies in its future.
            causal = make_causal_mask(prefix + tgt.shape[1])[:, :, prefix:, :] if tgt.shape[1] > 1 else None
            target_mask = merge_masks(target_pad, causal)
            # Cross-attention queries use the same source keys as the encoder.
            cross_mask = src_mask
            out, dec_attn, new_cache = self.decoder(
                tgt, mask=(target_mask, cross_mask), context=enc_out,
                return_attn=return_attn, cache=cache, use_cache=use_cache,
            )
            if new_cache and target_pad is not None:
                new_cache[0]["padding"] = target_pad

        if self.out_head is not None:
            out = self.out_head(out)

        # Let Dense create its bias and shapes and restore deferred state before tying W.
        if self.tie_weights and self.linear.W is None:
            self.linear.initialize(out.shape[1:])
            self.linear.W = self.enc_embedding.W
        logits = self.linear(out)
        maps = {"enc_attn": enc_attn, "dec_attn": dec_attn} if return_attn else None
        return logits, maps, new_cache
