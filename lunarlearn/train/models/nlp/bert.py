from lunarlearn.nn import Module, ModuleList
from lunarlearn.core import Tensor
from lunarlearn.nn.transformer import Transformer
from lunarlearn.nn.transformer.attention import ScaledDotProductAttention
from lunarlearn.nn.transformer.utils.masks import make_pad_mask
from lunarlearn.nn.layers import LayerNorm, Dense, Activation
from lunarlearn.train.models.nlp._generation import _check_sizes


class BERT(Module):
    """BERT encoder with its two pretraining heads (Devlin et al., 2019).

    The sum of token and learned position embeddings is normalized and feeds
    n_layers encoder blocks x = norm(x + attention(x)), x = norm(x + mlp(x))
    with biases in all projections. There is no further normalization after
    the last block.

    The masked language model head computes h = norm(gelu(x A + a)) and logits
    h @ W.T + b, where W is the token embedding itself and only b is new. The
    next sentence head applies a tanh pooler and a two-class layer to the first
    token ([CLS]).

    Differences from the publication: there is no segment embedding, so the
    model has 2 * d_model fewer parameters and tells two sentences apart only by
    their separator token. Dropout follows the token embedding instead of the
    normalized sum, and GELU uses the tanh approximation.

    Args:
        vocab_size (int): Number of tokens (default 30522).
        d_model (int): Token width (default 768). The MLP is 4 * d_model wide.
        n_heads (int): Attention heads, which must divide d_model (default 12).
        n_layers (int): Encoder blocks (default 12).
        max_len (int): Number of learned positions (default 512).
        keep_prob (float): Dropout keep probability (default 0.9).
        use_mlm_head (bool): Add the masked language model head (default True).
        use_nsp_head (bool): Add the next sentence head (default True).
        pretrained (bool): Not available yet, must be False.

    Raises:
        ValueError: For sizes that are not positive integers, heads that do not
            divide d_model or keep_prob outside (0, 1].
        NotImplementedError: If pretrained is True.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        max_len: int = 512,
        keep_prob: float = 0.9,
        use_mlm_head: bool = True,
        use_nsp_head: bool = True,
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
            n_enc_layers=n_layers,
            ff_dim=d_model * 4,
            ff_activation="gelu",
            keep_prob=keep_prob,
            attention=ScaledDotProductAttention,
            norm=LayerNorm,
            norm_position="post",
            encoder_only=True,
            bias=True
        )
        # forward() calls only the encoder, so this projection would never get weights.
        self.transformer.linear = None
        # Normalize the sum of both embeddings before the first block.
        self.transformer.enc_pos_encoding = ModuleList([self.transformer.enc_pos_encoding, LayerNorm()])
        self.use_mlm_head = use_mlm_head
        self.use_nsp_head = use_nsp_head

        if use_mlm_head:
            self.mlm_head = ModuleList([
                Dense(d_model),
                Activation("gelu"),
                LayerNorm(),
                Dense(vocab_size)
            ])

        if use_nsp_head:
            self.nsp_head = ModuleList([
                Dense(d_model),
                Activation("tanh"),
                Dense(2)
            ])

    def _plan_load(self, plan, state, prefix):
        if self.use_mlm_head and self.mlm_head[-1].W is None:
            state = self._plan_tied_weight(plan, state, prefix)
        super()._plan_load(plan, state, prefix)

    def _plan_tied_weight(self, plan, state, prefix):
        """Check the copies of the shared weight before the first MLM projection ties them.

        Return the state with the weight added to the embedding if only the
        projection had it, because the first forward pass keeps the embedding.
        """
        encoder, head = (state[name] if isinstance(state.get(name), dict) else {} for name in ("transformer", "mlm_head"))
        index = str(len(self.mlm_head) - 1)
        embeddings = {name: encoder[name] for name in ("enc_embedding", "dec_embedding")
                      if isinstance(encoder.get(name), dict)}
        projection = head[index] if isinstance(head.get(index), dict) else {}

        copies = {f"{prefix}transformer.{name}.W": child for name, child in embeddings.items()}
        copies[f"{prefix}mlm_head.{index}.W"] = projection
        weight = None
        for path, child in copies.items():
            if "W" in child:
                weight = child["W"]
                plan.check_copy((id(self), "W"), path, weight)
        if weight is None:
            return state

        # An unused projection has saved only its settings. Its bias and the
        # tied weight first appear together.
        if "b" in projection and "W" not in projection:
            plan.missing.append(f"{prefix}mlm_head.{index}.W")
        for name, child in embeddings.items():
            if "W" not in child:
                plan.missing.append(f"{prefix}transformer.{name}.W")
                encoder = {**encoder, name: {**child, "W": weight}}
                state = {**state, "transformer": encoder}
        if not embeddings and not plan.strict:
            plan.module(self.transformer.enc_embedding, {"W": weight}, f"{prefix}transformer.enc_embedding")
        return state

    def forward(self, input_ids: Tensor, pad_idx=None, return_hidden=False, return_attn=False):
        """Encode the tokens and apply the enabled heads.

        Args:
            input_ids (Tensor): Integer IDs (N, T), with [CLS] first for the next sentence head.
            pad_idx (int, optional): Token hidden from attention. Default is None.
            return_hidden (bool): Return hidden states instead of the heads (default False).
            return_attn (bool): Also return attention maps (default False).

        Returns:
            dict[str, Tensor] or Tensor: With both heads, "mlm_logits" of shape
                (N, T, vocab_size) and "nsp_logits" of shape (N, 2). With one
                head, only its logits. Without heads or with return_hidden=True,
                the hidden states (N, T, d_model). With return_attn=True, the
                tuple (output, attn, None), as an encoder has no cache.

        Raises:
            IndexError: For an ID outside [0, vocab_size).
            ValueError: If the sequence exceeds max_len.
        """
        # Transformer.forward would project to the vocabulary, but the heads need hidden states.
        hidden = self.transformer.encoder(input_ids, mask=make_pad_mask(input_ids, pad_idx), return_attn=return_attn)
        if return_attn:
            hidden, maps = hidden

        outputs = {}
        if self.use_mlm_head and not return_hidden:
            projection = self.mlm_head[-1]
            if projection.W is None:
                # Let Dense create its bias and restore a loaded state before tying W.
                projection.initialize(hidden.shape[1:])
                projection.W = self.transformer.enc_embedding.W
            outputs["mlm_logits"] = self.mlm_head(hidden)
        if self.use_nsp_head and not return_hidden:
            outputs["nsp_logits"] = self.nsp_head(hidden[:, 0])

        if not outputs:
            outputs = hidden
        elif len(outputs) == 1:
            outputs, = outputs.values()
        return (outputs, {"enc_attn": maps, "dec_attn": None}, None) if return_attn else outputs


class BERTTiny(BERT):
    """BERT with 2 layers of width 128 and 2 heads (Turc et al., 2019)."""

    def __init__(self, vocab_size, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=128,
                         n_heads=2,
                         n_layers=2,
                         pretrained=pretrained)


class BERTMini(BERT):
    """BERT with 4 layers of width 256 and 4 heads (Turc et al., 2019)."""

    def __init__(self, vocab_size, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=256,
                         n_heads=4,
                         n_layers=4,
                         pretrained=pretrained)


class BERTSmall(BERT):
    """BERT with 4 layers of width 512 and 8 heads (Turc et al., 2019)."""

    def __init__(self, vocab_size, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=512,
                         n_heads=8,
                         n_layers=4,
                         pretrained=pretrained)


class BERTMedium(BERT):
    """BERT with 8 layers of width 512 and 8 heads (Turc et al., 2019)."""

    def __init__(self, vocab_size, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=512,
                         n_heads=8,
                         n_layers=8,
                         pretrained=pretrained)


class BERTLarge(BERT):
    """BERT with 24 layers of width 1024 and 16 heads (Devlin et al., 2019)."""

    def __init__(self, vocab_size, pretrained: bool = False):
        super().__init__(vocab_size=vocab_size,
                         d_model=1024,
                         n_heads=16,
                         n_layers=24,
                         pretrained=pretrained)
