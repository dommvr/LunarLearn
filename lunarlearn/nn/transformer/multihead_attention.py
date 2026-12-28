from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers import BaseLayer
from lunarlearn.nn.transformer.attention.scaled_dot_product_attention import ScaledDotProductAttention
from lunarlearn.core import Tensor, Parameter, ops
from lunarlearn.nn.transformer.utils.positional_encoding import _rotate_pairs


class MultiHeadAttention(BaseLayer):
    """Project queries, keys and values and combine the attended heads.

    With biases, each projection is x @ W + b. Following Vaswani et al.
    (2017), concatenate the heads before applying the output projection.
    Grouped-query attention shares K and V across consecutive query heads.

    Parameters
    ----------
    d_model : int
        Input and output width, divisible by num_heads.
    num_heads : int
        Number of query heads.
    n_kv_heads : int or None, default=None
        Number of key/value heads shared across groups of query heads.
        Defaults to num_heads and must divide it.
    attention : class, default=ScaledDotProductAttention
        Kernel applied to the projected heads.
    pos_mode : str, default="sinusoidal"
        In self-attention, "rotary" rotates Q and K. "alibi" and "relative" add score biases
        in supported kernels. Other modes leave positions to the caller.
    keep_prob : float, default=1.0
        Keep probability for attention and output dropout during training.
    max_len : int or None, default=None
        In relative self-attention, allocate 2 * max_len - 1 biases per head.
        Larger signed distances use the nearest endpoint. None infers the
        range from the first self-attention call.
    bias : bool, default=False
        Add a learned offset per projected feature in Q, K, V and the
        output, before splitting heads or after recombining them.

    Raises
    ------
    ValueError
        If the head counts do not allow equal groups or max_len is neither
        None nor a positive integer.
    """

    def __init__(self, d_model, num_heads, n_kv_heads=None, attention=ScaledDotProductAttention,
                 pos_mode="sinusoidal", keep_prob=1.0, max_len=None, *, bias=False):
        super().__init__(trainable=True)
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError(f"num_heads must be positive and divide d_model={d_model}, got {num_heads}")
        if n_kv_heads is None:
            n_kv_heads = num_heads
        if n_kv_heads <= 0 or num_heads % n_kv_heads:
            raise ValueError(f"n_kv_heads must be positive and divide num_heads={num_heads}, got {n_kv_heads}")

        if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, Integral) or max_len <= 0):
            raise ValueError(f"max_len must be a positive integer or None, got {max_len}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.n_kv_heads = n_kv_heads
        self.d_k = d_model // num_heads
        self.d_kv = self.d_k
        self.keep_prob = keep_prob

        # Projection matrices for Q, K, V, and output
        self.Wq = None
        self.Wk = None
        self.Wv = None
        self.Wo = None
        self.bias = bias
        self.bq = self.bk = self.bv = self.bo = None

        self.attention = attention(keep_prob=keep_prob)
        self.pos_mode = pos_mode
        self.max_len = None if max_len is None else int(max_len)

    def initialize(self, input_shape):
        """Create projection weights and optional zero biases for input_shape (T, d_model)."""
        xp = backend.xp
        scale = self.d_model ** -0.5
        Wq = xp.random.randn(self.d_model, self.d_model) * scale
        Wk = xp.random.randn(self.d_model, self.n_kv_heads * self.d_k) * scale
        Wv = xp.random.randn(self.d_model, self.n_kv_heads * self.d_k) * scale
        Wo = xp.random.randn(self.d_model, self.d_model) * scale

        self.Wq = Parameter(Wq, requires_grad=True)
        self.Wk = Parameter(Wk, requires_grad=True)
        self.Wv = Parameter(Wv, requires_grad=True)
        self.Wo = Parameter(Wo, requires_grad=True)
        for weight in (self.Wq, self.Wk, self.Wv, self.Wo):
            weight.unit_axes = (1,)

        if self.bias:
            # KV offsets belong to the unreplicated heads, including in the cache.
            kv_width = self.n_kv_heads * self.d_k
            self.bq = Parameter(xp.zeros(self.d_model, dtype=backend.DTYPE))
            self.bk = Parameter(xp.zeros(kv_width, dtype=backend.DTYPE))
            self.bv = Parameter(xp.zeros(kv_width, dtype=backend.DTYPE))
            self.bo = Parameter(xp.zeros(self.d_model, dtype=backend.DTYPE))
            for bias in (self.bq, self.bk, self.bv, self.bo):
                bias.unit_axes = ()

        self.output_shape = input_shape
        self._apply_param_settings()

    def _split_heads(self, x: Tensor, is_kv: bool = False) -> Tensor:
        """Split last dim into (num_heads, d_k) and transpose to (B, heads, L, d_k)."""
        B, L, D = x.shape
        head_dim = self.d_kv if is_kv else self.d_k
        n_heads = self.n_kv_heads if is_kv else self.num_heads
        x = x.reshape(B, L, n_heads, head_dim)
        return ops.transpose(x, (0, 2, 1, 3))
    
    def _repeat_kv(self, x: Tensor) -> Tensor:
        """Repeat KV heads to match num_heads."""
        if self.n_kv_heads == self.num_heads:
            return x
        B, H_kv, L, D = x.shape
        repeat_times = self.num_heads // self.n_kv_heads
        x = ops.repeat(x, repeat_times, axis=1)  # (B, H, L, D)
        return x

    def _combine_heads(self, x: Tensor) -> Tensor:
        """Inverse of _split_heads: (B, heads, L, d_k) → (B, L, D)."""
        B, H, L, Dk = x.shape
        x = ops.transpose(x, (0, 2, 1, 3))
        return x.reshape(B, L, H * Dk)

    def forward(self, x: Tensor, mask=None, context=None, cache=None, use_cache=False):
        """Return output, optional attention weights and optional updated cache.

        Args:
            x (Tensor): Query input (B, T, d_model).
            mask (Tensor, optional): Keep mask including cached keys. Linear
                attention accepts only key masks, (B, L) or (B, 1, 1, L).
            context (Tensor, optional): Source (B, S, d_model), defaulting to x.
            cache (tuple, optional): Unrotated K and V of shape (B, n_kv_heads, P, d_k).
            use_cache (bool): Return the updated cache when True (default False).

        With context, skip RoPE, ALiBi and relative biases. Reuse cached
        context projections unchanged across queries for the same source.
        Start with an empty cache when the source changes.

        Returns:
            Output (B, T, d_model), weights (B, num_heads, T, L) or None,
            and a pair of cached tensors with L positions or None. L is P + T
            for self-attention and S for cross-attention.
        """
        # Import here because train.finetuning depends on the nn package.
        from lunarlearn.train.finetuning.lora import LoRAParameter

        if self.Wq is None:
            self.initialize(x.shape[1:])

        def project(inputs, weight, bias):
            if isinstance(weight, LoRAParameter):
                out = weight.forward(inputs)
            else:
                out = ops.matmul(inputs, weight.to_compute())
            return out if bias is None else out + bias.to_compute()

        Q = self._split_heads(project(x, self.Wq, self.bq))
        pos_mode = self.pos_mode if context is None else None
        start_pos = 0
        if context is not None and cache is not None:
            K, V = cache
        else:
            source = x if context is None else context
            K = self._split_heads(project(source, self.Wk, self.bk), is_kv=True)
            V = self._split_heads(project(source, self.Wv, self.bv), is_kv=True)
            if cache is not None:
                past_K, past_V = cache
                start_pos = past_K.shape[2]
                K = ops.concatenate([past_K, K], axis=2)
                V = ops.concatenate([past_V, V], axis=2)

        # Cache each unrotated KV head once, independent of its group size.
        new_cache = (K, V) if use_cache else None
        if pos_mode == "rotary":
            Q = _rotate_pairs(Q, start_pos)
            K = _rotate_pairs(K, 0)

        K = self._repeat_kv(K)
        V = self._repeat_kv(V)

        if (pos_mode == "relative" and self.max_len is not None
                and isinstance(self.attention, ScaledDotProductAttention)
                and self.attention.rel_bias is None):
            self.attention.initialize(self.num_heads, self.max_len)

        # A rectangular score matrix alone cannot distinguish a prefix from cross-attention.
        if start_pos and isinstance(self.attention, ScaledDotProductAttention):
            attn_out, attn = self.attention._forward_with_offset(Q, K, V, mask, pos_mode, start_pos)
        else:
            attn_out, attn = self.attention(Q, K, V, mask=mask, pos_mode=pos_mode)

        # Combine heads
        concat = self._combine_heads(attn_out)

        # Final linear projection
        out = project(concat, self.Wo, self.bo)

        # Optional dropout
        out = ops.dropout(out, self.keep_prob, self.training)

        return out, attn, new_cache
