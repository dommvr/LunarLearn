from contextvars import ContextVar
from numbers import Integral

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Parameter, Tensor, ops
from lunarlearn.nn.initializations.initializations import LeCun
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.embedding import Embedding
from lunarlearn.nn.module import Module
from lunarlearn.nn.transformer.vit import VisionTransformer
from lunarlearn.train.models.nlp._generation import _check_ids, _DecoderLM, _generate

from ._common import _freeze_base


class PromptEmbedding(BaseLayer):
    """Prepend shared soft tokens as in Lester et al. (2021).

    layer embeds (N, T) IDs into (N, T, d_model). The new parameter P
    has shape (n_tokens, d_model). Both dimensions must be positive
    integers or construction raises ValueError.
    """

    def __init__(self, layer, n_tokens, d_model):
        super().__init__(trainable=True)
        if not all(isinstance(n, Integral) and n > 0 for n in (n_tokens, d_model)):
            raise ValueError(f"Expected positive n_tokens and d_model, got {n_tokens}, {d_model}")
        self.layer = layer
        self.emb = Parameter(LeCun((n_tokens, d_model)))

    def _insert(self, tokens, offset=0):
        # Broadcast backward sums each prompt row over the batch.
        prefix = ops.expand(self.emb.to_compute(), (tokens.shape[0], *self.emb.shape))
        if offset:
            return ops.concatenate([tokens[:, :offset], prefix, tokens[:, offset:]], axis=1)
        return ops.concatenate([prefix, tokens], axis=1)

    def forward(self, x):
        """Return [P, layer(x)] of shape (N, n_tokens + T, d_model)."""
        return self._insert(self.layer(x))


class _VisionPrompt(PromptEmbedding):
    """Keep the original image positions and leading special tokens."""

    def forward(self, x):
        return self._insert(self.layer(x), self.special_tokens)


# Mark every wrapper call locally, including steps that reuse cached prompts.
_prompt_inputs = ContextVar("prompt_inputs", default=None)


class _MaskedPrompt(PromptEmbedding):
    def forward(self, x):
        inputs = _prompt_inputs.get()
        if inputs is None or inputs[0] is not self:
            raise RuntimeError("Use the model returned by add_prompt for forward and generation.")
        slots = inputs[1]
        if not slots:
            return self.layer(x)
        return super().forward(x[:, slots:])


class _PromptedModel(Module):
    """Reserve non-padding slots before GPT or BERT constructs its masks."""

    def __init__(self, model, n_tokens):
        super().__init__()
        self.model = model
        self.training = model.training
        self.n_tokens = n_tokens
        self._finetuning_methods = model._finetuning_methods

    def _reserve_slots(self, input_ids, pad_idx):
        padding = self.model.transformer.enc_embedding.padding_idx if pad_idx is None else pad_idx
        xp = backend.get_array_module(input_ids.data)
        slots = xp.full((input_ids.shape[0], self.n_tokens), int(padding == 0), dtype=input_ids.dtype)
        return ops.concatenate([Tensor(slots, dtype=input_ids.dtype), input_ids], axis=1)

    def _call_model(self, input_ids, pad_idx, *args, **kwargs):
        slots = 0 if kwargs.get("cache") else self.n_tokens
        token = _prompt_inputs.set((self.model.transformer.enc_embedding, slots))
        try:
            return self.model(input_ids, pad_idx, *args, **kwargs)
        finally:
            _prompt_inputs.reset(token)

    def forward(self, input_ids, pad_idx=None, *args, **kwargs):
        """Include prompt positions unless the cache already contains them."""
        if not kwargs.get("cache"):
            input_ids = self._reserve_slots(input_ids, pad_idx)
        return self._call_model(input_ids, pad_idx, *args, **kwargs)

    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None, top_p=1.0,
                 do_sample=False, eos_id=None, pad_idx=None, use_cache=True, stream=False):
        """Continue integer IDs (N, T) with the learned prompt.

        By default take the largest logit and reuse cached keys and values.
        Set use_cache=False to recompute the prefix. With do_sample=True,
        sample from softmax(logits / temperature) filtered by top_k and
        cumulative probability top_p. eos_id ends a row and pad_idx masks
        padding and fills finished rows. All defaults match the decoder.
        Return int64 IDs (N, T + new) or stream new columns (N, 1).
        Invalid options, malformed IDs or T + n_tokens + max_new_tokens
        exceeding max_len raise ValueError. Encoder models raise TypeError.
        """
        if not isinstance(self.model, _DecoderLM):
            raise TypeError("Prompted generation requires a decoder such as GPT-2 or LLaMA.")
        input_ids = _check_ids(input_ids)
        # Include the slots in the decoder's length check and cache offsets.
        first = self._reserve_slots(input_ids, pad_idx).numpy()

        def step(tokens, prefix, cache):
            output = self._call_model(tokens[:, prefix:], pad_idx, cache=cache, use_cache=use_cache)
            if use_cache:
                logits, _, cache = output
                return logits, cache
            return output, None

        result = _generate(self.model, step, input_ids, first, max_new_tokens=max_new_tokens,
                           temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
                           eos_id=eos_id, pad_idx=pad_idx, stream=stream)
        # Streams already contain only generated tokens.
        return result if stream else result[:, self.n_tokens:]


def add_prompt(model, n_tokens, d_model):
    """Freeze model and return a model training n_tokens vectors of width d_model.

    Use the returned wrapper for GPT-2, LLaMA and BERT. Their masks and positions
    include all n_tokens and their token logits have shape (N, n_tokens + T, V).
    In BERT, NSP and CLS pooling read the first prompt vector at position
    zero, as in PEFT. Decoder generate() counts prompts against max_len
    but omits their slots from returned IDs. Bypassing the wrapper raises
    RuntimeError at the embedding.
    ViT inserts prompts after the special tokens and keeps (N, K) logits.
    Raises RuntimeError before initialization or ValueError for repeated
    use, invalid dimensions or a missing embedding.

    VPT trains the task head alongside the prompts. Here it stays frozen.
    To train the full head, call model.<head>.unfreeze() on the base model.
    A FreezeManager policy with freeze_until or unfreeze_at on a module
    also unfreezes its base weights when the policy takes effect.
    """
    with _freeze_base(model, "Prompt"):
        for name, module in model.named_modules():
            if isinstance(module, VisionTransformer):
                prompt = _VisionPrompt(module.pos_encoding, n_tokens, d_model)
                prompt.special_tokens = 1 + int(module.distillation)
                parent, attr = module, "pos_encoding"
                break
            if isinstance(module, Embedding):
                if module.emb_dim != d_model:
                    raise ValueError(f"Expected d_model={module.emb_dim}, got {d_model}")
                path, _, attr = name.rpartition(".")
                parent = model.get_submodule(path)
                if parent is getattr(model, "transformer", None):
                    prompt = _MaskedPrompt(module, n_tokens, d_model)
                    prompt.W = module.W
                    prompt.padding_idx = module.padding_idx
                else:
                    prompt = PromptEmbedding(module, n_tokens, d_model)
                break
        else:
            raise ValueError("Prompt tuning needs a token or vision embedding")
    prompt.training = module.training
    if isinstance(prompt, _MaskedPrompt):
        # Both stacks refer to the same token table, also tied to the head.
        parent.enc_embedding = parent.dec_embedding = prompt
        return _PromptedModel(model, n_tokens)
    if not name and isinstance(module, Embedding):
        return prompt
    setattr(parent, attr, prompt)
    return model
