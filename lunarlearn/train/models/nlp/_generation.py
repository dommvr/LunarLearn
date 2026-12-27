"""Autoregressive decoding shared by GPT-2, LLaMA and T5."""

from numbers import Integral

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn import Module
from lunarlearn.core import Tensor
from lunarlearn.core.tensor.utils import ensure_tensor


def _check_sizes(**sizes):
    """Raise ValueError naming the first model size that is not a positive integer."""
    for name, value in sizes.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")


# ======================================================
# Choosing a token
# ======================================================

def _sample(scores, temperature, top_k, top_p):
    """Draw one token per row of host logits (N, V), returning shape (N,).

    Keep the top_k largest logits and renormalize. Then keep the nucleus, the
    smallest set of the most probable tokens whose sum reaches top_p (Holtzman
    et al., 2020). Each row uses one uniform number from NumPy's generator.
    """
    if top_k is not None and top_k < scores.shape[1]:
        # Select k candidates in linear time, so only they need sorting.
        tokens = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        scores = np.take_along_axis(scores, tokens, axis=1)
    else:
        tokens = None
    order = np.argsort(-scores, axis=1)
    scores = np.take_along_axis(scores, order, axis=1)
    tokens = order if tokens is None else np.take_along_axis(tokens, order, axis=1)

    # Softmax of scores / temperature. The largest exponent is zero, so nothing overflows.
    probs = np.exp((scores - scores[:, :1]) / temperature)
    probs /= probs.sum(axis=1, keepdims=True)
    if top_p < 1:
        # A token stays if the more probable ones sum to less than top_p. This
        # always keeps the first token and the one that crosses the threshold.
        before = np.zeros_like(probs)
        np.cumsum(probs[:, :-1], axis=1, out=before[:, 1:])
        probs[before >= top_p] = 0

    # Inverse transform sampling: the first token whose cumulative sum exceeds u.
    total = np.cumsum(probs, axis=1)
    u = np.random.random((len(probs), 1)) * total[:, -1:]
    choice = (total <= u).sum(axis=1)
    # u can round up to the total. Fall back to the last token that was kept.
    choice = np.minimum(choice, np.count_nonzero(probs, axis=1) - 1)
    return np.take_along_axis(tokens, choice[:, None], axis=1)[:, 0]


# ======================================================
# Decoding loop
# ======================================================

def _check_options(max_new_tokens, temperature, top_k, top_p):
    """Validate the options and return max_new_tokens and top_k as Python integers.

    NumPy integers have a fixed width: 1 + np.int8(127) wraps to -128 and
    -np.uint8(3) is 253, so later arithmetic must not use them.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral) or max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be a nonnegative integer, got {max_new_tokens!r}")
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature}. Use do_sample=False for greedy decoding.")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1):
        raise ValueError(f"top_k must be a positive integer or None, got {top_k!r}")
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p must be in the range (0, 1], got {top_p}")
    return int(max_new_tokens), None if top_k is None else int(top_k)


def _check_ids(input_ids):
    """Return integer IDs (N, T) as a tensor, also from a NumPy or CuPy array."""
    if backend.is_array(input_ids):
        input_ids = ensure_tensor(input_ids, dtype=input_ids.dtype)
    if input_ids.ndim != 2 or input_ids.shape[1] == 0 or input_ids.data.dtype.kind not in "iu":
        raise ValueError(
            f"input_ids must hold integers of shape (N, T) with T >= 1, got {input_ids.data.dtype} {input_ids.shape}"
        )
    return input_ids


def _evaluate(modules, function, *args):
    """Call function without a graph or dropout, then restore every training mode.

    Restoring after each call, and not after the last token, means that code
    reading a stream sees the model unchanged, even if it abandons the stream.
    """
    modes = [module.training for module in modules]
    try:
        for module in modules:
            module.training = False
        with backend.no_grad():
            return function(*args)
    finally:
        for module, training in zip(modules, modes, strict=True):
            module.training = training


def _generate(model, step, input_ids, first, *, max_new_tokens, temperature, top_k, top_p,
              do_sample, eos_id, pad_idx, stream):
    """Check the arguments of generate and append tokens to `first`.

    Args:
        model (Module): Model whose decoder is model.transformer.
        step (callable): step(tokens, prefix, cache) -> (logits, cache) decodes
            tokens[:, prefix:], where the cache holds the first `prefix` positions.
        input_ids (Tensor): Prompt, which sets the device of the result.
        first (np.ndarray): Host tokens (N, T) at the start of the decoder.

    The remaining arguments and the result are those of _DecoderLM.generate.
    """
    max_new_tokens, top_k = _check_options(max_new_tokens, temperature, top_k, top_p)
    length, max_len = first.shape[1], model.transformer.dec_pos_encoding.max_len
    if length + max_new_tokens > max_len:
        raise ValueError(
            f"{length} initial and max_new_tokens={max_new_tokens} new tokens exceed max_len={max_len}. "
            "Generate fewer tokens or shorten the prompt."
        )

    def tensor(tokens):
        return Tensor(tokens, dtype=backend.xp.int64, device=input_ids.device)

    def decode():
        modules = model.modules()
        # Reserve the whole sequence at once instead of growing it at every step.
        tokens = np.concatenate([first, np.zeros((len(first), max_new_tokens), dtype=np.int64)], axis=1)
        done = np.zeros(len(tokens), dtype=bool)
        cache = None
        for end in range(length, length + max_new_tokens):
            # The last token chosen has not entered the model yet, the earlier ones are cached.
            prefix = end - 1 if cache else 0
            logits, cache = _evaluate(modules, step, tensor(tokens[:, :end]), prefix, cache)
            # Choose on the host, so that both devices use the same NumPy generator.
            # This moves one row of logits per sequence.
            scores = backend.to_device(logits.data[:, -1], "cpu").astype(np.float64)
            new = _sample(scores, temperature, top_k, top_p) if do_sample else scores.argmax(axis=1)
            if eos_id is not None:
                new[done] = eos_id if pad_idx is None else pad_idx
                done |= new == eos_id
            tokens[:, end] = new
            yield tokens[:, end:end + 1]
            if done.all():
                return

    if stream:
        return (tensor(new) for new in decode())
    return tensor(np.concatenate([first, *decode()], axis=1))


# ======================================================
# Decoder-only models
# ======================================================

class _DecoderLM(Module):
    """Forward pass and decoding of models with one stack of decoder blocks.

    Subclasses create self.transformer with decoder_only=True.
    """

    def forward(self, input_ids: Tensor, pad_idx=None, *, return_attn=False, cache=None, use_cache=False):
        """Return the logits of the next token at every position.

        Args:
            input_ids (Tensor): Integer IDs (N, T). With a cache, only the new tokens.
            pad_idx (int, optional): Token hidden from attention. Default is None.
            return_attn (bool): Also return attention maps (default False).
            cache (list, optional): Cache returned by the previous call.
            use_cache (bool): Also return the updated cache (default False).

        Returns:
            Tensor: Raw logits (N, T, vocab_size). With return_attn=True or
                use_cache=True, the tuple (logits, attn, cache) instead, in
                which the part that was not requested is None or empty.

        Raises:
            IndexError: For an ID outside [0, vocab_size).
            ValueError: If learned positions are used and the sequence exceeds max_len.
        """
        output = self.transformer(input_ids, pad_idx=pad_idx, return_attn=return_attn,
                                  cache=cache, use_cache=use_cache)
        return output if return_attn or use_cache else output[0]

    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None, top_p=1.0,
                 do_sample=False, eos_id=None, pad_idx=None, use_cache=True, stream=False):
        """Continue every prompt one token at a time.

        Greedy decoding takes the largest logit. With do_sample=True, draw from
        softmax(logits / temperature) after keeping the top_k largest logits and
        then the smallest set of the most probable tokens with sum >= top_p
        (Holtzman et al., 2020). Sampling uses np.random on the host, so
        backend.set_seed gives the same tokens on both devices for equal logits.

        The model runs in evaluation mode without a graph and gets its training
        mode back after each token.

        Args:
            input_ids (Tensor or array): Integer prompts (N, T). Pad shorter ones on the left.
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
                of earlier ones (default True). False recomputes the whole prefix.
            stream (bool): Return a generator of new tokens (default False).

        Returns:
            Tensor: int64 prompts with their continuations (N, T + new). With
                stream=True, a generator of int64 tensors (N, 1).

        Raises:
            ValueError: Before the first forward pass, for invalid options, IDs that
                are not integers of shape (N, T) or T + max_new_tokens > max_len.
        """
        input_ids = _check_ids(input_ids)

        def step(tokens, prefix, cache):
            logits, _, cache = self.transformer(tokens[:, prefix:], pad_idx=pad_idx, cache=cache, use_cache=use_cache)
            return logits, cache

        return _generate(self, step, input_ids, input_ids.numpy(), max_new_tokens=max_new_tokens,
                         temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
                         eos_id=eos_id, pad_idx=pad_idx, stream=stream)
