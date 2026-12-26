import lunarlearn.core.backend.backend as backend
from lunarlearn.data.augmentation.utils import (_resolve_synonyms,
                                                simple_word_tokenize,
                                                simple_word_detokenize,
                                                _delete_tokens,
                                                _word_positions,
                                                _permutation,
                                                _choice,
                                                _rand,
                                                _randint,
                                                _typo_char)
import numpy as np
import string


# The transforms of sections 1 to 4 take a text and return a text. If nothing was drawn, it is
# the same text, with the same spacing. Random numbers come from np.random on the host.
#
# Transforms of words split the text with tokenizer and join it with detokenizer. The default
# pair keeps every space of the text as a token. You can pass your own pair of functions,
# str -> list of str and back. If their tokens contain no spaces, detokenizer must add them.


# ----------------------------
# 1) Classic EDA-style (text-level)
# ----------------------------

class SynonymReplacement:
    """
    Replace random words with synonyms. The case of the word is kept: Good -> Great.

    Parameters
    ----------
    n : int, default 1
        Number of words to replace. If fewer words have a synonym, all of these are replaced.
    synonyms : str, dict or SynonymProvider, default "small"
        "small" is a built-in list of 18 words, and "wordnet" needs nltk with its data. A dict
        maps a word in lower case to a list of synonyms.
    tokenizer, detokenizer : callable
        Functions that split a text into tokens and join them, see above.
    """
    def __init__(self, n=1, synonyms="small", tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize):
        self.n = int(n)
        self.syn = _resolve_synonyms(synonyms)
        self.tok = tokenizer
        self.detok = detokenizer

    def __call__(self, text):
        tokens = self.tok(text)
        word_pos = _word_positions(tokens)
        replaced = 0

        for pi in _permutation(len(word_pos)):
            if replaced >= self.n:
                break
            i = word_pos[pi]
            w = tokens[i]
            cands = self.syn.get(w.lower())
            if not cands:
                continue

            rep = _choice(cands)

            # preserve casing (best-effort)
            if w.isupper():
                rep = rep.upper()
            elif w[:1].isupper():
                rep = rep[:1].upper() + rep[1:]

            tokens[i] = rep
            replaced += 1

        return self.detok(tokens) if replaced else text


class RandomDeletion:
    """
    Delete each word with the probability p, together with the space before it.

    Punctuation stays. At least one word stays too: if all were drawn, a random one is kept,
    because a text without words has no content.

    Parameters
    ----------
    p : float, default 0.1
        Probability that a word is deleted.
    tokenizer, detokenizer : callable
        Functions that split a text into tokens and join them, see above.
    """
    def __init__(self, p=0.1, tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize):
        self.p = float(p)
        self.tok = tokenizer
        self.detok = detokenizer

    def __call__(self, text):
        tokens = self.tok(text)
        words = _word_positions(tokens)
        dropped = {i for i in words if _rand() < self.p}
        if dropped and len(dropped) == len(words):
            dropped.remove(_choice(words))
        return self.detok(_delete_tokens(tokens, dropped)) if dropped else text


class RandomSwap:
    """
    Swap two random words, n times. Spaces and punctuation stay in their places.

    Parameters
    ----------
    n : int, default 1
        Number of swaps. Each one takes two different places in the text. A later swap can
        undo an earlier one.
    tokenizer, detokenizer : callable
        Functions that split a text into tokens and join them, see above.
    """
    def __init__(self, n=1, tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize):
        self.n = int(n)
        self.tok = tokenizer
        self.detok = detokenizer

    def __call__(self, text):
        tokens = self.tok(text)
        idx = _word_positions(tokens)
        if len(idx) < 2 or self.n < 1:
            return text

        for _ in range(self.n):
            a = _randint(0, len(idx))
            # One of the other places: a step of 1 .. len - 1 around the list never returns to a.
            b = (a + _randint(1, len(idx))) % len(idx)
            a, b = idx[a], idx[b]
            tokens[a], tokens[b] = tokens[b], tokens[a]

        return self.detok(tokens)


class RandomInsertion:
    """
    Insert synonyms of random words of the text at random places, n times.

    A new word is put before a random word or after the last one. Only words that have
    a synonym are chosen, so n words are always added, unless no word has one.

    Parameters
    ----------
    n : int, default 1
        Number of new words.
    synonyms : str, dict or SynonymProvider, default "small"
        See SynonymReplacement.
    tokenizer, detokenizer : callable
        Functions that split a text into tokens and join them, see above.
    """
    def __init__(self, n=1, synonyms="small", tokenizer=simple_word_tokenize, detokenizer=simple_word_detokenize):
        self.n = int(n)
        self.syn = _resolve_synonyms(synonyms)
        self.tok = tokenizer
        self.detok = detokenizer

    def __call__(self, text):
        tokens = self.tok(text)
        # The synonyms of the original words, collected before the text changes.
        cands = [self.syn.get(tokens[i].lower()) for i in _word_positions(tokens)]
        cands = [c for c in cands if c]
        if not cands or self.n < 1:
            return text

        for _ in range(self.n):
            ins = _choice(_choice(cands))
            word_pos = _word_positions(tokens)
            tokens.insert(_choice([*word_pos, word_pos[-1] + 1]), ins)

        return self.detok(tokens)


# ----------------------------
# 2) Human-ish noise (text-level)
# ----------------------------

class CharTypos:
    """
    Replace letters with a letter from a neighbouring key of a QWERTY keyboard.

    The case is kept. Letters outside a-z have no key in the table and stay.

    Parameters
    ----------
    p_char : float, default 0.02
        Probability of a typo, for each letter separately.
    """
    def __init__(self, p_char=0.02):
        self.p = float(p_char)

    def __call__(self, text):
        out = []
        for c in text:
            if c.isalpha() and _rand() < self.p:
                out.append(_typo_char(c))
            else:
                out.append(c)
        return "".join(out)


class RandomCharDeleteInsert:
    """
    Delete random characters and insert random ones.

    Parameters
    ----------
    p_delete : float, default 0.01
        Probability that a character is deleted.
    p_insert : float, default 0.01
        Probability of a new character after each one that stays.
    alphabet : str, optional
        Characters to insert, by default a-z and 0-9.
    """
    def __init__(self, p_delete=0.01, p_insert=0.01, alphabet=None):
        self.pd = float(p_delete)
        self.pi = float(p_insert)
        self.alpha = alphabet if alphabet is not None else (string.ascii_lowercase + string.digits)

    def __call__(self, text):
        out = []
        for c in text:
            if _rand() < self.pd:
                continue
            out.append(c)
            if _rand() < self.pi:
                out.append(self.alpha[_randint(0, len(self.alpha))])
        return "".join(out)


class RandomCasing:
    """
    Change the case of random letters: a -> A, B -> b.

    Parameters
    ----------
    p : float, default 0.03
        Probability of the change, for each letter separately.
    """
    def __init__(self, p=0.03):
        self.p = float(p)

    def __call__(self, text):
        out = []
        for c in text:
            if c.isalpha() and _rand() < self.p:
                out.append(c.swapcase())
            else:
                out.append(c)
        return "".join(out)


class PunctWhitespaceNoise:
    """
    Imitate careless typing: missing and doubled spaces, and stray punctuation.

    Parameters
    ----------
    p_space : float, default 0.05
        Probability that a white space character is changed. It is then removed or doubled,
        each with the probability 1/2.
    p_punct : float, default 0.03
        Probability of one of the marks ! ? . , ; : after each letter.
    """
    def __init__(self, p_space=0.05, p_punct=0.03):
        self.ps = float(p_space)
        self.pp = float(p_punct)
        self.punct = ["!", "?", ".", ",", ";", ":"]

    def __call__(self, text):
        chars = list(text)
        out = []
        for c in chars:
            if c.isspace() and _rand() < self.ps:
                # drop or duplicate whitespace
                if _rand() < 0.5:
                    continue
                out.append(c)
                out.append(c)
                continue

            out.append(c)

            if c.isalpha() and _rand() < self.pp:
                out.append(self.punct[_randint(0, len(self.punct))])

        return "".join(out)


# ----------------------------
# 3) Model-ish augmentations (optional hooks)
# ----------------------------

class BackTranslation:
    """
    Translate the text to another language and back, with a function of yours.

    Parameters
    ----------
    translate_fn : callable, optional
        Function str -> str that does both translations. Without it the text stays as it is.
    strict : bool, default False
        Raise RuntimeError in a call without translate_fn.
    """
    def __init__(self, translate_fn=None, strict=False):
        self.fn = translate_fn
        self.strict = bool(strict)

    def __call__(self, text):
        if self.fn is None:
            if self.strict:
                raise RuntimeError("BackTranslation requires translate_fn")
            return text
        return self.fn(text)


class Paraphrase:
    """
    Say the same in other words, with a function of yours.

    Parameters
    ----------
    paraphrase_fn : callable, optional
        Function str -> str, e.g. a language model. Without it the text stays as it is.
    strict : bool, default False
        Raise RuntimeError in a call without paraphrase_fn.
    """
    def __init__(self, paraphrase_fn=None, strict=False):
        self.fn = paraphrase_fn
        self.strict = bool(strict)

    def __call__(self, text):
        if self.fn is None:
            if self.strict:
                raise RuntimeError("Paraphrase requires paraphrase_fn")
            return text
        return self.fn(text)


# ----------------------------
# 4) Regularization-style
# ----------------------------

class WordDropout(RandomDeletion):
    """
    Another name of RandomDeletion, with the same arguments and defaults.

    It is used in every epoch as a regularization, like Dropout, and not to enlarge the data.
    """


def _maskable(ids, mask_id, keep_ids):
    """Return which of the token numbers ids (NumPy) are neither the mask nor in keep_ids."""
    return ~np.isin(ids, [mask_id, *(keep_ids or ())])


def _as_token_ids(ids, owner):
    """Return token numbers (T,) as an int64 array on their own device."""
    xp = backend.get_array_module(ids)
    ids = xp.asarray(ids, dtype=xp.int64)
    if ids.ndim != 1:
        raise ValueError(f"{owner} expects token numbers with shape (T,), got {ids.shape}")
    return ids


class TokenDropoutIds:
    """
    Replace random tokens with mask_id, for each token separately.

    The result has the dtype int64 and stays on the device of the input, which is not changed.

    Parameters
    ----------
    p : float, default 0.1
        Probability that a token is replaced.
    mask_id : int, default 0
        Number of the token that stands for a missing one.
    keep_ids : iterable of int, optional
        Tokens that are never replaced, e.g. the start, the end and the padding.

    Raises
    ------
    ValueError
        When called with an array of another shape than (T,).
    """
    def __init__(self, p=0.1, mask_id=0, keep_ids=None):
        self.p = float(p)
        self.mask_id = int(mask_id)
        self.keep_ids = set(int(x) for x in keep_ids) if keep_ids is not None else None

    def __call__(self, ids):
        x = _as_token_ids(ids, "TokenDropoutIds")
        host = backend.to_device(x, "cpu")
        drop = np.random.rand(len(host)) < self.p
        out = np.where(drop & _maskable(host, self.mask_id, self.keep_ids), self.mask_id, host)
        return backend.get_array_module(x).asarray(out)


class SpanMaskingIds:
    """
    Replace short runs of neighbouring tokens with mask_id until a share p of them is masked.

    One missing token can often be guessed from its neighbours, and a run of them cannot.
    Exactly round(p n) tokens are masked, at least one, where n is the number of tokens other
    than keep_ids and mask_id. Each run starts at a random token that is still unmasked. It is
    cut at the end of the text and when the share is reached.

    The result has the dtype int64 and stays on the device of the input, which is not changed.

    Parameters
    ----------
    p : float, default 0.15
        Share of masked tokens. With 0 nothing changes.
    span_len : tuple of int, default (2, 5)
        Range of the length of a run, both ends included.
    mask_id : int, default 0
        Number of the token that stands for a missing one.
    keep_ids : iterable of int, optional
        Tokens that are never replaced, e.g. the start, the end and the padding.

    Raises
    ------
    ValueError
        If span_len is not a range of positive numbers, or when called with an array of
        another shape than (T,).
    """
    def __init__(self, p=0.15, span_len=(2, 5), mask_id=0, keep_ids=None):
        self.p = float(p)
        self.s0, self.s1 = int(span_len[0]), int(span_len[1])
        if not 1 <= self.s0 <= self.s1:
            raise ValueError(f"span_len must be a range (low, high) from 1 up, got {span_len}")
        self.mask_id = int(mask_id)
        self.keep_ids = set(int(x) for x in keep_ids) if keep_ids is not None else None

    def __call__(self, ids):
        x = _as_token_ids(ids, "SpanMaskingIds")
        # The loop reads single tokens, which would wait for the GPU each time.
        out = np.array(backend.to_device(x, "cpu"))
        eligible = _maskable(out, self.mask_id, self.keep_ids)
        n = int(eligible.sum())
        left = min(n, max(1, round(self.p * n))) if self.p > 0 else 0

        while left > 0:
            start = _choice(np.flatnonzero(eligible))
            span = _randint(self.s0, self.s1 + 1)
            # The start itself is eligible, so every run masks at least one token.
            run = start + np.flatnonzero(eligible[start:start + span])[:left]
            out[run] = self.mask_id
            eligible[run] = False
            left -= len(run)

        return backend.get_array_module(x).asarray(out)


# ----------------------------
# Optional: token-level EDA using your tokenizer (encode/decode)
# (Useful if you want word ops but only have token IDs in the sample)
# ----------------------------

class TextAugmentViaTokenizer:
    """
    Apply a transform of a text to token numbers: ids -> decode -> transform -> encode -> ids.

    The number of tokens can change, so labels of single tokens no longer match.

    Parameters
    ----------
    tokenizer : object
        Tokenizer with decode(list of int) -> str and encode(str) -> list of int.
    text_transform : callable
        Function str -> str, e.g. SynonymReplacement().
    encode_kwargs, decode_kwargs : dict, optional
        Further arguments of encode and decode.

    Raises
    ------
    ValueError
        When called with an array of another shape than (T,).
    """
    def __init__(self, tokenizer, text_transform, encode_kwargs=None, decode_kwargs=None):
        self.tok = tokenizer
        self.tt = text_transform
        self.ek = encode_kwargs or {}
        self.dk = decode_kwargs or {}

    def __call__(self, ids):
        ids = _as_token_ids(ids, "TextAugmentViaTokenizer")
        text = self.tok.decode(ids.tolist(), **self.dk)
        text2 = self.tt(text)
        ids2 = self.tok.encode(text2, **self.ek)
        return backend.get_array_module(ids).asarray(ids2, dtype=np.int64)
