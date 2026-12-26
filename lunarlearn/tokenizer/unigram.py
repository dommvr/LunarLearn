import math
import heapq
import json
import re
from collections import defaultdict
from .utils import _restore_pattern, compile_pattern

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")


class UnigramTokenizer:
    """Learn subword probabilities and encode text with Viterbi segmentation.

    Each piece w has a probability p(w), and a segmentation of a sentence has the
    product of the probabilities of its pieces. Training starts from the frequent
    substrings and alternates EM steps with the removal of the least probable pieces.

    With a regex pattern, only matched text is retained. Without one, whitespace
    runs become single spaces and leading and trailing whitespace is discarded.

    Parameters
    ----------
    vocab_size : int, default=32000
        Number of pieces to keep. Single characters and special tokens always stay,
        so the final vocabulary can be larger.
    max_vocab_mul : int, default=10
        Training starts from at most ``vocab_size * max_vocab_mul`` substrings.
    max_len : int, default=10
        Largest number of characters in a piece.
    regex_pattern : tuple of (engine, pattern), optional
        Pattern of the text to keep, e.g. from ``get_regex`` or ``build_regex``.
    lowercase : bool, default=True
        Lowercase the text before training and encoding.
    add_special_tokens : bool, default=True
        Add ``<pad>``, ``<unk>``, ``<bos>`` and ``<eos>`` to the vocabulary. The same
        strings inside a text stay ordinary text and are split into other pieces. Without
        this option they can be ordinary pieces.
    freq_threshold : int, optional
        Ignore substrings of two or more characters that occur fewer times than this.
    prune_ratio : float, default=0.1
        Largest part of the vocabulary removed by one call of ``prune``.
    """

    def __init__(self,
                 vocab_size=32000,
                 max_vocab_mul=10,
                 max_len=10,
                 regex_pattern=None,
                 lowercase=True,
                 add_special_tokens=True,
                 freq_threshold=None,
                 prune_ratio=0.1):
        self.vocab_size = vocab_size
        self.max_vocab = vocab_size * max_vocab_mul
        self.max_len = max_len
        self.regex = compile_pattern(regex_pattern) if regex_pattern is not None else None
        self.lowercase = lowercase
        self.add_special_tokens = add_special_tokens
        self.freq_threshold = freq_threshold
        self.prune_ratio = prune_ratio

        self.id2sym = []
        self.sym2id = {}
        self.probs = {}

    def _normalize_text(self, text: str):
        # 1. Lowercase normalization
        if self.lowercase:
            text = text.lower()

        # 2. Apply regex pattern if provided (token-level segmentation)
        if self.regex is not None:
            # finditer, because findall returns the groups of a pattern instead of its matches.
            text = "".join(match.group() for match in self.regex.finditer(text))
        else:
            # Default: keep spaces for visible marker encoding
            text = re.sub(r"\s+", " ", text.strip())

        # 3. Replace spaces with visible marker for reversible decoding
        return "▁" + text.replace(" ", "▁")
    
    def _prepare_corpus(self, corpus):
        if isinstance(corpus, str):
            # Split after a run of ".", "!" or "?", which stays with its sentence, and
            # at line ends, which are dropped.
            sentences = re.split(r"(?<=[.!?])(?![.!?])|[\r\n]+", corpus)
            # Only spaces are cut off. A tab at the start of a line is an indentation, which a
            # regex pattern can keep.
            sentences = [s.strip(" ") for s in sentences if s.strip()]
        else:
            sentences = corpus
        return [self._normalize_text(s) for s in sentences]
    
    def _reserved_pieces(self):
        """Return the strings that are never pieces of a text.

        The special tokens have IDs and probabilities too, but only ``add_bos``, ``add_eos``
        and unknown characters give them. Otherwise the text "<eos>" would become the end
        token, and ``decode`` would drop it.
        """
        return frozenset(SPECIAL_TOKENS) if self.add_special_tokens else frozenset()

    def _init_vocab(self, corpus):
        counts = defaultdict(int)
        for sentence in corpus:
            for i in range(len(sentence)):
                for j in range(i + 1, min(i + self.max_len, len(sentence)) + 1):
                    sub = sentence[i:j]
                    counts[sub] += 1

        for tok in self._reserved_pieces():
            counts.pop(tok, None)

        if self.freq_threshold is not None:
            counts = {k: v for k, v in counts.items() if v >= self.freq_threshold}

        sorted_counts = dict(sorted(counts.items(), key=lambda x: -x[1])[:self.max_vocab])

        if len(sorted_counts) == 0:
            raise ValueError("Empty vocabulary after frequency filtering")
        
        alphabet = {ch for s in corpus for ch in set(s)}
        # Sorted, because the order of a set of strings differs between processes.
        for ch in sorted(alphabet):
            if ch not in sorted_counts:
                sorted_counts[ch] = 1  # tiny count floor
        
        self.id2sym = list(sorted_counts.keys())
        self.sym2id = {sym: i for i, sym in enumerate(self.id2sym)}
        self.probs = {sym: (1.0 / len(self.id2sym)) for sym in self.id2sym}

        if self.add_special_tokens:
            for tok in SPECIAL_TOKENS:
                self.sym2id[tok] = len(self.id2sym)
                self.id2sym.append(tok)
                self.probs[tok] = 1e-8  # tiny mass so they survive until pruning
            # renormalize
            Z = sum(self.probs.values())
            self.probs = {w: p / Z for w, p in self.probs.items()}

    def _logsumexp_list(self, arr):
        if not arr:
            return -float("inf")
        m = max(arr)
        return m + math.log(sum(math.exp(a - m) for a in arr))

    def _forward(self, sentence):
        """Return the log forward probabilities and the possible last pieces.

        ``forward[j]`` is log alpha_j, where alpha_j sums the probabilities of all
        segmentations of the first j characters. ``last[j]`` lists (i, piece, share) for
        every piece s[i:j], where share = alpha_i * p(piece) / alpha_j is the probability
        that a segmentation of the first j characters ends with this piece.
        """
        N = len(sentence)
        reserved = self._reserved_pieces()
        forward = [-float("inf")] * (N + 1)
        forward[0] = 0.0
        last = [[] for _ in range(N + 1)]
        for j in range(1, N + 1):
            pieces = []
            logps = []
            for i in range(max(0, j - self.max_len), j):
                sub = sentence[i:j]
                if sub in self.probs and sub not in reserved and forward[i] > -float("inf"):
                    pieces.append((i, sub))
                    logps.append(forward[i] + math.log(self.probs[sub]))
            forward[j] = self._logsumexp_list(logps)
            last[j] = [
                (i, sub, math.exp(logp - forward[j]))
                for (i, sub), logp in zip(pieces, logps, strict=True)
            ]
        return forward, last

    def forward_logprob(self, sentence):
        """Return log P(s), where P(s) sums the probabilities of all segmentations.

        The sentence must be normalized, with "▁" in place of each space. Without any
        segmentation the result is ``-inf``.
        """
        return self._forward(sentence)[0][-1]

    def forward_backward(self, sentence):
        """E step: return the expected piece counts and log P(s) of one sentence.

        Let alpha_i be the probability of the first i characters, beta_j that of the
        characters from j on, and P(s) = alpha_N. The piece w = s[i:j] is used with the
        posterior probability

            alpha_i * p(w) * beta_j / P(s) = gamma_j * alpha_i * p(w) / alpha_j,

        where gamma_j = alpha_j * beta_j / P(s) is the probability of a boundary at j.
        E[c(w)] sums this over all occurrences of w. alpha falls exponentially with the
        length and would underflow, so the forward pass uses logarithms. The backward
        pass needs only gamma, which is an ordinary probability.

        Args:
            sentence (str): Normalized sentence, with "▁" in place of each space.

        Returns:
            tuple[dict[str, float], float]: Expected counts and log P(s). A sentence
            without any segmentation gives no counts and ``-inf``.
        """
        forward, last = self._forward(sentence)
        expected_counts = defaultdict(float)
        if forward[-1] == -float("inf"):
            return expected_counts, forward[-1]

        # Every segmentation ends at the last character. A boundary at i is reached from
        # the pieces that start there: gamma_i = sum over s[i:j] of gamma_j * share.
        N = len(sentence)
        boundary = [0.0] * N + [1.0]
        for j in range(N, 0, -1):
            for i, sub, share in last[j]:
                posterior = boundary[j] * share
                expected_counts[sub] += posterior
                boundary[i] += posterior

        return expected_counts, forward[-1]

    def m_step(self, total_counts, eps=1e-12):
        V = len(total_counts)
        Z = sum(total_counts.values()) + eps * V
        new_probs = {w: (c + eps) / Z for w, c in total_counts.items()}

        # Keep special tokens sticky with tiny mass
        if self.add_special_tokens:
            for tok in SPECIAL_TOKENS:
                if tok not in new_probs:
                    new_probs[tok] = eps  # tiny floor

            # renormalize after injecting specials
            Z2 = sum(new_probs.values())
            new_probs = {w: p / Z2 for w, p in new_probs.items()}

        self.probs = new_probs

    def prune(self):
        # don't drop below target vocab size
        cur = len(self.probs)
        can_drop = max(0, cur - self.vocab_size)
        num_to_remove = min(int(self.prune_ratio * cur), can_drop)
        if num_to_remove <= 0:
            return
        
        must_keep = set()
        if self.add_special_tokens:
            must_keep |= set(SPECIAL_TOKENS)
        # keep all length-1 symbols to guarantee segmentability
        must_keep |= {s for s in self.probs if len(s) == 1}

        heap = [(p, s) for s, p in self.probs.items() if s not in must_keep]
        heapq.heapify(heap)

        # remove lowest-probability tokens
        for _ in range(num_to_remove):
            if not heap:
                break
            _, sym = heapq.heappop(heap)
            self.probs.pop(sym, None)

        # Rebuild symbol tables
        self.id2sym = list(self.probs.keys())
        self.sym2id = {sym: i for i, sym in enumerate(self.id2sym)}

        # renormalize
        Z = sum(self.probs.values())
        if Z > 0:
            self.probs = {w: p / Z for w, p in self.probs.items()}

    def train(self, corpus, max_iters=5, verbose=False):
        """Learn the pieces and their probabilities with EM.

        Args:
            corpus (str | Iterable[str]): Sentences. A string is split after ".", "!"
                and "?", which stay with their sentence, and at line ends, which are
                not learned. Spaces around a sentence and sentences of whitespace only are
                dropped, and tabs stay if the regex pattern keeps them. Pass a list to keep
                line breaks inside sentences.
            max_iters (int): Largest number of EM steps, each followed by pruning.
            verbose (bool): Print the log-likelihood and vocabulary size of each step.

        Raises:
            ValueError: If the corpus gives an empty vocabulary.
        """
        corpus = self._prepare_corpus(corpus)
        self._init_vocab(corpus)

        prev_log_likelihood = -float("inf")

        for it in range(max_iters):
            total_counts = defaultdict(float)
            total_log_likelihood = 0.0

            for sentence in corpus:
                counts, logp = self.forward_backward(sentence)
                total_log_likelihood += logp
                for k, v in counts.items():
                    total_counts[k] += v

            self.m_step(total_counts)

            self.prune()

            if len(self.probs) > self.vocab_size:
                old = self.prune_ratio
                self.prune_ratio = 1.0
                self.prune()
                self.prune_ratio = old

            if verbose:
                print(f"[iter {it+1}] log-likelihood: {total_log_likelihood:.4f}, vocab: {len(self.probs)}")

            # Convergence check
            if abs(total_log_likelihood - prev_log_likelihood) < 1e-5:
                break
            prev_log_likelihood = total_log_likelihood

    def encode(self, sentence, add_bos=False, add_eos=False):
        """Return the most probable token IDs, using Viterbi and optional BOS or EOS IDs.

        Args:
            sentence (str): Text to encode.
            add_bos (bool): Put the ``<bos>`` ID first, if special tokens are enabled.
            add_eos (bool): Put the ``<eos>`` ID last, if special tokens are enabled.

        Returns:
            list[int]: Token IDs. Each unknown character gives one ``<unk>`` ID. The text
            of a special token, e.g. "<eos>", gives the IDs of other pieces.

        Raises:
            RuntimeError: If the tokenizer has not been trained or loaded.
            ValueError: If a character is unknown and special tokens are disabled.
        """
        if not self.probs:
            raise RuntimeError(
                "UnigramTokenizer has no vocabulary yet. Call train() or load() before encode()."
            )
        sentence = self._normalize_text(sentence)
        N = len(sentence)
        reserved = self._reserved_pieces()
        best_logprob = [-float("inf")] * (N + 1)
        best_logprob[0] = 0.0
        best_seg = [-1] * (N + 1)
        unknown_logprob = math.log(self.probs.get("<unk>", 1e-8))

        # DP forward pass
        for i in range(1, N + 1):
            for j in range(max(0, i - self.max_len), i):
                sub = sentence[j:i]
                if sub in self.probs and sub not in reserved:
                    logp = best_logprob[j] + math.log(self.probs[sub])
                    if logp > best_logprob[i]:
                        best_logprob[i] = logp
                        best_seg[i] = j
            if best_seg[i] == -1:
                if not self.add_special_tokens:
                    raise ValueError(
                        f"Character {sentence[i - 1]!r} is not in the vocabulary. Train on text that "
                        "contains it, or use add_special_tokens=True to encode it as <unk>."
                    )
                # Consume one unknown character so known pieces after it remain reachable.
                best_seg[i] = i - 1
                best_logprob[i] = best_logprob[i - 1] + unknown_logprob

        # Backtrack for best segmentation
        tokens = []
        i = N
        while i > 0:
            j = best_seg[i]
            tokens.append(sentence[j:i])
            i = j
        tokens.reverse()

        # Convert to ids
        ids = [self.sym2id[tok] if tok in self.sym2id else self.sym2id["<unk>"] for tok in tokens]
        if self.add_special_tokens:
            if add_bos and "<bos>" in self.sym2id:
                ids = [self.sym2id["<bos>"]] + ids
            if add_eos and "<eos>" in self.sym2id:
                ids = ids + [self.sym2id["<eos>"]]
        return ids
    
    def encode_batch(self, texts, add_bos=False, add_eos=False):
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

    def decode(self, ids, strip_specials=True):
        """Return the normalized text for a sequence of integer token IDs.

        If strip_specials is True (default), omit enabled special tokens.
        Whitespace retained by the pretokenizer is preserved.
        """
        tokens = [self.id2sym[i] if i < len(self.id2sym) else "<unk>" for i in ids]
        if strip_specials and self.add_special_tokens:
            tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        # Only the first marker is synthetic. Each subsequent marker encodes a space.
        return "".join(tokens).removeprefix("▁").replace("▁", " ")
    
    def decode_batch(self, batch_ids, strip_specials=True):
        return [self.decode(ids, strip_specials=strip_specials) for ids in batch_ids]
    
    def save(self, path):
        """Save the vocabulary, piece probabilities and encoding settings to JSON.

        Raises:
            RuntimeError: If the tokenizer has not been trained or loaded. An existing file
                stays unchanged.
        """
        # Check before opening the file, because opening it erases an earlier model.
        if not self.probs:
            raise RuntimeError(
                "UnigramTokenizer has no vocabulary yet. Call train() or load() before save()."
            )
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "vocab_size": self.vocab_size,
                "max_len": self.max_len,
                "regex_pattern": self.regex.pattern if self.regex is not None else None,
                "regex_engine": None if self.regex is None else (
                    "re" if isinstance(self.regex, re.Pattern) else "regex"
                ),
                "lowercase": self.lowercase,
                "add_special_tokens": self.add_special_tokens,
                "id2sym": self.id2sym,
                "probs": [self.probs[s] for s in self.id2sym],
            }, f, ensure_ascii=False)

    def load(self, path):
        """Restore the vocabulary, piece probabilities and encoding settings from JSON.

        Older models load unchanged, but should be trained again: their training ignored
        long sentences and removed ".", "!" and "?" from a corpus given as one string.
        """
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

            self.vocab_size = obj["vocab_size"]
            self.max_len = obj["max_len"]
            # restore config
            self.lowercase = obj.get("lowercase", True)
            self.add_special_tokens = obj.get("add_special_tokens", True)
            pattern = obj.get("regex_pattern")
            self.regex = _restore_pattern(pattern, obj.get("regex_engine"))

            self.id2sym = obj["id2sym"]
            self.sym2id = {s: i for i, s in enumerate(self.id2sym)}
            self.probs = dict(zip(self.id2sym, obj["probs"], strict=False))
