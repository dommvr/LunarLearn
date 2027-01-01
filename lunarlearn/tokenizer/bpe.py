import json
import heapq
import re
from collections import Counter, OrderedDict, defaultdict
from .utils import _restore_pattern, compile_pattern

# Limits of the encoded chunks that a tokenizer keeps between calls. Typical words of a
# corpus fit, and even the longest chunks allowed here stay below about 100 MB in total.
_CACHED_CHUNKS = 65_536
_CACHED_CHUNK_CHARS = 32


class BPETokenizer:
    """Learn byte-pair merges and encode text by replaying them.

    Training starts from single symbols and repeatedly replaces the most frequent
    adjacent pair with a new symbol. With a regex pattern the text is first split into
    chunks, as in GPT-2. Pairs are counted and merged only inside a chunk, so no token
    crosses a chunk boundary, and text that the pattern does not match is dropped.
    Without a pattern the whole text is one chunk.

    Parameters
    ----------
    type : {"bytes", "characters"}, default="bytes"
        First symbols: the 256 byte values, which cover any UTF-8 text, or the
        characters of the training text.
    vocab_size : int, default=32000
        Number of token IDs at which training stops, special tokens included.
    regex_pattern : tuple of (engine, pattern), optional
        Chunk pattern, e.g. from ``get_regex`` or ``build_regex``.
    lowercase : bool, default=True
        Lowercase the text before training and encoding.
    add_special_tokens : bool, default=True
        Reserve IDs for ``<pad>``, ``<unk>``, ``<bos>`` and ``<eos>``.
    freq_threshold : int, optional
        Stop training when the most frequent pair occurs fewer times than this.

    Raises
    ------
    ValueError
        If ``type`` is not one of the two supported values.

    Examples
    --------
    >>> tokenizer = BPETokenizer(vocab_size=300, regex_pattern=get_regex("gpt2"))
    >>> tokenizer.train("the cat sat on the mat")
    >>> tokenizer.decode(tokenizer.encode("the mat"))
    'the mat'
    """

    def __init__(self, type="bytes", vocab_size=32000, regex_pattern=None, lowercase=True, add_special_tokens=True, freq_threshold=None):
        if type not in ("bytes", "characters"):
            raise ValueError(f"type must be 'bytes' or 'characters', got {type!r}")
        self.type = type
        self.vocab_size = vocab_size
        self.regex = compile_pattern(regex_pattern) if regex_pattern is not None else None
        self.lowercase = lowercase
        self.add_special_tokens = add_special_tokens
        self.special_tokens = self._init_special_tokens()
        self.freq_threshold = freq_threshold

        self.merges = OrderedDict()
        self.id2sym = {}
        self.sym2id = {}
        self.next_id = 0
        # An empty vocabulary is valid after training on empty text, so keep a flag.
        self._trained = False
        # chunk -> tuple of its IDs under the current merges, see encode
        self._chunk_cache = {}

    def _init_special_tokens(self):
        if not self.add_special_tokens:
            return OrderedDict()
        start = 256 if self.type == "bytes" else 0
        return OrderedDict(
            (token, start + i)
            for i, token in enumerate(("<pad>", "<unk>", "<bos>", "<eos>"))
        )

    def _normalize_text(self, text: str):
        """Return the chunks of the text. Merges never cross from one to the next."""
        if self.lowercase:
            text = text.lower()
        if self.regex is not None:
            # finditer, because findall returns the groups of a pattern instead of its matches.
            return [match.group() for match in self.regex.finditer(text)]
        return [text]

    def _init_alphabet(self, chunk_counts):
        self.id2sym.clear()
        self.sym2id.clear()
        self.merges.clear()
        self._chunk_cache.clear()
        self.special_tokens = self._init_special_tokens()
        num_specials = len(self.special_tokens)
        if self.type == "bytes":
            for i in range(256):
                b = bytes([i])
                self.id2sym[i] = b
                self.sym2id[b] = i
            self.next_id = 256 + num_specials
        else:
            freq = Counter()
            for chunk, count in chunk_counts.items():
                for char in chunk:
                    freq[char] += count
            base = sorted(freq.keys(), key=lambda s: (-freq[s], s))
            for i, s in enumerate(base, start=num_specials):
                self.id2sym[i] = s
                self.sym2id[s] = i
            self.next_id = len(base) + num_specials

    def _chunk_to_ids(self, chunk):
        """Return the IDs of the single bytes or characters of one chunk."""
        if self.type == "bytes":
            return list(chunk.encode("utf-8"))
        if self.add_special_tokens:
            return [self.sym2id.get(c, self.special_tokens["<unk>"]) for c in chunk]
        for char in chunk:
            if char not in self.sym2id:
                raise ValueError(
                    f"Character {char!r} is not in the vocabulary. Train on text that "
                    "contains it, or use add_special_tokens=True to encode it as <unk>."
                )
        return [self.sym2id[c] for c in chunk]

    def _prepare_corpus(self, corpus):
        """Reset the vocabulary and return the distinct chunks as IDs, with their counts.

        Words repeat, so each distinct chunk is merged once and its pairs are weighted
        by the number of its occurrences.
        """
        chunk_counts = Counter(self._normalize_text(corpus))
        self._init_alphabet(chunk_counts)
        chunks = [self._chunk_to_ids(chunk) for chunk in chunk_counts]
        return chunks, list(chunk_counts.values())

    def _get_stats(self, chunks, counts):
        """Count adjacent pairs inside each chunk, weighted by the chunk counts."""
        stats = Counter()
        for ids, count in zip(chunks, counts, strict=True):
            if count == 1:
                stats.update(zip(ids, ids[1:], strict=False))
            else:
                for pair in zip(ids, ids[1:], strict=False):
                    stats[pair] += count
        return stats

    def _merge_once(self, ids, pair, new_id):
        a, b = pair
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out
    
    def _merge_and_track(self, ids, pair, new_id):
        """Merge like ``_merge_once`` and also return how the pair counts change.

        ``out`` followed by the unread IDs is always the current sequence. Replacing
        ``a b`` in ``x a b y`` removes (x, a), (a, b), (b, y) and adds (x, new), (new, y).
        """
        a, b = pair
        out = []
        changes = defaultdict(int)
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                changes[pair] -= 1
                if out:
                    changes[(out[-1], a)] -= 1
                    changes[(out[-1], new_id)] += 1
                if i + 2 < n:
                    changes[(b, ids[i + 2])] -= 1
                    changes[(new_id, ids[i + 2])] += 1
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out, changes

    def _add_merge(self, pair):
        """Give the merged pair the next ID and return this ID."""
        new_id = self.next_id
        self.id2sym[new_id] = self.id2sym[pair[0]] + self.id2sym[pair[1]]
        self.merges[pair] = new_id
        self.next_id += 1
        return new_id

    def _train_naive(self, corpus: str):
        chunks, counts = self._prepare_corpus(corpus)

        target_vocab = self.vocab_size
        while self.next_id < target_vocab:
            stats = self._get_stats(chunks, counts)
            if not stats:
                break
            # A tie goes to the pair that appears first in the text.
            pair, freq = stats.most_common(1)[0]
            if self.freq_threshold is not None and freq < self.freq_threshold:
                break
            new_id = self._add_merge(pair)
            chunks = [self._merge_once(ids, pair, new_id) for ids in chunks]

    def _train_heap(self, corpus: str):
        chunks, counts = self._prepare_corpus(corpus)

        # Step 1: Count all adjacent pairs and remember which chunks contain them
        pair_freq = self._get_stats(chunks, counts)
        pair_chunks = defaultdict(set)
        for index, ids in enumerate(chunks):
            for pair in zip(ids, ids[1:], strict=False):
                pair_chunks[pair].add(index)

        # Step 2: Build max-heap. A tie goes to the pair with the smallest IDs.
        heap = [(-freq, pair) for pair, freq in pair_freq.items()]
        heapq.heapify(heap)

        while heap and self.next_id < self.vocab_size:
            freq, pair = heapq.heappop(heap)
            freq = -freq

            # If the count has changed since the push (stale heap entry), skip
            if pair_freq[pair] != freq:
                continue

            # Optional: stop if below threshold
            if self.freq_threshold is not None and freq < self.freq_threshold:
                break

            # Merge. Only the chunks with this pair change, and only next to the merges.
            new_id = self._add_merge(pair)
            changed = set()
            for index in pair_chunks.pop(pair):
                chunks[index], changes = self._merge_and_track(chunks[index], pair, new_id)
                for other, change in changes.items():
                    pair_freq[other] += change * counts[index]
                    changed.add(other)
                    if change > 0:
                        pair_chunks[other].add(index)
            for other in changed:
                if pair_freq[other] > 0:
                    heapq.heappush(heap, (-pair_freq[other], other))

    def train(self, corpus: str, mode="naive"):
        """Learn adjacent-pair merges from a text corpus.

        Both modes merge the most frequent pair until ``vocab_size`` IDs exist, no pair
        is left or the best pair is below ``freq_threshold``. They are deterministic and
        differ only in speed and in the choice between equally frequent pairs.

        Args:
            corpus (str): Training text.
            mode (str): ``"naive"`` recounts all pairs after each merge and takes the
                tied pair that appears first in the text. ``"heap"`` updates only the
                counts that a merge changes and takes the tied pair with the smallest IDs.

        Raises:
            ValueError: If ``mode`` is not ``"naive"`` or ``"heap"``.
        """
        if mode == "naive":
            self._train_naive(corpus)
        elif mode == "heap":
            self._train_heap(corpus)
        else:
            raise ValueError(f"mode must be 'naive' or 'heap', got {mode!r}")
        self._trained = True

    def _encode_chunk(self, chunk):
        """Return the IDs of one chunk after all merges, the earliest learned merge first.

        Scanning the chunk again after every merge would take len(chunk) * merges steps.
        A merge changes only the pairs next to it, so a heap holds all pairs that can be
        merged, and only two new ones are added after each merge.
        """
        ids = self._chunk_to_ids(chunk)
        # Merge IDs increase in training order, so the smallest ID has priority. The position
        # comes second: of equal pairs the leftmost merges first, e.g. aaa -> (aa) a.
        heap = [
            (self.merges[pair], i)
            for i, pair in enumerate(zip(ids, ids[1:], strict=False))
            if pair in self.merges
        ]
        if not heap:
            return ids
        heapq.heapify(heap)

        # Neighbors of every position. A merged symbol stays at its left position, and the
        # right one becomes None. The last None stands for both ends, because ids[-1] is the
        # left neighbor of position 0. No pair with None is in merges.
        n = len(ids)
        ids.append(None)
        before = list(range(-1, n))
        after = list(range(1, n + 1))
        while heap:
            merged, left = heapq.heappop(heap)
            right = after[left]
            # An earlier merge has used one of the two symbols.
            if self.merges.get((ids[left], ids[right])) != merged:
                continue
            ids[left], ids[right] = merged, None
            after[left] = after[right]
            before[after[left]] = left
            # The new pairs contain the merged symbol, so they were learned later and have
            # larger IDs. The order is therefore the same as with a scan after each merge.
            for start, end in ((before[left], left), (left, after[left])):
                new = self.merges.get((ids[start], ids[end]))
                if new is not None:
                    heapq.heappush(heap, (new, start))
        return [i for i in ids if i is not None]

    def encode(self, text: str, add_bos=False, add_eos=False):
        """Encode text as token IDs.

        The merges are applied inside each chunk in the order in which they were learned.
        The IDs of up to 65 536 short chunks are kept for later calls, so encoding many
        texts one by one replays the merges only once per distinct word. ``train`` and
        ``load`` clear them. Do not edit ``merges`` or ``special_tokens`` by hand
        between calls, because the kept IDs would not change.

        Args:
            text (str): Text to encode.
            add_bos (bool): Put the ``<bos>`` ID first, if special tokens are enabled.
            add_eos (bool): Put the ``<eos>`` ID last, if special tokens are enabled.

        Returns:
            list[int]: Token IDs. With ``type="characters"`` an unknown character gives
            the ``<unk>`` ID.

        Raises:
            RuntimeError: If the tokenizer has not been trained or loaded.
            ValueError: If a character is unknown and special tokens are disabled.
        """
        if not self._trained:
            raise RuntimeError(
                "BPETokenizer has no vocabulary yet. Call train() or load() before encode()."
            )
        # Words repeat within a text and between texts, so each distinct chunk is encoded
        # once. Chunks that do not fit in the cache are remembered only during this call.
        cache = self._chunk_cache
        local = {}
        ids = []
        for chunk in self._normalize_text(text):
            encoded = cache.get(chunk) or local.get(chunk)
            if encoded is None:
                encoded = tuple(self._encode_chunk(chunk))
                fits = len(cache) < _CACHED_CHUNKS and len(chunk) <= _CACHED_CHUNK_CHARS
                (cache if fits else local)[chunk] = encoded
            ids.extend(encoded)

        if self.add_special_tokens:
            if add_bos:
                ids = [self.special_tokens["<bos>"]] + ids
            if add_eos:
                ids.append(self.special_tokens["<eos>"])
        return ids

    def encode_batch(self, texts, add_bos=False, add_eos=False):
        return [self.encode(t, add_bos, add_eos) for t in texts]
    
    def decode(self, ids):
        """Decode token IDs to text, omitting special tokens."""
        special_ids = set(self.special_tokens.values())
        pieces = []
        for i in ids:
            if i in special_ids:
                continue
            piece = self.id2sym.get(i)
            if piece is None:
                continue
            pieces.append(piece)
        
        if self.type == "bytes":
            b = b"".join(p if isinstance(p, (bytes, bytearray)) else str(p).encode("utf-8") for p in pieces)
            return b.decode("utf-8", errors="ignore")
        else:
            return "".join(pieces)
        
    def decode_batch(self, batch_ids):
        return [self.decode(ids) for ids in batch_ids]

    def save(self, path):
        """Save the vocabulary, learned merges and encoding settings to a JSON file.

        Raises:
            RuntimeError: If the tokenizer has not been trained or loaded. An existing file
                stays unchanged.
        """
        # Check before opening the file, because opening it erases an earlier model.
        if not self._trained:
            raise RuntimeError(
                "BPETokenizer has no vocabulary yet. Call train() or load() before save()."
            )
        obj = {
            "type": self.type,
            "vocab_size": self.vocab_size,
            "lowercase": self.lowercase,
            "regex": self.regex.pattern if self.regex is not None else None,
            "regex_engine": None if self.regex is None else (
                "re" if isinstance(self.regex, re.Pattern) else "regex"
            ),
            "add_special_tokens": self.add_special_tokens,
            "merges": [[a, b, new] for (a,b), new in self.merges.items()],
            "id2sym": {str(k): (v.decode("latin1") if isinstance(v, (bytes, bytearray)) else v)
                       for k,v in self.id2sym.items()},
            "special_tokens": list(self.special_tokens.items()),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    def load(self, path):
        """Restore the vocabulary, learned merges and encoding settings from JSON.

        A model with a regex pattern that was trained before merges were limited to
        chunks still loads and decodes its stored IDs, but it must be trained again.
        Its merges across chunks are never used now. With ``type="characters"`` its
        first symbols are whole chunks, so most characters of a text are unknown.
        """
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        self._chunk_cache.clear()
        self.type = obj["type"]
        self.vocab_size = obj["vocab_size"]
        self.lowercase = obj["lowercase"]
        self.regex = _restore_pattern(obj["regex"], obj.get("regex_engine"))
        self.add_special_tokens = obj.get("add_special_tokens", self.add_special_tokens)
        self.special_tokens = OrderedDict(obj["special_tokens"] if self.add_special_tokens else [])
        # restore id2sym
        self.id2sym = {}
        for k, v in obj["id2sym"].items():
            k = int(k)
            if self.type == "bytes":
                self.id2sym[k] = v.encode("latin1")
            else:
                self.id2sym[k] = v
        self.merges = OrderedDict()
        for a,b,new in obj["merges"]:
            self.merges[(a,b)] = new
        merged_ids = set(self.merges.values())
        self.sym2id = {sym: idx for idx, sym in self.id2sym.items() if idx not in merged_ids}
        self.next_id = max((*self.id2sym, *self.special_tokens.values()), default=-1) + 1
        # Older files could reuse data IDs for specials. Keep vocabulary and merge IDs intact.
        for token, idx in self.special_tokens.items():
            if idx in self.id2sym:
                self.special_tokens[token] = self.next_id
                self.next_id += 1
        self._trained = True
