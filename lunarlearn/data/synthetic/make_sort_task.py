import numpy as np

from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _make_lengths,
    _draw_tokens,
    _frame_rows,
    _to_active_device,
    _check_counts,
)


def make_sort_task(
    n_samples=2000,
    vocab_size=50,
    min_len=4,
    max_len=20,
    pad_token=0,
    bos_token=1,
    eos_token=2,
    random_state=None,
    key_mod=None,   # if not None: sort by (token % key_mod), stable
):
    """
    Sort task:
      src: [BOS, x1..xL, EOS]
      tgt: [BOS, sorted(x), EOS]

    If key_mod is set, sort by key = token % key_mod (stable),
    which makes "sort by a key" without needing pairs.

    Returns:
      src, tgt: (N, max_len + 2) int64, padded with pad_token
      lengths: (N,) int64 (true length incl BOS/EOS)

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: If n_samples < 1, vocab_size <= 3, min_len < 0 or min_len > max_len, or key_mod
            < 1.
    """
    _check_counts(n_samples=n_samples)
    if key_mod is not None:
        _check_counts(key_mod=key_mod)
    if vocab_size <= 3:
        raise ValueError("vocab_size must be > 3")
    rng = _get_rng(random_state)

    Ls = _make_lengths(rng, n_samples, min_len, max_len)
    T = int(max_len) + 2

    tokens, rows = _draw_tokens(rng, Ls, vocab_size)
    src = _frame_rows(tokens, Ls, T, pad_token, bos_token, eos_token)
    # Sort by row, and inside a row by the key. lexsort is stable, so equal keys keep their order.
    key = tokens if key_mod is None else tokens % int(key_mod)
    order = np.lexsort((key, rows))
    tgt = _frame_rows(tokens[order], Ls, T, pad_token, bos_token, eos_token)

    return _to_active_device((src, tgt, Ls + 2))
