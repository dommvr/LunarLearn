
from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _make_lengths,
    _draw_tokens,
    _frame_rows,
    _to_active_device,
    _check_counts,
)


def make_copy_task(
    n_samples=2000,
    vocab_size=50,
    min_len=4,
    max_len=20,
    pad_token=0,
    bos_token=1,
    eos_token=2,
    random_state=None,
):
    """
    Copy task:
      src: [BOS, x1..xL, EOS] padded to T
      tgt: [BOS, x1..xL, EOS] padded to T

    Tokens are sampled from [3..vocab_size-1].
    Returns:
      src: (N, T) int64
      tgt: (N, T) int64
      lengths: (N,) int64 (true length incl BOS/EOS)

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: If n_samples < 1, vocab_size <= 3, min_len < 0 or min_len > max_len.
    """
    _check_counts(n_samples=n_samples)
    if vocab_size <= 3:
        raise ValueError("vocab_size must be > 3")
    rng = _get_rng(random_state)

    Ls = _make_lengths(rng, n_samples, min_len, max_len)
    T = int(max_len) + 2  # BOS + ... + EOS

    tokens, _ = _draw_tokens(rng, Ls, vocab_size)
    src = _frame_rows(tokens, Ls, T, pad_token, bos_token, eos_token)

    return _to_active_device((src, src.copy(), Ls + 2))
