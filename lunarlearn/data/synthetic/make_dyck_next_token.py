import numpy as np

from lunarlearn.data.synthetic.utils import (
    _get_rng,
    _shift_for_next_token,
    _pad_1d,
    _to_active_device,
    _check_counts,
)


def make_dyck_next_token(
    n_samples=2000,
    max_len=64,        # total length including BOS, EOS (fixed length output)
    max_depth=8,
    pad_token=0,
    bos_token=1,
    eos_token=2,
    open_token=3,      # "("
    close_token=4,     # ")"
    random_state=None,
):
    """
    Generates balanced parentheses strings (Dyck-1), then returns next-token prediction pairs.

    Output:
      seq: (N, T) int64 = [BOS, ...parens..., EOS, PAD...]
      X, Y: next-token inputs/targets where:
        X = seq[:, :-1]
        Y = seq[:, 1:]
      lengths: (N,) true length including BOS/EOS

    The values are drawn on the CPU, so a seed gives the same data on CPU and GPU. Arrays are
    returned on the active device in int64.
    random_state=None uses backend.SEED, and the global generator is not changed.

    Raises:
        ValueError: If n_samples < 1, max_len < 2 or max_depth < 1.
    """
    _check_counts(n_samples=n_samples)
    _check_counts(max_len=max_len, minimum=2)  # BOS and EOS
    _check_counts(max_depth=max_depth)
    rng = _get_rng(random_state)
    T = int(max_len)

    seqs = np.full((n_samples, T), pad_token, dtype=np.int64)
    lengths = np.empty((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        # Build a balanced sequence by random stack actions with constraints
        stack = 0
        tokens = [bos_token]

        # We generate until we decide to stop, then close all opens, then add EOS.
        # Keep it under T.
        while True:
            # One more "(" needs room for itself, for a ")" to every open bracket and to itself,
            # and for EOS: stack + 3 tokens. With less room, close everything. In an even T the
            # room is never exactly stack + 2, in an odd T one place is left for PAD.
            remaining = T - len(tokens)
            if remaining <= (stack + 2):
                break

            # Stop with some probability once we have something
            if len(tokens) > 2 and float(rng.uniform(0.0, 1.0)) < 0.05:
                break

            # Choose open vs close
            if stack == 0:
                action = "open"
            elif stack >= int(max_depth):
                action = "close"
            else:
                action = "open" if float(rng.uniform(0.0, 1.0)) < 0.5 else "close"

            if action == "open":
                tokens.append(open_token)
                stack += 1
            else:
                tokens.append(close_token)
                stack -= 1

        # Close everything
        while stack > 0 and (len(tokens) + 1) < T:
            tokens.append(close_token)
            stack -= 1

        # EOS
        if len(tokens) < T:
            tokens.append(eos_token)

        padded, n = _pad_1d(tokens, T, pad_token)
        seqs[i] = np.asarray(padded, dtype=np.int64)
        lengths[i] = n

    seqs, lengths = _to_active_device((seqs, lengths))
    X, Y = _shift_for_next_token(seqs, pad_token)
    return seqs, X, Y, lengths
