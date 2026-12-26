import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.data.dataloader.split import _split_sizes
from lunarlearn.data.synthetic.utils import _get_rng


def train_test_split_interactions(
    user_idx,
    item_idx,
    values,
    test_size=0.2,
    shuffle=True,
    random_state=None,
    timestamps=None,
):
    """
    Split interaction triplets either randomly or chronologically (if timestamps provided).

    Args:
        user_idx, item_idx (ndarray): Users and items, shape (n,).
        values (ndarray): Ratings or implicit labels, shape (n,).
        test_size (float or int): A fraction in (0, 1), rounded up to whole samples, or the number
            of test samples, as in the other splits of lunarlearn.data.
        shuffle (bool): Draw the test samples. If False, the last ones are the test set.
        random_state (int, optional): Seed of the order. None uses backend.SEED. The same seed gives
            the same split on CPU and GPU, and the global generator is not changed.
        timestamps (ndarray, optional): Times, shape (n,). If given, the newest interactions are the
            test set, and shuffle and random_state are not used.

    Returns:
        (u_tr, i_tr, v_tr), (u_te, i_te, v_te): Training and test parts. Every column keeps its
        dtype and stays on the device of the input.

    Raises:
        ValueError: If the columns or timestamps have different lengths, test_size is outside its
            range, or the training or test set would be empty.

    Example:
        >>> users, items, ratings, times = make_synthetic_ratings(seed_timestamp=True)
        >>> train, test = train_test_split_interactions(users, items, ratings, timestamps=times)
    """
    columns = {"user_idx": user_idx, "item_idx": item_idx, "values": values}
    if timestamps is not None:
        columns["timestamps"] = timestamps
    lengths = {name: len(column) for name, column in columns.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"All columns must have the same length, got {lengths}")

    n = lengths["user_idx"]
    if n == 0:
        raise ValueError("No interactions to split")
    n_train, _ = _split_sizes(n, test_size)

    # The order is computed on the CPU, like in the other splits.
    if timestamps is not None:
        order = np.argsort(backend.to_device(timestamps, "cpu"))  # oldest -> newest
    elif shuffle:
        order = _get_rng(random_state).permutation(n)
    else:
        order = np.arange(n)

    def take(indices):
        return tuple(
            column[backend.to_device(indices, backend.device_of(column))]
            for column in (user_idx, item_idx, values)
        )

    return take(order[:n_train]), take(order[n_train:])
