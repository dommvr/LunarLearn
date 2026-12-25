import lunarlearn.core.backend.backend as backend


def _check_n_components(n_components, largest, limit):
    """
    Return the number of components, by default the largest possible one.

    Parameters
    ----------
    n_components : int or None
    largest : int
    limit : str
        What the largest number comes from, for the error message.

    Raises
    ------
    ValueError
        If n_components is below 1 or above largest.
    """
    if n_components is None:
        return largest
    k = int(n_components)
    if not 1 <= k <= largest:
        raise ValueError(f"n_components must be between 1 and {limit} = {largest}, got {k}.")
    return k


def _fix_signs(components):
    """
    Return components (k, d) with signs that do not depend on the SVD or eigenvalue routine.

    If v is an eigenvector, so is -v, and every library and device may choose another one. As in
    scikit-learn, the weight with the largest absolute value in every row becomes positive.
    """
    xp = backend.xp
    largest = xp.abs(components).argmax(axis=1)  # (k,)
    signs = xp.sign(components[xp.arange(len(components)), largest])
    return components * signs[:, None]
