import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _column_mean


def _center(X, y, fit_intercept):
    """
    Remove the intercept b from least squares by centering X and y.

    For fixed weights the best intercept is b = mean(y) - mean(X) w. With this b the residual is

        y - X w - b = (y - mean(y)) - (X - mean(X)) w,

    so the weights are the solution for centered data without an intercept, and b follows.

    Centering is also needed for accuracy. For features shifted by 1e3 the entries of X^T X
    are about n * 1e6, while the information about the weights is in the variances of the
    features, about n. In float32 the rounding errors of X^T X are larger than that.

    Parameters
    ----------
    X : array of shape (n, d)
    y : array of shape (n,)
        Checked data. They may belong to the user, so they are not changed.
    fit_intercept : bool
        If False, the data stay as they are, because the model has to pass through the origin.

    Returns
    -------
    X, y : arrays of shape (n, d) and (n,)
    X_mean, y_mean : arrays of shape (d,) and ()
        Means for b = y_mean - X_mean @ w. They are zeros without an intercept.
    """
    xp = backend.xp
    if not fit_intercept:
        return X, y, xp.zeros(X.shape[1], dtype=X.dtype), xp.zeros((), dtype=y.dtype)
    X_mean, y_mean = _column_mean(X), _column_mean(y[:, None])[0]
    return X - X_mean, y - y_mean, X_mean, y_mean


def _coordinate_descent(X, y, l1, l2, max_iter, tol, eps):
    """
    Minimize 1/2 ||y - X w||^2 + l1 ||w||_1 + l2/2 ||w||^2 over one weight at a time.

    Let r_j = y - sum_{k != j} x_k w_k be the residual without feature j and
    rho_j = x_j^T r_j. With the other weights fixed, the minimum over w_j is

        w_j = S(rho_j, l1) / (x_j^T x_j + l2),   S(rho, l1) = sign(rho) max(|rho| - l1, 0).

    The soft threshold S gives exact zeros: a feature that explains less than l1 is dropped.

    The data enter only through G = X^T X and q = X^T y, because rho_j = q_j - G_j w + G_jj w_j.
    Computing both once makes a step cost O(d) instead of O(n d). The loop runs in NumPy also
    for data on the GPU: every step needs the previous one, and launching a GPU kernel takes
    longer than such a small step. Float64 costs nothing here, but it cannot restore digits
    that G has lost, so center the data first.

    Parameters
    ----------
    X : array of shape (n, d)
    y : array of shape (n,)
    l1, l2 : float
        Strengths of both penalties.
    max_iter : int
        Largest number of passes over all features.
    tol : float
        Stop when the sum of absolute changes of the weights in one pass is below tol.
    eps : float
        Added to the denominator, so a column of zeros does not divide by zero.

    Returns
    -------
    array of shape (d,)
        Weights on the active device in the backend dtype.
    """
    G = backend.to_device(X.T @ X, "cpu").astype(np.float64)  # (d, d)
    q = backend.to_device(X.T @ y, "cpu").astype(np.float64)  # (d,)
    denominator = np.diag(G) + l2 + eps
    w = np.zeros(len(q))

    for _ in range(max_iter):
        w_old = w.copy()
        for j in range(len(w)):
            rho = q[j] - G[j] @ w + G[j, j] * w[j]
            w[j] = np.sign(rho) * max(abs(rho) - l1, 0.0) / denominator[j]
        if np.abs(w - w_old).sum() < tol:
            break

    return backend.xp.asarray(w, dtype=backend.DTYPE)
