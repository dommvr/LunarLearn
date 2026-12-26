import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _column_mean, _power_of_two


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


def _scale_tiny_columns(X):
    """
    Multiply columns whose squares are too small for the dtype by a power of two.

    The smallest normal number of float32 is 1.2e-38. The squares of a feature near 1e-20 are below
    it, so ||x_j||^2 loses digits or becomes 0, and the feature gets a wrong weight. With
    x'_j = c_j x_j the predictions stay the same for w_j = c_j w'_j:

        x'_j w'_j = x_j c_j w'_j = x_j w_j.

    A power of two changes only the exponents of the numbers, so there is no new rounding. Other
    columns have c_j = 1 and do not change. Large columns are not scaled, so their infinite
    squares still give an error.

    Parameters
    ----------
    X : array of shape (n, d)

    Returns
    -------
    X : array of shape (n, d)
    factors : array of shape (d,)
        The factors c_j. The weights for the original columns are w' * factors.
    """
    xp = backend.xp
    info = xp.finfo(X.dtype)
    # Column j has max |x_ij| = m * 2^e_j with 1/2 <= m < 1. Its square should be above the smallest
    # normal number 2^minexp by the factor 2^nmant, the precision of the dtype. The lost squares of
    # the smaller values are then only rounding errors of ||x_j||^2. The limit is 2^-52 in float32.
    _, exponents = xp.frexp(xp.abs(X).max(axis=0))
    limit = (info.minexp + info.nmant) // 2
    # A column of zeros has the exponent 0, so it keeps the factor 1.
    factors = _power_of_two(xp.where(exponents < limit, -exponents, 0))
    return X * factors, factors


def _diagonal_penalty(XtX, alpha, eps):
    """
    Return the penalties p for the diagonal of X^T X, which make the system solvable.

    With the squared norm (X^T X)_jj = ||x_j||^2 of feature j,

        p_j = max(alpha, delta (X^T X)_jj),   delta = max(eps, 10 * machine epsilon).

    Linearly dependent columns make X^T X singular, and a small penalty removes the zero
    eigenvalues. Each entry of X^T X is rounded by about machine epsilon * (X^T X)_jj, so a
    smaller penalty is lost in the rounding errors and the matrix can stay singular. The factor
    10 puts the penalty above them.

    The penalty is relative to ||x_j||^2, so the unit of a feature does not matter: a feature
    with values a million times smaller gets a weight a million times larger, and the
    predictions stay the same. A fixed number would be a strong penalty for tiny values.

    The maximum, not the sum, leaves every alpha above this limit exactly as the user set it.

    Parameters
    ----------
    XtX : array of shape (d, d)
    alpha : float
        Strength of the L2 penalty chosen by the user, or 0.
    eps : float
        Smallest penalty relative to the squared norm of a feature.

    Returns
    -------
    array of shape (d,)
    """
    xp = backend.xp
    squared_norms = xp.diag(XtX)
    # A column of zeros has no scale. Any positive penalty gives it the weight 0.
    squared_norms = xp.where(squared_norms > 0, squared_norms, xp.ones_like(squared_norms))
    delta = max(eps, 10 * float(xp.finfo(XtX.dtype).eps))
    return xp.maximum(delta * squared_norms, alpha)


def _coordinate_descent(X, y, l1, l2, max_iter, tol, eps):
    """
    Minimize 1/2 ||y - X w||^2 + l1 ||w||_1 + l2/2 ||w||^2 over one weight at a time.

    Let r_j = y - sum_{k != j} x_k w_k be the residual without feature j and
    rho_j = x_j^T r_j. With the other weights fixed, the minimum over w_j is

        w_j = S(rho_j, l1) / (||x_j||^2 + l2),   S(rho, l1) = sign(rho) max(|rho| - l1, 0).

    The soft threshold S gives exact zeros: a feature that explains less than l1 is dropped.

    The data enter only through G = X^T X and q = X^T y, because rho_j = q_j - G_j w + G_jj w_j.
    Computing both once makes a step cost O(d) instead of O(n d). The loop runs in NumPy also
    for data on the GPU: every step needs the previous one, and launching a GPU kernel takes
    longer than such a small step. Float64 costs nothing here, but it cannot restore digits
    that G has lost, so center the data first.

    A change of w_j by dw_j changes the predictions X w by the vector dw_j x_j of the length
    |dw_j| ||x_j||. The loop ends when this is small relative to ||y|| for every feature. The
    weights alone say nothing, because their size depends on the units of X and y.

    Parameters
    ----------
    X : array of shape (n, d)
    y : array of shape (n,)
    l1, l2 : float
        Strengths of both penalties.
    max_iter : int
        Largest number of passes over all features.
    tol : float
        Stop after a pass with max_j |dw_j| ||x_j|| <= tol ||y||.
    eps : float
        Relative increase of ||x_j||^2 in the denominator.

    Returns
    -------
    array of shape (d,)
        Weights on the active device in the backend dtype.
    """
    G = backend.to_device(X.T @ X, "cpu").astype(np.float64)  # (d, d)
    q = backend.to_device(X.T @ y, "cpu").astype(np.float64)  # (d,)
    squared_norms = np.diag(G)
    denominator = squared_norms * (1 + eps) + l2
    denominator[denominator == 0] = 1.0  # a column of zeros has rho = 0, so its weight is 0
    norms = np.sqrt(squared_norms)
    # Dividing by the largest |y_i| first keeps the squares in the range of float32. For y near
    # 1e20 they would be infinite, and the loop would end after the first pass.
    xp = backend.xp
    largest = xp.abs(y).max()
    scaled = y / xp.where(largest > 0, largest, 1)
    limit = tol * float(largest * xp.sqrt(scaled @ scaled))
    w = np.zeros(len(q))

    for _ in range(max_iter):
        w_old = w.copy()
        for j in range(len(w)):
            rho = q[j] - G[j] @ w + G[j, j] * w[j]
            w[j] = np.sign(rho) * max(abs(rho) - l1, 0.0) / denominator[j]
        # For a constant y, centered to zeros, both sides are 0, hence <= and not <.
        if (np.abs(w - w_old) * norms).max() <= limit:
            break

    return backend.xp.asarray(w, dtype=backend.DTYPE)
