import lunarlearn.core.backend.backend as backend


def _eigh(matrix):
    """
    Return the ascending eigenvalues (d,) and eigenvectors (d, d) of a symmetric matrix.

    For a matrix of zeros, e.g. the covariance of constant data, eigh on the GPU reads memory that
    was never set. If an earlier computation left NaN there, the eigenvalues are NaN. The identity
    I has the same eigenvectors and the eigenvalues 1, so add I to such a matrix and subtract 1
    from the result. Every other matrix stays exactly the same.
    """
    xp = backend.get_array_module(matrix)
    is_zero = ~matrix.any()  # stays on the GPU, so there is no wait for its value
    identity = xp.eye(len(matrix), dtype=matrix.dtype)
    eigvals, eigvecs = xp.linalg.eigh(xp.where(is_zero, identity, matrix))
    return eigvals - is_zero, eigvecs
