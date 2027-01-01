import math

import numpy as np

import lunarlearn.core.backend.backend as backend
import lunarlearn.ml.base as base
from lunarlearn.core import Tensor
from lunarlearn.ml.base import ClusterMixin, Estimator, _check_X, _column_mean

# Largest number of distances in memory at the same time (one row if it is longer). On the CPU a
# small block stays in the cache. On the GPU every operation has a fixed cost, so a large block is
# better.
_CPU_BLOCK_SIZE = 2**18
_GPU_BLOCK_SIZE = 2**22


class DBSCAN(Estimator, ClusterMixin):
    """
    Density-based clustering (Ester et al., 1996).

    A cluster is a region with many points close to each other. It can have any shape, the number
    of clusters is not chosen in advance, and points far from all regions are noise.

    The neighbors of a point are all points within the distance eps, including the point itself.

    - A core point has at least min_samples neighbors.
    - Core points that are neighbors belong to the same cluster, so the clusters are the connected
      components of the graph of core points.
    - A border point is not a core point but has one as a neighbor. It joins the cluster of this
      core point and does not extend it further. With core points of several clusters as neighbors
      it joins the one with the lowest number.
    - Every other point is noise and has the label -1.

    Clusters are numbered 0, 1, ... in the order of their first core points in the data, so the
    labels are the same as in scikit-learn.

    Parameters
    ----------
    eps : float
        Radius of the neighborhood. A point exactly at the distance eps is a neighbor.
        Defaults to 0.5.
    min_samples : int
        Number of neighbors, counting the point itself, that makes a core point. Defaults to 5.

    Attributes
    ----------
    labels_ : array of shape (n_samples,), int64
        Cluster of every sample, or -1 for noise.
    core_sample_indices_ : array of shape (n_core_samples,), int64
        Positions of the core points in the data, sorted.
    components_ : array of shape (n_core_samples, n_features)
        Copy of the core points.

    Notes
    -----
    All pairs are compared, so the time grows with n^2, but the distances are computed in blocks
    and the matrix (n, n) never exists.

    A squared distance has a rounding error of about u R^2, where R is the largest distance of a
    point from the mean and u = 6e-8 in float32 (1e-16 in float64). So a pair whose distance
    differs from eps by less than about u R^2 / eps can fall on either side of eps. In float32
    choose eps well above 1e-3 R. Coordinates on a grid, e.g. whole numbers or multiples of 1/4,
    have exact distances as long as their squares fit in the precision.

    Examples
    --------
    >>> model = DBSCAN(eps=0.3, min_samples=5).fit(X)
    >>> model.labels_
    >>> labels = DBSCAN(eps=0.3).fit_predict(X)
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples

        self.labels_ = None  # xp.ndarray shape (n,)
        self.core_sample_indices_ = None  # xp.ndarray shape (m,)
        self.components_ = None  # xp.ndarray shape (m, d)

    def fit(self, X: Tensor):
        """
        Find the clusters.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        DBSCAN
            The fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity, if eps is not a positive
            number, or if min_samples is not a positive integer.
        RuntimeError
            If X is on another device than the active backend.
        """
        if not 0 < self.eps < math.inf:
            raise ValueError(f"eps must be a positive finite number, got {self.eps}.")
        if not isinstance(self.min_samples, (int, np.integer)) or self.min_samples < 1:
            raise ValueError(f"min_samples must be an integer of at least 1, got {self.min_samples}.")
        X = _check_X(X)
        xp = backend.xp
        n_samples = len(X)
        points, radius_sq = _center_and_scale(X, self.eps)

        counts = []
        for start, is_neighbor in _neighbor_blocks(points, points, radius_sq):
            # Rounding must not separate a point from itself.
            rows = xp.arange(len(is_neighbor))
            is_neighbor[rows, start + rows] = True
            counts.append(xp.count_nonzero(is_neighbor, axis=1))
        is_core = xp.concatenate(counts) >= self.min_samples
        core = xp.flatnonzero(is_core)

        labels = xp.full(n_samples, -1, dtype=xp.int64)
        if len(core):
            clusters = _connected_components(points[core], radius_sq)
            labels[core] = clusters
            others = xp.flatnonzero(~is_core)
            if len(others):
                # The lowest cluster among the neighboring core points, or -1 without any.
                labels[others], _ = _neighbor_labels(
                    points[others], points[core], clusters, radius_sq
                )

        self.labels_ = labels
        self.core_sample_indices_ = core.astype(xp.int64)
        self.components_ = X[core]  # indexing with an array copies
        return self

    def fit_predict(self, X, y=None) -> Tensor:
        """
        Find the clusters of X of shape (n, d) and return a copy of labels_ as a Tensor (n,), int64.

        y is ignored. It exists so that all estimators can be called in the same way. The
        exceptions are those of fit.
        """
        labels = self.fit(X).labels_
        return Tensor(labels, dtype=labels.dtype)

    def predict(self, X):
        """
        Raise NotImplementedError, because DBSCAN has no rule for new points.

        A new point can turn its neighbors into core points and join two clusters, which would
        change the labels of the training data. Use fit_predict on all data.
        """
        raise NotImplementedError(
            "DBSCAN cannot label new points, because a new point could join two clusters. "
            "Use fit_predict(X) on all data, or labels_ after fit."
        )


# ======================================================
# Neighbors
# ======================================================
def _center_and_scale(X, eps):
    """
    Move X close to zero, divide it by a power of two, and return it with eps^2 in the new unit.

    _squared_distances loses the digits of small distances if the points are far from zero. The
    mean of the data solves this, but it is rounded, and so are the differences from it: whole
    numbers 1 apart could end up 1.0000001 apart, which matters for eps = 1. So the mean is first
    rounded to a multiple of g, a power of two just above the largest |x - mean|. The points are
    then still near zero, and points on a grid stay on it exactly.

    The division by g changes only the exponents. No square can then overflow or become 0.
    """
    xp = backend.xp
    mean = _column_mean(X)
    # Opposite signs can make the distance to the mean larger than the dtype limit.
    half_span = float(xp.abs(X * 0.5 - mean * 0.5).max())
    exponent = math.frexp(half_span)[1] + 1 if half_span else 0
    if exponent >= 0:
        # Round in units of g: the rounded center itself can be 2^128 in float32.
        points = xp.ldexp(X, -exponent) - xp.rint(xp.ldexp(mean, -exponent))
    else:
        # Scaling up a large constant column would overflow. Once the spacing
        # reaches g the mean is already on the grid, so leave it unchanged.
        on_grid = xp.abs(mean) >= math.ldexp(1.0, exponent + xp.finfo(X.dtype).nmant)
        scaled = xp.ldexp(xp.where(on_grid, 0, mean), -exponent)
        shift = xp.where(on_grid, mean, xp.ldexp(xp.rint(scaled), exponent))
        points = xp.ldexp(X - shift, -exponent)
    # All coordinates are now in [-1.5, 1.5], so a radius of 2^49 or more joins everything. The
    # limit keeps its square finite in float32.
    mantissa, eps_exponent = math.frexp(eps)
    radius = math.ldexp(mantissa, min(eps_exponent - exponent, 50))
    return points, radius**2


class _ReferenceRows:
    """Keep the rows of C (m, d) and their squared norms (m,) together across query blocks."""

    def __init__(self, C):
        self.rows = C
        self.squared_norms = (C**2).sum(axis=1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _squared_distances(X, references):
    """Compare a query block with the same reference rows using their cached norms."""
    return base._squared_distances(X, references.rows, references.squared_norms)


def _neighbor_blocks(X, C, radius_sq):
    """
    Yield (start, mask) for consecutive blocks of rows of X (n, d).

    mask (b, m) tells which rows of C (m, d) are neighbors of the rows start, ..., start + b - 1.
    """
    block_size = _GPU_BLOCK_SIZE if backend.get_device() == "gpu" else _CPU_BLOCK_SIZE
    references = _ReferenceRows(C)
    size = max(1, block_size // len(references))
    for start in range(0, len(X), size):
        yield start, _squared_distances(X[start : start + size], references) <= radius_sq


def _neighbor_labels(X, C, labels, radius_sq):
    """
    Return the lowest and the highest label among the neighbors in C (m, d) of every row of X (n, d).

    Rows without a neighbor get -1 twice. The labels (m,) must not be negative.
    """
    xp = backend.xp
    # With the columns sorted by label, the first neighbor has the lowest label and the last one
    # the highest. argmax finds the first True, and no array (b, m) of labels is needed.
    order = xp.argsort(labels)
    C, labels = C[order], labels[order]
    first, last, found = [], [], []
    for _, is_neighbor in _neighbor_blocks(X, C, radius_sq):
        column = is_neighbor.argmax(axis=1)
        first.append(column)
        last.append(len(C) - 1 - is_neighbor[:, ::-1].argmax(axis=1))
        found.append(is_neighbor[xp.arange(len(column)), column])
    found = xp.concatenate(found)
    return tuple(xp.where(found, labels[xp.concatenate(side)], -1) for side in (first, last))


def _connected_components(X, radius_sq):
    """
    Return the number of the connected component of every row of X (m, d), int64.

    Components are numbered by their first rows.

    Every point has a parent with an index not above its own. A point that is its own parent is a
    root, and the points under one root are known to be connected. At first all points are roots.
    One round

    1. finds for every point the lowest and the highest root among its neighbors,
    2. hangs the root of the point and the highest root under the lowest one, and
    3. replaces the parent of every point by its root.

    A tree with a neighboring tree joins another one at least in every second round, so the number
    of rounds grows only with log(m), also for a long chain of points. Spreading the lowest index
    from neighbor to neighbor would need as many rounds as the chain has points.

    If the lowest and the highest root are equal, all neighbors of the point are in one tree. Trees
    are never divided, so later rounds skip this point. Soon only the points where two trees meet
    are left, and the work ends when there are none.
    """
    xp = backend.xp
    roots = xp.arange(len(X))
    active = roots  # points that may still have neighbors in different trees
    while len(active):
        lowest, highest = _neighbor_labels(X[active], X, roots, radius_sq)
        # The point is its own neighbor, even if rounding says no.
        own = roots[active]
        lowest = xp.where(lowest < 0, own, xp.minimum(lowest, own))
        highest = xp.maximum(highest, own)
        meets = lowest != highest
        active, own, lowest, highest = active[meets], own[meets], lowest[meets], highest[meets]
        parents = roots.copy()
        # A root can be found by many points, and it needs the lowest of their proposals.
        xp.minimum.at(parents, own, lowest)
        xp.minimum.at(parents, highest, lowest)
        # parents[parents] halves the depth of the trees, so log2(m) steps reach the roots.
        for _ in range(len(X).bit_length()):
            parents = parents[parents]
        roots = parents
    # The root is the first row of its component. unique sorts the roots.
    _, numbers = xp.unique(roots, return_inverse=True)
    return numbers.reshape(-1).astype(xp.int64)
