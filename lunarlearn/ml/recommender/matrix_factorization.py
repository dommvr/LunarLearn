from __future__ import annotations

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_finite_state, _check_fitted
from .utils import (
    _check_batch_size, _check_pairs, _check_ratings, _clip_ratings, _init_factors, _mini_batches,
    row_scatter_add,
)
from lunarlearn.core import Tensor



class MatrixFactorization(Estimator, RegressorMixin):
    """
    Basic Matrix Factorization for explicit feedback.

    Model:
        r_ui ≈ <p_u, q_i>

    where:
        - p_u ∈ R^k is user u latent vector
        - q_i ∈ R^k is item i latent vector

    Training minimizes the sum over the observed ratings (u, i, r)

        L = Σ [ 0.5 * e^2 + 0.5 * reg * (||p_u||^2 + ||q_i||^2) ],   e = r - <p_u, q_i>

    by mini-batch SGD. One step adds the gradients of all ratings in a batch B:

        p_u <- p_u + lr * Σ_{(u, i, r) in B} (e * q_i - reg * p_u)
        q_i <- q_i + lr * Σ_{(u, i, r) in B} (e * p_u - reg * q_i)

    The right sides use the factors from before the step. The penalty belongs to every rating, so
    a user or item with many ratings is penalized more often.

    Parameters
    ----------
    n_users, n_items : int, optional
        Numbers of users and items. By default fit takes the largest identifier plus 1.
    n_factors : int
        Length k of the latent vectors. Defaults to 32.
    lr : float
        Learning rate. Defaults to 0.01.
    reg : float
        L2 penalty of the factors. Defaults to 0.0.
    n_epochs : int
        Number of passes over all ratings. Defaults to 30. The first factors are close to 0, and so
        are their gradients, so the first epochs change little and a few epochs are not enough.
    shuffle : bool
        Whether to draw a new order of the ratings in every epoch. If False, every epoch uses the
        order of the data. Defaults to True.
    init_std : float
        Standard deviation of the normal distribution of the first factors, with mean 0. It must
        not be 0, because the gradients of zero factors are 0. Defaults to 0.01.
    min_rating, max_rating : float, optional
        Limits of the predictions. Training does not use them.
    batch_size : int
        Number of ratings in one step. The last batch of an epoch can be smaller. Defaults to 64.

    Attributes
    ----------
    user_factors : array of shape (n_users_, n_factors)
        Vectors p_u.
    item_factors : array of shape (n_items_, n_factors)
        Vectors q_i.
    n_users_, n_items_ : int
        Numbers of users and items in the fitted model.

    Notes
    -----
    A step is a sum and not a mean, so with the same lr the speed of training hardly depends on
    batch_size. The price is stability. If a user has m ratings in a batch, the step of p_u is up
    to m times longer, and training is stable only for about lr * m * ||q_i||^2 < 2. Large batches
    are faster per epoch, but with many ratings per user or item they need a smaller lr. If the
    factors become infinite or NaN, fit raises ValueError. Use a smaller batch_size or lr then.

    Examples
    --------
    >>> X = [[0, 0], [0, 1], [1, 0], [2, 1]]  # [user, item]
    >>> y = [5.0, 3.0, 4.0, 1.0]
    >>> model = MatrixFactorization(n_factors=2, lr=0.05, n_epochs=100).fit(X, y)
    >>> model.predict([[1, 1]])
    """

    def __init__(
        self,
        n_users: int | None = None,
        n_items: int | None = None,
        n_factors: int = 32,
        lr: float = 0.01,
        reg: float = 0.0,
        n_epochs: int = 30,
        shuffle: bool = True,
        init_std: float = 0.01,
        min_rating: float | None = None,
        max_rating: float | None = None,
        batch_size: int = 64,
    ):
        xp = backend.xp
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = int(n_factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.shuffle = bool(shuffle)
        self.init_std = float(init_std)
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.batch_size = _check_batch_size(batch_size)

        self.user_factors: xp.ndarray | None = None  # (n_users, k)
        self.item_factors: xp.ndarray | None = None  # (n_items, k)
        self.n_users_: int | None = None
        self.n_items_: int | None = None

    def fit(self, X: Tensor, y: Tensor):
        """
        Fit the MF model from new random factors.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, 2)
            Each row: [user_index, item_index], integers from 0. Pass large identifiers as
            integers: a float32 tensor has already rounded those above 2**24.
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Ratings.

        Returns
        -------
        MatrixFactorization
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ, if
            an identifier is negative, fractional or not below n_users or n_items, or if the
            training diverges, so that the factors become NaN or infinity.
        RuntimeError
            If the data are on another device than the active backend.
        """
        users, items, ratings, n_users, n_items = _check_ratings(X, y, self.n_users, self.n_items)
        P = _init_factors(n_users, self.n_factors, self.init_std)  # (n_users, k)
        Q = _init_factors(n_items, self.n_factors, self.init_std)  # (n_items, k)
        lr, reg = self.lr, self.reg

        for u, i, r in _mini_batches(
            users, items, ratings, self.batch_size, self.n_epochs, self.shuffle
        ):
            # Indexing with an array copies the rows, so both updates use the old factors.
            Pu = P[u]  # (b, k)
            Qi = Q[i]  # (b, k)
            err = r - (Pu * Qi).sum(axis=1)  # (b,)

            # dL/dP[u] = -err * q_i + reg * p_u  => update += lr * (err * q_i - reg * p_u)
            # dL/dQ[i] = -err * p_u + reg * q_i  => update += lr * (err * p_u - reg * q_i)
            # A user or item can repeat in the batch, and P[u] += ... would keep only one update.
            row_scatter_add(P, u, lr * (err[:, None] * Qi - reg * Pu))
            row_scatter_add(Q, i, lr * (err[:, None] * Pu - reg * Qi))

        _check_finite_state(self, user_factors=P, item_factors=Q)
        self.user_factors = P
        self.item_factors = Q
        self.n_users_ = n_users
        self.n_items_ = n_items
        return self

    def predict(self, X: Tensor) -> Tensor:
        """
        Predict ratings for given user-item pairs.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, 2)
            Each row: [user_index, item_index].

        Returns
        -------
        Tensor of shape (n_samples,)
            Predictions, limited to min_rating and max_rating if they are given.

        Raises
        ------
        ValueError
            If X has a wrong shape or no rows, or if an identifier is negative, fractional or not
            below the number of users or items in the model.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        _check_fitted(self, self.user_factors)
        users, items, _, _ = _check_pairs(X, self.n_users_, self.n_items_)
        preds = (self.user_factors[users] * self.item_factors[items]).sum(axis=1)  # (n,)
        return Tensor._from_result(
            _clip_ratings(preds, self.min_rating, self.max_rating), dtype=backend.DTYPE
        )
