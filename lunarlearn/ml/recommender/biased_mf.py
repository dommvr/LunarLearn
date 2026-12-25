from __future__ import annotations

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import Estimator, RegressorMixin, _check_finite_state, _check_fitted
from .utils import (
    _check_batch_size, _check_pairs, _check_ratings, _clip_ratings, _init_factors, _mini_batches,
    row_scatter_add,
)
from lunarlearn.core import Tensor



class BiasedMF(Estimator, RegressorMixin):
    """
    Biased Matrix Factorization for explicit feedback.

    Model:
        r_ui ≈ μ + b_u + b_i + <p_u, q_i>

    where:
        - μ is global mean
        - b_u is user bias
        - b_i is item bias
        - p_u, q_i are latent factors as in MatrixFactorization

    μ is the mean of the training ratings and stays fixed. Training minimizes the sum over the
    observed ratings (u, i, r)

        L = Σ [ 0.5 * e^2 + 0.5 * reg_bias * (b_u^2 + b_i^2)
                + 0.5 * reg_factors * (||p_u||^2 + ||q_i||^2) ],
        e = r - μ - b_u - b_i - <p_u, q_i>

    by mini-batch SGD. One step adds the gradients of all ratings in a batch B:

        b_u <- b_u + lr * Σ_{(u, i, r) in B} (e - reg_bias * b_u)
        b_i <- b_i + lr * Σ_{(u, i, r) in B} (e - reg_bias * b_i)
        p_u <- p_u + lr * Σ_{(u, i, r) in B} (e * q_i - reg_factors * p_u)
        q_i <- q_i + lr * Σ_{(u, i, r) in B} (e * p_u - reg_factors * q_i)

    The right sides use the parameters from before the step. The penalty belongs to every rating,
    so a user or item with many ratings is penalized more often.

    Parameters
    ----------
    n_users, n_items : int, optional
        Numbers of users and items. By default fit takes the largest identifier plus 1.
    n_factors : int
        Length k of the latent vectors. Defaults to 32.
    lr : float
        Learning rate. Defaults to 0.01.
    reg_factors : float
        L2 penalty of the factors. Defaults to 0.0.
    reg_bias : float
        L2 penalty of the biases. Defaults to 0.0.
    n_epochs : int
        Number of passes over all ratings. Defaults to 30. The first factors are close to 0, and so
        are their gradients, so the first epochs change little and a few epochs are not enough.
    shuffle : bool
        Whether to draw a new order of the ratings in every epoch. If False, every epoch uses the
        order of the data. Defaults to True.
    init_std : float
        Standard deviation of the normal distribution of the first factors, with mean 0. With 0
        the factors never change, and the model has only the biases. Defaults to 0.01.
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
    user_bias : array of shape (n_users_,)
    item_bias : array of shape (n_items_,)
        Biases b_u and b_i. They start from 0.
    global_mean : float
        Mean μ of the training ratings.
    n_users_, n_items_ : int
        Numbers of users and items in the fitted model.

    Notes
    -----
    A step is a sum and not a mean, so with the same lr the speed of training hardly depends on
    batch_size. The price is stability. If a user has m ratings in a batch, the steps of b_u and
    p_u are up to m times longer, and training is stable only for about lr * m < 2 and
    lr * m * ||q_i||^2 < 2. Large batches are faster per epoch, but with many ratings per user or
    item they need a smaller lr. If the parameters become infinite or NaN, fit raises
    ValueError. Use a smaller batch_size or lr then.

    Examples
    --------
    >>> X = [[0, 0], [0, 1], [1, 0], [2, 1]]  # [user, item]
    >>> y = [5.0, 3.0, 4.0, 1.0]
    >>> model = BiasedMF(n_factors=2, lr=0.05, n_epochs=100, min_rating=1, max_rating=5).fit(X, y)
    >>> model.predict([[1, 1]])
    """

    def __init__(
        self,
        n_users: int | None = None,
        n_items: int | None = None,
        n_factors: int = 32,
        lr: float = 0.01,
        reg_factors: float = 0.0,
        reg_bias: float = 0.0,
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
        self.reg_factors = float(reg_factors)
        self.reg_bias = float(reg_bias)
        self.n_epochs = int(n_epochs)
        self.shuffle = bool(shuffle)
        self.init_std = float(init_std)
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.batch_size = _check_batch_size(batch_size)

        self.user_factors: xp.ndarray | None = None  # (n_users, k)
        self.item_factors: xp.ndarray | None = None  # (n_items, k)
        self.user_bias: xp.ndarray | None = None     # (n_users,)
        self.item_bias: xp.ndarray | None = None     # (n_items,)
        self.global_mean: float | None = None
        self.n_users_: int | None = None
        self.n_items_: int | None = None

    def fit(self, X: Tensor, y: Tensor):
        """
        Fit the biased MF model from new random factors and zero biases.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, 2)
            Each row: [user_index, item_index], integers from 0. Pass large identifiers as
            integers: a float32 tensor has already rounded those above 2**24.
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Ratings.

        Returns
        -------
        BiasedMF
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ, if
            an identifier is negative, fractional or not below n_users or n_items, or if the
            training diverges, so that the parameters become NaN or infinity.
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        users, items, ratings, n_users, n_items = _check_ratings(X, y, self.n_users, self.n_items)
        P = _init_factors(n_users, self.n_factors, self.init_std)  # (n_users, k)
        Q = _init_factors(n_items, self.n_factors, self.init_std)  # (n_items, k)
        bu = xp.zeros((n_users,), dtype=backend.DTYPE)
        bi = xp.zeros((n_items,), dtype=backend.DTYPE)
        mu = float(ratings.mean())
        lr, reg_f, reg_b = self.lr, self.reg_factors, self.reg_bias

        # The mean is fixed, so subtract it once and not in every step.
        for u, i, r in _mini_batches(
            users, items, ratings - mu, self.batch_size, self.n_epochs, self.shuffle
        ):
            # Indexing with an array copies the rows, so all updates use the old parameters.
            Pu = P[u]    # (b, k)
            Qi = Q[i]    # (b, k)
            bui = bu[u]  # (b,)
            bii = bi[i]  # (b,)
            err = r - bui - bii - (Pu * Qi).sum(axis=1)  # (b,)

            # dL/db_u = -err + reg_b * b_u         => update += lr * (err - reg_b * b_u)
            # dL/dP[u] = -err * q_i + reg_f * p_u  => update += lr * (err * q_i - reg_f * p_u)
            # and the same for items. A user or item can repeat in the batch, and P[u] += ...
            # would keep only one update.
            row_scatter_add(bu, u, lr * (err - reg_b * bui))
            row_scatter_add(bi, i, lr * (err - reg_b * bii))
            row_scatter_add(P, u, lr * (err[:, None] * Qi - reg_f * Pu))
            row_scatter_add(Q, i, lr * (err[:, None] * Pu - reg_f * Qi))

        _check_finite_state(
            self, user_factors=P, item_factors=Q, user_bias=bu, item_bias=bi, global_mean=mu
        )
        self.user_factors = P
        self.item_factors = Q
        self.user_bias = bu
        self.item_bias = bi
        self.global_mean = mu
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
        preds = self.global_mean + self.user_bias[users] + self.item_bias[items]  # (n,)
        preds = preds + (self.user_factors[users] * self.item_factors[items]).sum(axis=1)
        return Tensor._from_result(
            _clip_ratings(preds, self.min_rating, self.max_rating), dtype=backend.DTYPE
        )
