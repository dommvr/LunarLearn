import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_fitted, _check_X, _check_X_y, _encode_labels,
)
from lunarlearn.ml.naive_bayes.utils import _class_members, _posterior, _smoothing
from lunarlearn.core import Tensor



class BernoulliNB(Estimator, ClassifierMixin):
    """
    Bernoulli Naive Bayes classifier for binary features.

    With p_kj, the probability that feature j is 1 in class k, and independent features,

        log P(x | k) = sum_j [x_j log(p_kj) + (1 - x_j) log(1 - p_kj)],
        P(k | x) = P(k) P(x | k) / sum_c P(c) P(x | c).

    For the n_k samples of class k, of which N_kj have the feature, Laplace smoothing gives

        p_kj = (N_kj + alpha) / (n_k + 2 alpha),
        1 - p_kj = (n_k - N_kj + alpha) / (n_k + 2 alpha),

    as if every class had alpha more samples with the feature and alpha more without it.

    Parameters
    ----------
    alpha : float
        Smoothing, at least 0. Values below 1e-10 are replaced by 1e-10, so that no probability is
        0. Defaults to 1.0.
    binarize : float | None
        Features above this threshold become 1 and the other ones 0. None uses the features as
        they are, and then all of them must be in [0, 1]. A fraction counts as a part of a 1.
        Defaults to 0.0.
    eps : float
        Added to the share of every class before its logarithm. Defaults to 1e-9.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    class_log_prior_ : array of shape (n_classes,)
        log P(k), where P(k) is the share of the class in y.
    feature_log_prob_ : array of shape (n_classes, n_features)
        log(p_kj).
    feature_log_neg_prob_ : array of shape (n_classes, n_features)
        log(1 - p_kj).

    Notes
    -----
    With binarize=None fit and both predictions check the range of the features. Outside [0, 1]
    n_k - N_kj can be negative, and its logarithm is NaN. On the GPU this is a second wait for a
    value, after the check for NaN and infinity. With a threshold there is no such check.

    Examples
    --------
    >>> model = BernoulliNB().fit(word_counts, y)  # a word occurs or not
    >>> model.predict(new_word_counts)
    """

    def __init__(self, alpha: float = 1.0, binarize: float | None = 0.0, eps: float = 1e-9):
        self.alpha = alpha
        self.binarize = binarize
        self.eps = eps

        self.classes_ = None                 # xp.ndarray, (C,)
        self.class_log_prior_ = None         # xp.ndarray, (C,)
        self.feature_log_prob_ = None        # xp.ndarray, (C, F)
        self.feature_log_neg_prob_ = None    # xp.ndarray, (C, F)

    def _binarize_X(self, X_arr):
        """Return features 0 and 1, or with binarize=None check that they are in [0, 1]."""
        if self.binarize is not None:
            return (X_arr > self.binarize).astype(backend.DTYPE)
        if ((X_arr < 0) | (X_arr > 1)).any():  # one read from the GPU
            raise ValueError(
                "With binarize=None all features must be in [0, 1], got values from "
                f"{float(X_arr.min()):.6g} to {float(X_arr.max()):.6g}. "
                "Set the threshold binarize or scale the features."
            )
        return X_arr

    def _joint_log_likelihood(self, X: Tensor):
        """Check X and return log P(x, k) = log P(k) + log P(x | k), shape (n, n_classes)."""
        _check_fitted(self, self.feature_log_prob_)
        X_arr = self._binarize_X(_check_X(X, self.feature_log_prob_.shape[1]))

        # X: (N, F)
        # p: (C, F)
        # jll_n,c = sum_j [ x_nj * log(p_cj) + (1 - x_nj) * log(1-p_cj) ] + log P(y=c)
        X_exp = X_arr[:, None, :]                          # (N, 1, F)
        flp = self.feature_log_prob_[None, :, :]           # (1, C, F)
        flnp = self.feature_log_neg_prob_[None, :, :]      # (1, C, F)

        jll = (X_exp * flp + (1.0 - X_exp) * flnp).sum(axis=2)  # (N, C)
        return jll + self.class_log_prior_                      # (N, C)

    def fit(self, X: Tensor, y: Tensor):
        """
        Count the features of every class.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is enough.

        Returns
        -------
        BernoulliNB
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, if alpha < 0, or if binarize=None and a feature is
            outside [0, 1].
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        alpha = _smoothing(self.alpha)
        X, y = _check_X_y(X, y, labels=True)
        X = self._binarize_X(X)
        classes, codes = _encode_labels(y)
        Y, counts = _class_members(codes, len(classes))

        n_c = counts[:, None]  # (C, 1)
        ones = Y.T @ X         # (C, F), samples of the class with the feature
        zeros = n_c - ones     # (C, F), samples of the class without it
        # Count the zeros instead of computing 1 - p. If a whole class has the feature, 1 - p can
        # be near 1e-9 or smaller. In float32 1 - 1e-9 is rounded to 1, so the difference would
        # be 0 with the logarithm -inf. For a larger 1 - p it would lose digits.
        self.feature_log_prob_ = xp.log((ones + alpha) / (n_c + 2 * alpha))
        self.feature_log_neg_prob_ = xp.log((zeros + alpha) / (n_c + 2 * alpha))
        self.class_log_prior_ = xp.log(counts / len(X) + self.eps)
        self.classes_ = classes
        return self

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the probabilities P(k | x).

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, n_classes)
            Column k belongs to classes_[k].

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity, or if
            binarize=None and a feature is outside [0, 1].
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        return _posterior(self._joint_log_likelihood(X))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the most probable class of every sample, the lowest one in a tie.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples,)
            Labels in the dtype of classes_.

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity, or if
            binarize=None and a feature is outside [0, 1].
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        codes = self._joint_log_likelihood(X).argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
