import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_finite_state, _check_fitted, _check_X, _check_X_y,
    _encode_labels,
)
from lunarlearn.ml.naive_bayes.utils import _class_members, _posterior, _smoothing
from lunarlearn.core import Tensor



class MultinomialNB(Estimator, ClassifierMixin):
    """
    Multinomial Naive Bayes classifier for counts, e.g. of words in documents.

    With p_kj, the probability that one word of a document of class k is word j,

        log P(x | k) = sum_j x_j log(p_kj) + (a term without k),
        P(k | x) = P(k) P(x | k) / sum_c P(c) P(x | c).

    For N_kj, the sum of feature j over the samples of class k, Laplace smoothing gives

        p_kj = (N_kj + alpha) / sum_l (N_kl + alpha).

    Parameters
    ----------
    alpha : float
        Smoothing, at least 0. Values below 1e-10 are replaced by 1e-10, so that no probability is
        0. Defaults to 1.0.
    eps : float
        Added to the share of every class before its logarithm. Defaults to 1e-12.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    class_log_prior_ : array of shape (n_classes,)
        log P(k), where P(k) is the share of the class in y.
    feature_log_prob_ : array of shape (n_classes, n_features)
        log(p_kj).

    Examples
    --------
    >>> model = MultinomialNB(alpha=0.1).fit(word_counts, y)
    >>> model.predict(new_word_counts)
    """

    def __init__(self, alpha: float = 1.0, eps: float = 1e-12):
        self.alpha = alpha
        self.eps = eps
        self.classes_ = None              # xp.ndarray, (C,)
        self.class_log_prior_ = None      # xp.ndarray, (C,)
        self.feature_log_prob_ = None     # xp.ndarray, (C, F)

    @staticmethod
    def _check_counts(X_arr):
        """Raise ValueError for negative features. Their sum could be negative and its log NaN."""
        # On the GPU this is a second wait for a value, after the check for NaN and infinity in
        # ml/base.py. Only this class needs it, so the shared check stays simple.
        if (X_arr < 0).any():
            raise ValueError(
                "MultinomialNB needs counts, but X has negative values, the smallest one is "
                f"{float(X_arr.min()):.6g}. Use GaussianNB for features with a sign."
            )

    def _joint_log_likelihood(self, X: Tensor):
        """Check X and return log P(k) + sum_j x_j log(p_kj), shape (n, n_classes)."""
        _check_fitted(self, self.feature_log_prob_)
        X_arr = _check_X(X, self.feature_log_prob_.shape[1])  # (N, F)
        self._check_counts(X_arr)
        return X_arr @ self.feature_log_prob_.T + self.class_log_prior_  # (N, C)

    def fit(self, X: Tensor, y: Tensor):
        """
        Add up the features of every class.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
            Counts. Fractions, e.g. tf-idf, are allowed, but negative numbers are not.
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is enough.

        Returns
        -------
        MultinomialNB
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, if a feature is negative, if alpha < 0, or if the sums of
            the features are too large, so that a log probability is NaN or infinity.
        RuntimeError
            If the data are on another device than the active backend.
        """
        xp = backend.xp
        alpha = _smoothing(self.alpha)
        X, y = _check_X_y(X, y, labels=True)
        self._check_counts(X)
        classes, codes = _encode_labels(y)
        Y, counts = _class_members(codes, len(classes))

        smoothed = Y.T @ X + alpha  # (C, F), all entries > 0
        # log(a / b) = log(a) - log(b), but a / b can be too small for the dtype: without smoothing
        # an absent feature gives 1e-10 / 1e30, which is 0 in float32, although its log is -92.
        log_prob = xp.log(smoothed) - xp.log(smoothed.sum(axis=1, keepdims=True))
        _check_finite_state(self, feature_log_prob_=log_prob)

        self.feature_log_prob_ = log_prob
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
            If X has another number of features than in fit, no samples, or NaN or infinity, or if a
            feature is negative.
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
            If X has another number of features than in fit, no samples, or NaN or infinity, or if a
            feature is negative.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        codes = self._joint_log_likelihood(X).argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
