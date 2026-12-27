import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_finite_state, _check_fitted, _check_X, _check_X_y,
    _column_mean, _encode_labels,
)
from lunarlearn.ml.naive_bayes.utils import _class_members, _posterior
from lunarlearn.core import Tensor



class GaussianNB(Estimator, ClassifierMixin):
    """
    Gaussian Naive Bayes classifier.

    Naive Bayes assumes that the features of a class are independent, so with Bayes' theorem

        P(k | x) = P(k) prod_j P(x_j | k) / sum_c P(c) prod_j P(x_j | c).

    Here every feature of a class has a normal distribution:

        log P(x_j | k) = -1/2 [log(2 pi var_kj) + (x_j - theta_kj)^2 / var_kj].

    Parameters
    ----------
    eps : float
        Smoothing, called var_smoothing in scikit-learn. eps times the largest variance of a
        feature over all samples is added to every var_kj, so that a feature that is constant in
        a class does not cause a division by 0. It does not depend on the unit of the data and
        changes nothing else. Defaults to 1e-9.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    class_prior_ : array of shape (n_classes,)
        P(k), the share of the class in y.
    theta_ : array of shape (n_classes, n_features)
        Means of the features in every class.
    var_ : array of shape (n_classes, n_features)
        Variances sum_i (x_ij - theta_kj)^2 / n_k plus the smoothing.

    Notes
    -----
    A prediction needs an array of n_samples * n_classes * n_features numbers. Pass many samples
    in parts if it does not fit in memory.

    The means are rounded to the backend dtype. In float32 this changes the probabilities by about
    1e-3 if the mean of a feature is 1e4 times larger than its standard deviation, and by more for
    larger ratios. Subtract such an offset, e.g. with StandardScaler, or use float64.

    If no feature varies at all, or if eps = 0 and a feature is constant in a class, a variance is
    0 and the probabilities are NaN, as in scikit-learn.

    Examples
    --------
    >>> model = GaussianNB().fit(X_train, y_train)
    >>> model.predict_proba(X_test)
    """

    def __init__(self, eps: float = 1e-9):
        self.eps = eps
        self.classes_ = None          # xp.ndarray, shape (n_classes,)
        self.class_prior_ = None      # xp.ndarray, shape (n_classes,)
        self.theta_ = None            # xp.ndarray, shape (n_classes, n_features)
        self.var_ = None              # xp.ndarray, shape (n_classes, n_features)

    def _joint_log_likelihood(self, X: Tensor):
        """Check X and return log P(k) + sum_j log P(x_j | k), shape (n, n_classes)."""
        xp = backend.xp
        _check_fitted(self, self.theta_)
        theta, var = self.theta_, self.var_  # (K, d)
        X = _check_X(X, theta.shape[1])

        # The part without x is the same for all samples. fit never gives an empty class, so
        # P(k) > 0.
        constant = xp.log(self.class_prior_) - 0.5 * xp.log(2.0 * math.pi * var).sum(axis=1)
        # Subtract before squaring. x^2 - 2 x theta + theta^2 would lose the digits of numbers
        # far from 0.
        diff = X[:, None, :] - theta  # (n, K, d)
        return constant - 0.5 * (diff ** 2 / var).sum(axis=2)

    def fit(self, X: Tensor, y: Tensor):
        """
        Compute the means and variances of every class.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is enough.

        Returns
        -------
        GaussianNB
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, or if a mean or variance comes out as NaN or infinity. A
            variance of 0 is not an error, see the notes of the class.
        RuntimeError
            If the data are on another device than the active backend.
        """
        X, y = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y)
        Y, counts = _class_members(codes, len(classes))
        n_k = counts[:, None]  # (K, 1)

        # mean(x^2) - mean(x)^2 is also the variance, but for x near 1000 it subtracts numbers
        # near 1e6, where neighboring float32 numbers differ by 0.06. Small variances would be
        # noise or even negative. So subtract the means first and square after that.
        mean = _column_mean(X)  # (d,)
        centered = X - mean
        shift = Y.T @ centered / n_k  # (K, d), class means of the centered data
        # The sum of n_k equal numbers divided by n_k can differ from the number by a rounding
        # step. A feature that is constant in a class would then have a variance above 0. The
        # mean of the small remainders corrects the class means, as in _column_mean.
        shift += Y.T @ (centered - shift[codes]) / n_k
        var = Y.T @ (centered - shift[codes]) ** 2 / n_k  # (K, d)

        # The variance of a feature over all samples is the mean variance inside the classes plus
        # the variance of the class means (law of total variance). No other pass over X is needed.
        prior = counts / len(X)
        total_var = prior @ (var + shift ** 2)  # (d,)

        theta = mean + shift
        var += self.eps * total_var.max()
        _check_finite_state(self, theta_=theta, var_=var)

        self.theta_ = theta
        self.var_ = var
        self.class_prior_ = prior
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
            If X has another number of features than in fit, no samples, or NaN or infinity.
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
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        codes = self._joint_log_likelihood(X).argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
