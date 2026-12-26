import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import ClassifierMixin, Estimator, _check_X_y, _encode_labels
from lunarlearn.ml.ensemble.utils import (
    _check_model_and_X,
    _tree_predictions,
    _weighted_importances,
)
from lunarlearn.ml.tree import DecisionTreeClassifier


class AdaBoostClassifier(Estimator, ClassifierMixin):
    """
    AdaBoost for K classes, the algorithm SAMME (Zhu et al., 2009).

    Every tree is fitted to weighted samples. Samples that a tree gets wrong become more
    important for the next one:

        w_i = 1/n
        for m = 1, ..., M:
            fit the tree h_m to (X, y) with the sample weights w
            e_m = sum_i w_i [h_m(x_i) != y_i] / sum_i w_i
            alpha_m = learning_rate * (log((1 - e_m) / e_m) + log(K - 1))
            w_i = w_i * exp(alpha_m [h_m(x_i) != y_i]), then divide w by its sum

    The prediction is the class with the largest vote: argmax_k sum_m alpha_m [h_m(x) = k].

    A random guess has the error 1 - 1/K, and exactly there log((1 - e) / e) + log(K - 1) = 0. So
    a tree has to be better than a guess, but its error may be above 1/2 if K > 2. Without the
    term log(K - 1) such a tree would get a negative weight. Training ends early

    - before a tree with e_m >= 1 - 1/K, which is not added, and
    - after a tree with e_m = 0. Its weight would be infinite, so it is set to 1.

    The trees use the weights directly, so nothing is random.

    Parameters
    ----------
    n_estimators : int
        Maximum number of trees M. Defaults to 50.
    learning_rate : float
        Factor of the tree weights alpha. Smaller values change the sample weights less, so more
        trees are needed. Defaults to 1.0.
    max_depth : int
        Maximum depth of each tree. Defaults to 1, trees with a single split (stumps).
    eps : float
        Smallest error used in the formula of alpha, so that its logarithm is limited. Training
        also ends before a tree whose error is less than eps below 1 - 1/K. This margin is at
        least the rounding error of the backend dtype. Defaults to 1e-12.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The trees, at most n_estimators. Their classes are the codes 0, ..., n_classes - 1, i.e.
        positions in classes_.
    estimator_weights_ : array of shape (len(estimators_),)
        The weights alpha.
    estimator_errors_ : array of shape (len(estimators_),)
        The weighted errors e.
    feature_importances_ : array of shape (n_features,)
        Mean of the importances of the trees, weighted by estimator_weights_. The sum is 1 if
        every tree has a useful split.
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    n_classes_ : int

    Examples
    --------
    >>> model = AdaBoostClassifier(n_estimators=100).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        max_depth: int = 1,
        eps: float = 1e-12,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.eps = eps

        self.classes_ = None  # xp.ndarray shape (C,)
        self.n_classes_ = None
        self.estimators_: list[DecisionTreeClassifier] | None = None
        self.estimator_weights_ = None  # xp.ndarray shape (M,)
        self.estimator_errors_ = None  # xp.ndarray shape (M,)
        self.feature_importances_ = None  # xp.ndarray shape (d,)

    def fit(self, X: Tensor, y: Tensor):
        """
        Build the trees one after another. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels of at least two classes, also negative or with gaps.

        Returns
        -------
        AdaBoostClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, if there is only one class, if n_estimators <= 0, or if
            already the first tree is not better than a random guess.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError(f"AdaBoostClassifier requires at least two classes, got {n_classes}.")

        xp = backend.xp
        # Only the ratios of the weights matter. Ones are exact, while 1/n would be rounded.
        w = xp.ones(len(X), dtype=backend.DTYPE)
        # The weights are rounded, so a tree that is exactly as good as a guess can get an error
        # slightly below 1 - 1/K. In float32 this noise is near 1e-7, far above the default eps.
        margin = max(self.eps, 4 * float(xp.finfo(backend.DTYPE).eps))
        estimators, tree_weights, errors = [], [], []
        for _ in range(self.n_estimators):
            tree = DecisionTreeClassifier(max_depth=self.max_depth)
            tree.fit(X, codes, sample_weight=w)
            is_wrong = tree.predict(X).data != codes  # (n,)
            sums = xp.stack([(w * is_wrong).sum(dtype=xp.float64), w.sum(dtype=xp.float64)])
            wrong, total = sums.tolist()  # one read from the GPU
            error = wrong / total

            if error >= 1 - 1 / n_classes - margin:
                break
            estimators.append(tree)
            errors.append(error)
            if error == 0:
                tree_weights.append(1.0)
                break
            odds = (1 - error) / max(error, self.eps)
            alpha = self.learning_rate * (math.log(odds) + math.log(n_classes - 1))
            tree_weights.append(alpha)

            # Dividing the weights of the correct samples by exp(alpha) gives the same ratios as
            # multiplying the wrong ones, but it cannot overflow.
            w = xp.where(is_wrong, w, w * math.exp(-alpha))
            w /= w.sum()

        if not estimators:
            raise ValueError(
                f"The first tree has the weighted error {error:.3g}, which is not better than a "
                f"random guess, 1 - 1/{n_classes}, so there is nothing to boost. Use a larger "
                "max_depth or features that separate the classes."
            )

        self.classes_ = classes
        self.n_classes_ = n_classes
        self.estimators_ = estimators
        self.estimator_weights_ = xp.asarray(tree_weights, dtype=backend.DTYPE)
        self.estimator_errors_ = xp.asarray(errors, dtype=backend.DTYPE)
        self.feature_importances_ = _weighted_importances(estimators, tree_weights)
        return self

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return class probabilities, the softmax of the votes.

        With the vote v_k(x) = sum_m alpha_m [h_m(x) = k], the sum of the weights of the trees
        that choose class k,

            P(k | x) = exp(v_k(x)) / sum_j exp(v_j(x)).

        This follows from Zhu et al. (2009): SAMME minimizes the exponential loss of the scores
        f_k = (K - 1) v_k (up to a constant), and at the minimum P(k | x) is proportional to
        exp(f_k / (K - 1)). scikit-learn first divides the votes by the sum of all alpha_m, so
        its probabilities are closer to equal. The predicted classes are the same.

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
        X = _check_model_and_X(self, X)
        xp = backend.xp
        rows = xp.arange(len(X))
        votes = xp.zeros((len(X), self.n_classes_), dtype=backend.DTYPE)
        all_shares = _tree_predictions(self.estimators_, X)
        for alpha, shares in zip(self.estimator_weights_.tolist(), all_shares, strict=True):
            votes[rows, shares.argmax(axis=1)] += alpha
        # Subtracting the maximum does not change the softmax and keeps exp finite.
        exp_votes = xp.exp(votes - votes.max(axis=1, keepdims=True))
        return Tensor._from_result(exp_votes / exp_votes.sum(axis=1, keepdims=True))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the class with the largest vote, the lowest one in a tie.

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
        codes = self.predict_proba(X).data.argmax(axis=1)
        return Tensor._from_result(self.classes_[codes])
