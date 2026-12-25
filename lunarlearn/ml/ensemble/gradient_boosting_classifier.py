import math

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops
from lunarlearn.ml.base import ClassifierMixin, Estimator, _check_X_y, _encode_labels
from lunarlearn.ml.ensemble.utils import (
    _check_model_and_X,
    _gradient_boosting_importances,
    _tree_predictions,
)
from lunarlearn.ml.tree import DecisionTreeRegressor


class GradientBoostingClassifier(Estimator, ClassifierMixin):
    """
    Gradient boosting for two classes with logistic loss (Friedman, 2001).

    The labels are encoded as y in {0, 1}. The model F(x) is the logit of class 1, a sum of small
    regression trees, and p(x) = sigmoid(F(x)) is its probability. The loss of a sample is

        L = -[y log(p) + (1 - y) log(1 - p)],    dL/dF = p - y,    d2L/dF2 = p (1 - p).

    Training, with the share s of class 1 in y:

        F_0(x) = log(s / (1 - s))
        for m = 1, ..., M:
            p_i = sigmoid(F_{m-1}(x_i))
            r_i = y_i - p_i                             (the negative gradient)
            fit a regression tree h_m to (X, r)
            in every leaf R: h_m = sum_R r_i / sum_R p_i (1 - p_i)
            F_m(x) = F_{m-1}(x) + learning_rate * h_m(x)

    The tree only groups samples with similar residuals. The best constant step g in a leaf R
    minimizes sum_R L(y_i, F_i + g). There is no closed formula for it, so the leaf gets one step
    of Newton's method from g = 0, which is -L'/L'' = sum_R r_i / sum_R p_i (1 - p_i). The mean
    residual would be a much shorter step, because p (1 - p) is at most 1/4. Nothing is random.

    The code never subtracts p from 1. It uses 1 - sigmoid(F) = sigmoid(-F), which is accurate for
    every F, so both classes are treated alike.

    Parameters
    ----------
    n_estimators : int
        Number of trees M. Defaults to 100.
    learning_rate : float
        Factor of every tree. Smaller values need more trees, but often generalize better.
        Defaults to 0.1.
    max_depth : int | None
        Maximum depth of each tree. None means unlimited. Defaults to 3.
    min_samples_split : int
        Minimum number of samples required to split an internal node. Defaults to 2.
    min_samples_leaf : int
        Minimum number of samples required to be at a leaf node. Defaults to 1.
    eps : float
        predict_proba keeps probabilities in [eps, 1 - eps]. Defaults to 1e-12.

    Attributes
    ----------
    init_ : float
        First logit F_0.
    estimators_ : list of DecisionTreeRegressor
        The trees. Their leaves hold the Newton steps.
    feature_importances_ : array of shape (n_features,)
        Decrease of the variance of the residuals by the splits of every feature, averaged
        over the trees and divided by its sum. Later trees explain smaller residuals and count
        less. The sum is 1, or 0 if no tree has a useful split.
    classes_ : array of shape (2,)
        Sorted distinct labels. classes_[1] is the class y = 1 in the formulas.
    n_classes_ : int

    Examples
    --------
    >>> model = GradientBoostingClassifier(n_estimators=200).fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        eps: float = 1e-12,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.eps = eps

        self.init_: float | None = None
        self.estimators_: list[DecisionTreeRegressor] | None = None
        self.feature_importances_ = None  # xp.ndarray shape (d,)
        self.classes_ = None  # xp.ndarray shape (2,)
        self.n_classes_ = None

    def _set_newton_steps(self, tree, X, residual, curvature):
        """
        Replace the leaf values of a fitted tree by Newton steps.

        Parameters
        ----------
        tree : DecisionTreeRegressor
        X : array of shape (n, d)
        residual : array of shape (n,)
            Negative first derivatives of the loss, y - p.
        curvature : array of shape (n,)
            Second derivatives of the loss, p (1 - p).

        Returns
        -------
        array of shape (n,)
            The new prediction of the tree for every row of X.
        """
        xp = backend.xp
        n_nodes = len(tree._nodes)
        leaves = tree._leaf_numbers(X)  # (n,)
        # bincount with weights adds the values of all samples with the same leaf number.
        gradient = xp.bincount(leaves, weights=residual, minlength=n_nodes)
        curvature = xp.bincount(leaves, weights=curvature, minlength=n_nodes)
        # If every p in a leaf has been rounded to 0 or 1, both sums can be 0. The loss is then
        # flat, so the step is 0 as in scikit-learn. The sums are in float64.
        is_flat = curvature < 1e-150
        steps = xp.where(is_flat, 0, gradient) / xp.where(is_flat, 1, curvature)
        steps = steps.astype(backend.DTYPE)
        for node, step in zip(tree._nodes, steps.tolist(), strict=True):
            if node.is_leaf:
                node.value = step
        return steps[leaves]

    def fit(self, X: Tensor, y: Tensor):
        """
        Build the trees one after another. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels of exactly two classes, also negative or with gaps.

        Returns
        -------
        GradientBoostingClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, if there are not exactly two classes, or if
            n_estimators <= 0.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y)
        if len(classes) != 2:
            raise ValueError(
                "GradientBoostingClassifier supports only binary classification, "
                f"got {len(classes)} classes."
            )

        xp = backend.xp
        y = codes.astype(backend.DTYPE)  # 0 or 1
        share = float(y.mean())  # both classes occur, so 0 < share < 1
        init = math.log(share / (1 - share))
        F = xp.full_like(y, init)  # logits of the training samples

        estimators = []
        for _ in range(self.n_estimators):
            # Near p = 1 neighboring float32 numbers differ by 6e-8, so for F = 10 the difference
            # 1 - p = 4.5e-5 keeps only about three digits, and from F = 17 on it is 0. Small
            # numbers have no such problem, so compute q = 1 - p as sigmoid(-F).
            p, q = ops.sigmoid(F).data, ops.sigmoid(-F).data
            residual = xp.where(codes == 1, q, -p)  # y - p
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X, residual)
            F += self.learning_rate * self._set_newton_steps(tree, X, residual, p * q)
            estimators.append(tree)

        self.init_ = init
        self.estimators_ = estimators
        self.feature_importances_ = _gradient_boosting_importances(estimators)
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return self

    def _decision_function(self, X):
        """Return the logits F(x) = init_ + learning_rate * sum_m h_m(x) as an array (n,)."""
        X = _check_model_and_X(self, X)
        F = backend.xp.full(len(X), self.init_, dtype=backend.DTYPE)
        for step in _tree_predictions(self.estimators_, X):
            F += self.learning_rate * step
        return F

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the class probabilities 1 - p(x) = sigmoid(-F(x)) and p(x) = sigmoid(F(x)).

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        Tensor of shape (n_samples, 2)
            Column k belongs to classes_[k].

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X or the model is on another device than the active
            backend.
        """
        xp = backend.xp
        F = self._decision_function(X)
        # sigmoid(-F) keeps the digits that 1 - p would lose, see fit.
        probabilities = xp.stack([ops.sigmoid(-F).data, ops.sigmoid(F).data], axis=1)
        return Tensor._from_result(xp.clip(probabilities, self.eps, 1 - self.eps))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the class with the higher probability, the lower one in a tie.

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
