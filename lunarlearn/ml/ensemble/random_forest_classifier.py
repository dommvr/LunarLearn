import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.ml.base import ClassifierMixin, Estimator, _check_X_y, _encode_labels
from lunarlearn.ml.ensemble.utils import (
    _bootstrap_counts,
    _check_model_and_X,
    _forest_importances,
    _tree_predictions,
)
from lunarlearn.ml.tree import DecisionTreeClassifier


class RandomForestClassifier(Estimator, ClassifierMixin):
    """
    Random forest: the average of decision trees that differ by chance.

    A deep tree has a small bias, but it changes a lot with the training data. The average of M
    trees with the variance s^2 and the correlation rho has the variance

        rho s^2 + (1 - rho) s^2 / M,

    so many different trees give a more stable model than one tree. Two random choices make the
    trees different:

    - Bootstrap: every tree gets n samples drawn with replacement from the n training samples.
      On average 1 - (1 - 1/n)^n, about 63%, of the samples appear in such a draw.
    - Every split compares only max_features random features.

    The probability of class k is the mean over the trees, and the prediction is the class with
    the highest probability:

        P(k | x) = 1/M sum_m p_m(k | x),    y(x) = argmax_k P(k | x).

    The numbers of draws are passed to a tree as sample_weight, together with all rows of X. So
    min_samples_split and min_samples_leaf count different samples, not their repetitions, and
    every tree knows all classes, also one that is missing in its draw.

    Parameters
    ----------
    n_estimators : int
        Number of trees M. Defaults to 100.
    max_depth : int | None
        Maximum depth of each tree. None, the default, means unlimited.
    min_samples_split : int
        Minimum number of different samples required to split an internal node. Defaults to 2.
    min_samples_leaf : int
        Minimum number of different samples required to be at a leaf node. Defaults to 1.
    max_features : int | float | str | None
        Number of random features that compete in every split: an integer, a fraction in (0, 1]
        of all features, "sqrt" (the default) or "log2". None uses all features.
    bootstrap : bool
        Whether every tree gets a bootstrap sample. If False, every tree gets all samples once.
        Defaults to True.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The trees. Their classes are the codes 0, ..., n_classes - 1, i.e. positions in classes_.
    feature_importances_ : array of shape (n_features,)
        Mean of the importances of the trees that have a split, divided by its sum, so the
        sum is 1. All values are 0 if no tree has a useful split.
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    n_classes_ : int

    Notes
    -----
    set_seed makes the model reproducible. The bootstrap samples come from the generator of the
    active device, so the same seed gives other trees on the CPU than on the GPU.

    Examples
    --------
    >>> forest = RandomForestClassifier(n_estimators=50).fit(X_train, y_train)
    >>> forest.score(X_test, y_test)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap

        self.estimators_: list[DecisionTreeClassifier] | None = None
        self.feature_importances_ = None  # xp.ndarray shape (d,)
        self.classes_ = None  # xp.ndarray shape (C,)
        self.n_classes_ = None

    def fit(self, X: Tensor, y: Tensor):
        """
        Build the trees. A second call starts from the beginning.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps. One class is allowed.

        Returns
        -------
        RandomForestClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if labels are fractional, or if n_estimators or max_features is wrong.
        RuntimeError
            If the data are on another device than the active backend.
        """
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}.")
        X, y = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y)

        estimators = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
            )
            counts = _bootstrap_counts(len(X)) if self.bootstrap else None
            estimators.append(tree.fit(X, codes, sample_weight=counts))

        self.estimators_ = estimators
        self.feature_importances_ = _forest_importances(estimators)
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return self

    def predict_proba(self, X: Tensor) -> Tensor:
        """
        Return the class probabilities, averaged over the trees.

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
        total = backend.xp.zeros((len(X), self.n_classes_), dtype=backend.DTYPE)
        for shares in _tree_predictions(self.estimators_, X):
            total += shares
        return Tensor._from_result(total / len(self.estimators_))

    def predict(self, X: Tensor) -> Tensor:
        """
        Return the class with the highest probability, the lowest one in a tie.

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
