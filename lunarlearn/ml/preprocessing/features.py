import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    Estimator, TransformMixin, _check_column, _check_fitted, _check_X, _encode_labels,
    _find_categories, _whole_numbers,
)
from lunarlearn.core import Tensor
import itertools



class PolynomialFeatures(Estimator, TransformMixin):
    """
    Generate polynomial and interaction features.

    Given input X of shape (n_samples, n_features), generates features:

        [1, x1, x2, ..., x_d, x1^2, x1 x2, ..., x_d^degree]

    depending on parameters.

    Parameters
    ----------
    degree : int
        Maximum degree of polynomial features, at least 1. Defaults to 2.
    include_bias : bool
        If True (default), include a bias (all-ones) column as first feature.
    interaction_only : bool
        If True, only interaction features (no powers > 1 of a single feature).
        That is, exponents are 0 or 1, and sum(exponents) <= degree. Defaults to False.

    Attributes
    ----------
    n_input_features_ : int
        Number of features d seen in fit.
    n_output_features_ : int
        Number of generated features.
    powers_ : list of tuples (e_1, ..., e_d)
        Exponents of every output feature, which is x_1^e_1 * ... * x_d^e_d.

    Raises
    ------
    ValueError
        If degree is below 1 or fractional.
    """

    def __init__(
        self,
        degree: int = 2,
        include_bias: bool = True,
        interaction_only: bool = False,
    ):
        # int() alone would silently turn 2.7 into 2.
        if degree < 1 or degree % 1 != 0:
            raise ValueError(f"degree must be a whole number >= 1, got {degree}.")

        self.degree = int(degree)
        self.include_bias = bool(include_bias)
        self.interaction_only = bool(interaction_only)

        self.n_input_features_: int | None = None
        self.n_output_features_: int | None = None
        # list of tuples of exponents per output feature, length n_output_features_
        self.powers_: list[tuple[int, ...]] | None = None

    def _generate_powers(self, n_features: int):
        """
        Generate exponent tuples for each output feature.

        Returns
        -------
        powers : list of tuples (e_1, ..., e_d)
        """
        powers: list[tuple[int, ...]] = []

        # bias term
        if self.include_bias:
            powers.append((0,) * n_features)

        if self.interaction_only:
            # combinations of features with exponent 0 or 1
            # degree is max number of features interacting
            for deg in range(1, self.degree + 1):
                for comb in itertools.combinations(range(n_features), deg):
                    exp = [0] * n_features
                    for idx in comb:
                        exp[idx] = 1
                    powers.append(tuple(exp))
        else:
            # full polynomial up to given degree
            # use combinations with replacement over features to build monomials
            for deg in range(1, self.degree + 1):
                # each monomial is represented by a multiset of feature indices
                for comb in itertools.combinations_with_replacement(range(n_features), deg):
                    exp = [0] * n_features
                    for idx in comb:
                        exp[idx] += 1
                    powers.append(tuple(exp))

        return powers

    def fit(self, X: Tensor):
        """
        Generate the exponents for the number of features in X.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)

        Returns
        -------
        PolynomialFeatures
            The fitted transformer.

        Raises
        ------
        ValueError
            If X is empty, has a wrong shape, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        with backend.no_grad():
            _, n_features = _check_X(X).shape

            self.n_input_features_ = n_features
            self.powers_ = self._generate_powers(n_features)
            self.n_output_features_ = len(self.powers_)

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Compute the polynomial features.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features)

        Returns
        -------
        Tensor of shape (n_samples, n_output_features_)

        Raises
        ------
        ValueError
            If X has another number of features than in fit, no samples, or NaN or infinity.
        RuntimeError
            If called before fit, or if X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            _check_fitted(self, self.powers_)
            X_arr = _check_X(X, self.n_input_features_)
            n_samples, n_features = X_arr.shape

            n_out = self.n_output_features_
            out = xp.empty((n_samples, n_out), dtype=backend.DTYPE)

            # For each output feature, compute product over input features
            for j, exp in enumerate(self.powers_):
                exp_arr = xp.asarray(exp, dtype=backend.DTYPE)  # (d,)
                # For speed, handle some special cases:
                if xp.all(exp_arr == 0):
                    out[:, j] = 1.0
                else:
                    # X_arr ** exp, but exp is per-feature
                    # X_pow: (n, d)
                    X_pow = xp.ones_like(X_arr)
                    # only compute where exponent > 0
                    for k in range(n_features):
                        e = exp[k]
                        if e == 0:
                            continue
                        elif e == 1:
                            X_pow[:, k] = X_arr[:, k]
                        else:
                            X_pow[:, k] = X_arr[:, k] ** e
                    out[:, j] = X_pow.prod(axis=1)

            return Tensor(out, dtype=backend.DTYPE)


class LabelEncoder(Estimator, TransformMixin):
    """
    Encode target labels (or a single categorical feature) as integers 0..n_classes-1.

    Labels are whole numbers, also negative or with gaps. The code of a label is its
    position among the sorted classes.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels in the dtype of the labels. Whole floats become int64.

    Examples
    --------
    >>> encoder = LabelEncoder()
    >>> encoder.fit_transform([5, -3, 5, 9]).numpy()
    array([1, 0, 1, 2])
    >>> encoder.inverse_transform([2, 0]).numpy()
    array([ 9, -3])
    """

    def __init__(self):
        xp = backend.xp
        self.classes_: xp.ndarray | None = None

    def fit(self, y: Tensor):
        """
        Find the classes.

        Parameters
        ----------
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        LabelEncoder
            The fitted encoder.

        Raises
        ------
        ValueError
            If y is empty, has several columns, fractional labels, or NaN or infinity.
        RuntimeError
            If y is on another device than the active backend.
        """
        with backend.no_grad():
            self.classes_, _ = _encode_labels(_check_column(y))

        return self

    def transform(self, y: Tensor) -> Tensor:
        """
        Encode labels.

        Parameters
        ----------
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        Tensor of shape (n_samples,), int64
            Codes in 0..n_classes-1.

        Raises
        ------
        ValueError
            If y has a label that fit has not seen, or for the same reasons as in fit.
        RuntimeError
            If called before fit, or if y is on another device than the active backend.
        """
        with backend.no_grad():
            _check_fitted(self, self.classes_)
            _, codes = _encode_labels(_check_column(y), self.classes_)
            return Tensor(codes, dtype=codes.dtype)

    def inverse_transform(self, y_enc: Tensor) -> Tensor:
        """
        Restore labels from their codes.

        Parameters
        ----------
        y_enc : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole numbers in 0..n_classes-1.

        Returns
        -------
        Tensor of shape (n_samples,)
            Labels in the dtype of classes_.

        Raises
        ------
        ValueError
            If a code is fractional or out of range, or if y_enc is empty.
        RuntimeError
            If called before fit, or if y_enc is on another device than the active backend.
        """
        with backend.no_grad():
            _check_fitted(self, self.classes_)
            codes = _whole_numbers(_check_column(y_enc, "y_enc"), "Encoded labels")
            codes = codes.astype("int64", copy=False)
            n_classes = len(self.classes_)
            outside = (codes < 0) | (codes >= n_classes)
            if outside.any():
                raise ValueError(
                    f"Encoded labels must be in the range [0, {n_classes - 1}], "
                    f"got {codes[outside][0].item()}."
                )

            return Tensor(self.classes_[codes], dtype=self.classes_.dtype)


class OneHotEncoder(Estimator, TransformMixin):
    """
    Simple one-hot encoder for a single categorical feature or encoded labels.

    This is intentionally minimal:
    - Input is 1D (n_samples,) or 2D with a single column (n_samples, 1).
    - It one-hot encodes that single column.

    Parameters
    ----------
    dtype : DTYPE-like
        Output dtype. Defaults to the backend dtype at the time the encoder is created.

    Attributes
    ----------
    categories_ : array of shape (n_categories_,)
        Sorted distinct values in the dtype of the data. Output column j stands for
        categories_[j].
    n_categories_ : int
        Number of categories.
    """

    def __init__(self, dtype=None):
        xp = backend.xp
        self.dtype = backend.DTYPE if dtype is None else dtype
        self.categories_: xp.ndarray | None = None   # (C,)
        self.n_categories_: int | None = None

    def fit(self, X: Tensor):
        """
        Find the categories.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        OneHotEncoder
            The fitted encoder.

        Raises
        ------
        ValueError
            If X is empty, has several columns, or has NaN or infinity.
        RuntimeError
            If X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            cats = xp.unique(_check_column(X, "X"))
            self.categories_ = cats
            self.n_categories_ = int(cats.shape[0])

        return self

    def transform(self, X: Tensor) -> Tensor:
        """
        Encode every value as a row with a single 1.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples,) or (n_samples, 1)

        Returns
        -------
        Tensor of shape (n_samples, n_categories_)

        Raises
        ------
        ValueError
            If X has a value that fit has not seen, or for the same reasons as in fit.
        RuntimeError
            If called before fit, or if X is on another device than the active backend.
        """
        xp = backend.xp
        with backend.no_grad():
            _check_fitted(self, self.categories_)
            idx = _find_categories(_check_column(X, "X"), self.categories_)
            n_samples = idx.shape[0]

            # build one-hot matrix
            out = xp.zeros((n_samples, self.n_categories_), dtype=self.dtype)
            rows = xp.arange(n_samples, dtype="int64")
            out[rows, idx] = 1

            return Tensor(out, dtype=self.dtype)
