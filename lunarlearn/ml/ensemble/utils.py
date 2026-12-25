import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import _check_fitted, _check_X


def _check_model_and_X(model, X):
    """
    Check an ensemble and the data of a prediction. Return X as a matrix of the backend dtype.

    Parameters
    ----------
    model : estimator with a list of decision trees in estimators_, None before fit
    X : Tensor, array or list of shape (n, d) or (n,)

    Returns
    -------
    array of shape (n, d)
        It may share memory with the data of the user, so never write to it.

    Raises
    ------
    ValueError
        If X has another number of features than in fit, no samples, or NaN or infinity.
    RuntimeError
        If the model is not fitted, or if X or the model is on another device than the active
        backend.
    """
    _check_fitted(model, model.estimators_)
    # A list is on no device, but the arrays of the trees show where the model is.
    tree = model.estimators_[0]
    _check_fitted(model, tree._threshold)
    return _check_X(X, tree.n_features_)


def _bootstrap_counts(n_samples):
    """
    Draw n_samples samples with replacement and return how often each one was drawn.

    A tree fitted with these counts as sample_weight has the same impurities and leaf values as
    a tree fitted to copies of the drawn samples, but no rows are copied. A sample that was not
    drawn has the weight 0, and the tree leaves it out.
    """
    xp = backend.xp
    rows = xp.random.randint(0, n_samples, size=n_samples)
    return xp.bincount(rows, minlength=n_samples)
