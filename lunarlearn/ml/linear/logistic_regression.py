import lunarlearn.core.backend.backend as backend
from lunarlearn.ml.base import (
    ClassifierMixin, Estimator, _check_finite_state, _check_fitted, _check_X, _check_X_y,
    _encode_labels,
)
from lunarlearn.core import Tensor, Parameter, ops
from lunarlearn.amp import amp
from lunarlearn.nn.optim.optimizers import BaseOptimizer, SGD



class LogisticRegression(Estimator, ClassifierMixin):
    """
    Linear classifier with softmax probabilities, trained by gradient descent on all samples.

    The probability of class k is softmax(X W + b)_k. For n samples and K classes, fit minimizes

        mean cross-entropy + c / (2 n C) ||W||^2,   c = 1 for K > 2 and c = 2 for K = 2.

    The intercept b has no penalty. This is the objective of scikit-learn. With two classes
    scikit-learn has one vector w and the probability sigmoid(x^T w). Softmax with the columns
    -w/2 and w/2 gives the same probability, but ||W||^2 = ||w||^2 / 2, hence the factor 2.

    Gradient descent needs features of similar scale, so standardize them first.

    Parameters
    ----------
    lr : float
        Learning rate. Defaults to 0.1.
    optim : type
        Optimizer class, called as optim(lr). Defaults to SGD.
    max_iter : int
        Largest number of optimizer steps. Defaults to 1000.
    C : float
        Inverse strength of the L2 penalty, on the same scale as in scikit-learn. A value of 0
        or less turns the penalty off. Defaults to 1.0.
    fit_intercept : bool
        Whether to train b. If False, b stays 0. Defaults to True.
    tol : float
        Stop when the objective changes by less than tol between two steps. A small lr makes
        small changes, so it needs a smaller tol. 0 runs all max_iter steps, on the GPU also
        without waiting for the value of the objective. With mixed precision the logits are
        in float16 and their rounding changes the objective by about 1e-5 to 2e-5 per step, so
        a very small improvement can look like convergence. Defaults to 1e-6.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Sorted distinct labels.
    coef_ : Tensor of shape (n_classes, n_features)
        Weights W^T, one row per class. scikit-learn has one row for two classes, which equals
        coef_[1] - coef_[0].
    intercept_ : Tensor of shape (n_classes,)
        Intercepts b. For two classes the one of scikit-learn is intercept_[1] - intercept_[0].
    n_iter_ : int
        Number of steps in fit.
    W : Parameter of shape (n_features, n_classes)
    b : Parameter of shape (n_classes,)
        The trained parameters.
    optimizer : BaseOptimizer
        Optimizer of the last fit. Every fit creates a new one, so changes made to it before
        fit have no effect.

    Notes
    -----
    Earlier versions used the penalty ||W||^2 / C, which is 2n / c times stronger for the same C.
    To get the same model, replace C with c C / (2n).
    """

    def __init__(self,
                 lr: float = 0.1,
                 optim: BaseOptimizer = SGD,
                 max_iter: int = 1000,
                 C: float = 1.0,
                 fit_intercept: bool = True,
                 tol: float = 1e-6):
        self.lr = lr
        self.optim = optim
        self.optimizer = optim(lr)
        self.max_iter = max_iter
        self.C = C
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.W: Parameter | None = None
        self.b: Parameter | None = None
        self.classes_ = None
        self.coef_: Tensor | None = None
        self.intercept_: Tensor | None = None
        self.n_iter_: int | None = None

    def parameters(self, **kwargs):
        """Return W and b, or an empty list before fit. AMP reads the gradients through it."""
        return [p for p in (self.W, self.b) if p is not None]

    def fit(self, X: Tensor, y: Tensor, use_amp: bool = True):
        """
        Train the weights from zeros.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        y : Tensor, array or list of shape (n_samples,) or (n_samples, 1)
            Whole-number labels, also negative or with gaps.
        use_amp : bool
            Whether to use mixed precision if it is switched on in the backend. Defaults to True.

        Returns
        -------
        LogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If X or y has a wrong shape, no data, or NaN or infinity, if their lengths differ,
            if y has fractional labels or only one class, if the training diverges, so that W
            or b become NaN or infinity, or if mixed precision skipped every step, because the
            gradients were infinite in float16. This happens for features above 65504.
        RuntimeError
            If X or y is on another device than the active backend.

        After any exception an estimator fitted before keeps its model.
        If the caller has a scaled step in progress, fit uses a separate AMP
        state with the caller's autocast dtype and the configured initial
        loss scale. It restores the caller's step on both success and failure.
        """
        # The checked arrays have no graph. A graph of the features would be freed by the first
        # backward, and the second step would fail.
        X_arr, y_arr = _check_X_y(X, y, labels=True)
        classes, codes = _encode_labels(y_arr)
        if len(classes) < 2:
            raise ValueError(f"y must have at least two classes, got only {classes[0].item()}.")
        X, y = Tensor(X_arr), Tensor(codes, dtype=codes.dtype)

        # The training changes the attributes in place. If it fails, the last model comes back.
        # Every fit creates new parameters and never writes to the old ones.
        last_model = vars(self).copy()
        # A fit can take several steps. None may consume the caller's
        # pending scale, overflow flag or set of already unscaled models.
        caller = amp.STATE
        if caller.loss_scaled:
            amp.STATE = amp._AmpState()
            amp.STATE.compute_dtype = caller.compute_dtype
        try:
            self._train(X, y, classes, use_amp)
        except BaseException:
            vars(self).update(last_model)
            amp.update_scale()
            raise
        finally:
            amp.STATE = caller
        return self

    def _train(self, X: Tensor, y: Tensor, classes, use_amp: bool):
        """Train new parameters on checked data X (n, d) and class codes y (n,). See fit."""
        xp = backend.xp
        n_samples, n_features = X.shape
        n_classes = len(classes)

        self.classes_ = classes
        self.W = Parameter(xp.zeros((n_features, n_classes), dtype=backend.DTYPE))
        self.b = Parameter(
            xp.zeros((n_classes,), dtype=backend.DTYPE), requires_grad=self.fit_intercept
        )
        # The buffers of an optimizer belong to its parameters, so new parameters need a new one.
        self.optimizer = self.optim(self.lr)
        self.n_iter_ = 0

        factor = 2 if n_classes == 2 else 1  # see the class docstring
        l2 = factor / (2 * n_samples * self.C) if self.C > 0 else 0.0
        previous = float("inf")
        any_step = False

        # Training needs a graph of its own, also inside no_grad() of the user.
        with backend.enabled_grad(), amp.autocast(enabled=use_amp):
            for _ in range(self.max_iter):
                self.optimizer.zero_grad(self.parameters())
                W = self.W.to_compute()
                b = self.b.to_compute()

                preds = ops.matmul(X, W) + b
                entropy = ops.cross_entropy(preds, y)
                norm = (W ** 2).sum()

                # Both parts are in float32, but autocast adds in float16. It has two effects.
                # Between 0.25 and 0.5 neighboring float16 values differ by 2.4e-4, so a smaller
                # improvement of the loss would look like 0 and tol would end the training. And
                # float16 ends at 65504, so for the loss scale 65536 the gradient of the sum
                # would be infinite and AMP would skip the step.
                with amp.autocast(enabled=False):
                    loss = entropy + l2 * norm

                # On the GPU this waits for the value. Before backward only the forward pass is
                # in the queue, so the wait is the shortest.
                value = loss.item() if self.tol > 0 else None

                amp.scale_loss(loss).backward()
                stepped = amp.unscale_grads(self)
                any_step = any_step or stepped
                amp.step_if_ready(self.optimizer, self)
                amp.update_scale()  # before a possible break, or the next training starts scaled
                self.n_iter_ += 1

                if self.tol > 0:
                    if abs(previous - value) < self.tol:
                        break
                    # AMP skips a step with infinite gradients. The next loss is then the same,
                    # which does not mean that the training has converged.
                    previous = value if stepped else float("inf")

        # W = 0 is finite, but such a model would always predict the first class.
        if self.max_iter > 0 and not any_step:
            raise ValueError(
                f"Fitting {type(self).__name__} made no step: with mixed precision the gradients "
                f"were infinite in all {self.n_iter_} iterations, so the new model was rejected. "
                "float16 ends at 65504. Scale the data, e.g. with StandardScaler, or use "
                "fit(..., use_amp=False)."
            )
        _check_finite_state(self, W=self.W.data, b=self.b.data)
        self.coef_ = Tensor(self.W.data.T)
        self.intercept_ = Tensor(self.b.data)

    def predict_proba(self, X: Tensor, use_amp: bool = True) -> Tensor:
        """
        Return the probabilities softmax(X W + b).

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        use_amp : bool
            Whether to use mixed precision if it is switched on in the backend. Defaults to True.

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
        with backend.no_grad():
            _check_fitted(self, self.W)
            X = Tensor(_check_X(X, self.W.shape[0]))

            with amp.autocast(enabled=use_amp):
                Wc = self.W.to_compute()
                bc = self.b.to_compute()

                logits = ops.matmul(X, Wc) + bc  # (n_samples, n_classes)
                probs = ops.softmax(logits, axis=1)
                return probs

    def predict(self, X: Tensor, use_amp: bool = True) -> Tensor:
        """
        Return the most probable class of every sample.

        Parameters
        ----------
        X : Tensor, array or list of shape (n_samples, n_features) or (n_samples,)
        use_amp : bool
            Whether to use mixed precision if it is switched on in the backend. Defaults to True.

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
        with backend.no_grad():
            codes = self.predict_proba(X, use_amp=use_amp).data.argmax(axis=1)
            return Tensor._from_result(self.classes_[codes])
