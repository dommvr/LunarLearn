import copy
import math
from itertools import chain, islice

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp.loss_scaler import _parameters_with_grad
from lunarlearn.amp import amp
from lunarlearn.nn.layers.base_layer import BaseLayer


class LRFinder:
    """Sweep a geometric learning-rate grid and record bias-corrected losses.

    Args:
        model (Module): Model mapping batches to predictions.
        optimizer (BaseOptimizer): Starting optimizer for the trial.
        loss_fn (callable): Return a scalar Tensor from predictions and targets.
        loader (iterable): Batches of (inputs, targets).
        lr_min (float): First learning rate (1e-8).
        lr_max (float): Exclusive upper endpoint (1).
        num_iters (int or None): Maximum batches, default len(loader).
        with_amp (bool): Enable mixed precision when available (True).
        beta (float): EMA decay in [0, 1), default 0.98.
        increase_threshold (float): Stop above this multiple of the best loss (5).
        check_grad (bool): Check unfrozen gradient growth before each update (True).
        grad_increase_threshold (float): Maximum multiple of the first
            nonzero gradient norm (10).
    """

    def __init__(self, model, optimizer, loss_fn, loader,
                 lr_min=1e-8, lr_max=1, num_iters=None, with_amp=True,
                 beta=0.98, increase_threshold=5.0,
                 check_grad=True, grad_increase_threshold=10.0):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loader = loader
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.num_iters = num_iters or len(loader)
        self.with_amp = with_amp
        self.beta = float(beta)
        self.increase_threshold = float(increase_threshold)
        self.check_grad = check_grad
        self.grad_increase_threshold = grad_increase_threshold

        self.reset_state()

    def reset_state(self):
        """Clear the history and running statistics for a new sweep."""
        self._ema = 0.0
        self.smooth_loss = 0.0
        self.best_loss = float("inf")
        self.grad_norm = 0.0
        self.history = {"lr": [], "loss": []}

    def _check_loss(self, loss, step):
        # Correct only the reported value. The next update needs the raw EMA.
        self._ema = self.beta * self._ema + (1 - self.beta) * loss
        self.smooth_loss = self._ema / (1 - self.beta ** (step + 1))
        if not math.isfinite(self.smooth_loss):
            return False
        if self.smooth_loss > self.increase_threshold * self.best_loss:
            return False
        self.best_loss = min(self.best_loss, self.smooth_loss)
        return True

    def _check_grad(self, model):
        xp = backend.xp
        norm = math.sqrt(sum(float(xp.sum(p.grad ** 2))
                             for p in _parameters_with_grad(model)))
        if self.grad_norm == 0:
            self.grad_norm = norm
        return math.isfinite(norm) and norm <= self.grad_norm * self.grad_increase_threshold

    def _initialize(self, inputs):
        modules = self.model.modules()
        if not any(isinstance(m, BaseLayer) and m.trainable and not m.is_initialized() for m in modules):
            return
        modes = [m.training for m in modules]
        try:
            self.model.eval()
            with backend.no_grad():
                self.model(inputs)
        finally:
            for module, training in zip(modules, modes, strict=True):
                module.training = training

    def find(self):
        """Run the sweep and store accepted rates and smoothed losses in history.

        Lazy layers keep their initial weights. A no-grad evaluation on the
        first batch initializes them before the snapshot without updating
        BatchNorm statistics. The same batch starts the sweep. The original
        model and optimizer are copied together for the trial, so even an
        interrupted search leaves their weights, moments and modes intact.

        Activity penalties (``activity_regularizer``) count as in Trainer:
        each step first discards penalties pending on the trial copy, such
        as one copied from a training forward of the original, then adds the
        penalties of its own forward to the loss before the divergence check
        and loss scaling. The history therefore includes them. Penalties
        left by a stopped or failed step are discarded on exit.
        """
        self.reset_state()
        batches = iter(self.loader)
        first = next(batches, None)
        if first is None:
            return
        self._initialize(first[0])
        # One deepcopy keeps moment keys and optimizer overrides bound to
        # the same trial parameters, even for an optimizer attached to a layer.
        model, optimizer = copy.deepcopy((self.model, self.optimizer))
        model.train()
        optimizer.zero_grad(model.parameters())
        self._sweep(model, optimizer, chain([first], batches))

    def _sweep(self, model, optimizer, batches):
        decay = math.log(self.lr_max / self.lr_min) / self.num_iters
        try:
            for i, (X, y) in enumerate(islice(batches, self.num_iters)):
                lr = self.lr_min * math.exp(i * decay)
                optimizer.learning_rate = backend.xp.array(lr, dtype=backend.DTYPE)
                # Penalties of forwards without backward, e.g. copied with a
                # pending penalty of the original, must not reach this loss (D-135).
                model.pop_activity_penalties()
                with amp.autocast(enabled=self.with_amp):
                    loss = self.loss_fn(model(X), y)
                # Output penalties of this forward, checked and scaled with the loss (D-136).
                for penalty in model.pop_activity_penalties():
                    loss = loss + penalty

                if not self._check_loss(loss.data.item(), i):
                    break

                try:
                    amp.scale_loss(loss).backward()
                    if not amp.unscale_grads(model):
                        break
                    if self.check_grad and not self._check_grad(model):
                        break
                    amp.step_if_ready(optimizer, model)
                finally:
                    amp.update_scale()
                    optimizer.zero_grad(model.parameters())

                self.history["lr"].append(lr)
                self.history["loss"].append(self.smooth_loss)
        finally:
            # A step stopped after its forward, e.g. by an exception in loss_fn,
            # must not keep a penalty and its graph on the trial copy.
            model.pop_activity_penalties()

    def suggested(self, multiplier=0.1):
        """Return the rate at minimum smoothed loss times multiplier (float, 0.1)."""
        losses = np.array(self.history["loss"])
        lrs = np.array(self.history["lr"])
        best_idx = np.argmin(losses)
        best_lr = lrs[best_idx]
        return best_lr * multiplier
    
    def plot(self):
        """Plot smoothed loss against learning rate on a logarithmic x-axis."""
        import matplotlib.pyplot as plt
        plt.plot(self.history["lr"], self.history["loss"])
        plt.xscale("log")
        plt.xlabel("Learning rate")
        plt.ylabel("Loss")
        plt.title("LR Finder Curve")
        plt.show()