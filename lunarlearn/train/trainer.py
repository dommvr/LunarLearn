from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from numbers import Integral, Real

from lunarlearn.core import Tensor
from lunarlearn.nn.module import _StateLoad
from lunarlearn.nn.layers.base_layer import BaseLayer
import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.container import ModuleList
from lunarlearn.nn.regularizers.base_regularizer import _check_penalty_roles
from lunarlearn.nn.regularizers.composite import CompositeRegularizer
from lunarlearn.nn.regularizers.information_bottleneck import InformationBottleneck
from lunarlearn.train.scheduler_manager import SchedulerManager 
from lunarlearn.train.gradient_processor import GradientProcessor
from lunarlearn.utils.loggers import History
from lunarlearn.utils.bar import bar
from lunarlearn.train.utils.utils import accuracy, _accuracy_counts
from lunarlearn.train.metrics.metric import _configure_metrics, _EpochMetrics
from lunarlearn.amp import amp


def _batch_loss_fn(loss_fn, preds, y, main_loss):
    """Reuse the actual loss graph, including AMP casts and any random draws."""
    def evaluate(outputs, targets):
        if outputs is preds and targets is y:
            return main_loss
        return loss_fn(outputs, targets)

    return evaluate


def _with_local_penalties(reg):
    """Treat one batch or latent penalty as a sum with one term (K-1035, K-1038).

    A single penalty of this kind returns only its own value, while a sum
    also visits the weights and adds their layer and parameter penalties.
    The wrapper lives for one call, so Trainer.regularizer and its saved
    state remain those of the penalty set by the user.
    """
    if isinstance(reg, CompositeRegularizer):
        return reg
    return CompositeRegularizer([reg], getattr(reg, "combine_mode", "override"))


def _check_tracked_input(reg, X):
    """Reject inputs that a penalty with needs_input_grad cannot differentiate.

    Raises:
        TypeError: If X is not one Tensor or array, or is not floating point.
    """
    terms = getattr(reg, "regularizers", ())
    name = type(next((r for r in terms if getattr(r, "needs_input_grad", False)), reg)).__name__
    if not isinstance(X, Tensor) and not backend.is_array(X):
        raise TypeError(
            f"{name} differentiates with respect to the model input, so X must be one Tensor or array "
            f"of shape (B, ...), got {type(X).__name__}. Join the inputs into one Tensor and split it "
            f"inside the model, or train without {name}."
        )
    if X.dtype.kind != "f":
        raise TypeError(f"{name} needs floating-point input, got {X.dtype}.")


class Trainer:
    """Train a classifier and record training and validation metrics by epoch.

    Args:
        model (Module): Maps inputs of shape (B, ...) to predictions of shape
            (B, C), (B, C, H, W) or (B, T, C) for C classes, or (B, 1)
            for binary classification.
        optimizer (BaseOptimizer): Updates the model's parameters.
        loss_fn (callable): Takes predictions and targets and returns a scalar
            Tensor containing the mean batch loss. Its integer axis (default 1)
            selects the class dimension. With an integer ignore_index, only other
            labels contribute to epoch means and classification metrics.
        metrics (dict or None): Optional names mapped to scalar BaseMetric
            instances or Metric specifications. Use Metric for class averages
            and input transforms. Names must avoid history and callback fields
            and the val_ prefix. Recreate this configuration when resuming.

    Raises:
        ValueError: If a name is reserved or a class average is missing.
        TypeError: If metrics is not a dictionary of metric instances.

    Attributes:
        deep_supervision (DeepSupervision or None): Optional auxiliary heads.
            Assign before train() to optimize them jointly with the model.
        gradient_options (dict): Options for GradientProcessor, including
            accumulation_steps (default 1), clip_norm and clip_value (both
            disabled by default). Edit this dictionary in place. The processor
            holds a reference to it and cannot see a replacement dictionary.
        trained_steps (int): Completed optimizer updates across all train calls.
        trained_epochs (int): Number of completed epochs, initially zero.
        stop_training (bool): Set to True to finish after the current epoch.
            Reset at the start of each train() call.
        history (History or None): Epoch records, initialized on the first
            call to train().

    Example:
        >>> from lunarlearn.train.metrics import Metric, F1_score
        >>> trainer = Trainer(model, optimizer, loss_fn, metrics={"f1": Metric(F1_score(), average="macro")})
        >>> trainer.gradient_options.update(accumulation_steps=2, clip_norm=2.0)
        >>> trainer.train(train_loader, val_loader, epochs=1)
        >>> trainer.train(train_loader, val_loader, epochs=2)  # One more epoch.
        >>> loss, acc = trainer.evaluate(test_loader)
    """

    def __init__(self, model, optimizer, loss_fn, metrics=None):
        self.metrics = _configure_metrics(metrics)
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.deep_supervision = None
        self.regularizer = None
        self.normalizer = None
        self.history = None
        self.grads_logger = None

        self.scheduler_manager = SchedulerManager(model, optimizer)
        self._sync_schedulers()

        # Initialize hooks dictionary
        self.hooks = {
            "on_train_start": [],
            "on_train_end": [],
            "on_epoch_start": [],
            "on_epoch_end": [],
            "on_validation_start": [],
            "on_validation_end": [],
            "on_batch_start": [],
            "on_batch_end": []
        }

        self.gradient_options = {"clip_norm": None,
                                 "clip_norm_per_layer": None,
                                 "clip_value": None,
                                 "centralize": False,
                                 "accumulation_steps": 1,
                                 "nan_inf_policy": "skip",
                                 "grad_noise_std": 0.0,
                                 "grad_noise_decay": 0.999,
                                 "grad_ema_decay": 0.9}
        self.grad_processor = GradientProcessor(self.gradient_options)
        self.callbacks = []
        self.stop_training = False

        self.trained_epochs = 0
        self.trained_steps = 0
        self._epoch_running = False
        
    def _training_scope(self):
        if self.deep_supervision is None:
            return self.model
        return ModuleList([self.model, self.deep_supervision])

    def _owned_schedulers(self):
        """Return the schedulers currently attached to the model, the optimizer and the auxiliary
        heads, including the layers and parameters of both, in this fixed order."""
        owners = SchedulerManager(self.model, self.optimizer, self.deep_supervision)
        owners.auto_register_all()
        if self.deep_supervision is not None:
            owners.register(self.deep_supervision.global_scheduler)
        return owners.schedulers

    def _sync_schedulers(self):
        """Step the schedulers that the owners hold now and drop those they no longer hold.

        Schedulers registered by hand stay and follow those of the owners. When several set
        the same attribute, the last one wins, so the order must not depend on how often this
        method runs. Otherwise saving a snapshot would change the learning rate (K-694).
        """
        self.scheduler_manager._set_owned(self._owned_schedulers())

    def _check_epoch_boundary(self):
        if self._epoch_running:
            raise RuntimeError("Save or load Trainer state only between epochs, e.g. in on_epoch_end")

    def state_dict(self):
        """Snapshot training between epochs, including the global scaler and RNG.

        Returns:
            dict: Model, named optimizer buffers, owned schedulers, counters,
            history, gradient options and statistics, AMP scaler, RNG and
            optional auxiliary heads and regularizer. Hooks and callbacks
            are excluded. Saving after CuPy use reseeds its generator so a
            restored run follows the same stream as this run after saving.
            NumPy draws are unaffected. A scheduler assigned or replaced since
            the epoch began is saved too. It starts with the next epoch whether
            or not a snapshot is taken, so saving does not change learning rates.

        Raises:
            RuntimeError: An epoch is running.
            ValueError: A scheduler or optimizer buffer has no saved owner.

        Example:
            lunarlearn.save(trainer, path)
        """
        self._check_epoch_boundary()
        self._sync_schedulers()
        owned = {id(scheduler) for scheduler in self._owned_schedulers()}
        if any(id(scheduler) not in owned for scheduler in self.scheduler_manager.schedulers):
            raise ValueError("A scheduler registered without an owner cannot be saved. "
                             "Assign it to optimizer.scheduler, a layer or a parameter.")

        state = {
            "_type": "Trainer",
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(self._training_scope()),
            "trained_epochs": self.trained_epochs,
            "trained_steps": self.trained_steps,
            "history": self.history.get_config() if self.history is not None else None,
            "gradient_options": dict(self.gradient_options),
            "gradient_processor": self.grad_processor.state_dict(),
            "amp_scaler": amp.STATE.scaler.state_dict(),
        }
        if self.deep_supervision is not None:
            state["deep_supervision"] = self.deep_supervision.state_dict()
        if self.regularizer is not None:
            state["regularizer"] = self.regularizer.state_dict()
        state["rng"] = backend._rng_state()
        return state

    @staticmethod
    def _checked_history(config):
        if config is None:
            return None
        # History.from_config imports the named class. Only accept our own type.
        if (not isinstance(config, dict) or config.get("module") != History.__module__
                or config.get("class") != History.__name__):
            raise ValueError("Expected the History module and class at 'history'")
        extra = config.get("extra")
        if (config.get("params") != {} or not isinstance(extra, dict) or set(extra) != {"records"}
                or not isinstance(extra["records"], list)
                or not all(isinstance(record, dict) for record in extra["records"])):
            raise ValueError("Invalid history configuration or records")
        return History.from_config(deepcopy(config))

    def _plan_training_state(self, plan, state):
        """Check non-module fields before committing any part of the snapshot."""
        for name in ("trained_epochs", "trained_steps"):
            value = state[name]
            if type(value) is not int or value < 0:
                raise ValueError(f"Expected a nonnegative integer at '{name}', got {value!r}")
            plan.writes.append(partial(setattr, self, name, value))
        history = self._checked_history(state["history"])
        plan.writes.append(partial(setattr, self, "history", history))

        options = state["gradient_options"]
        if not isinstance(options, dict):
            raise ValueError("Expected a dictionary at 'gradient_options'")
        for key, value in options.items():
            if key not in self.gradient_options:
                plan.unexpected.append(f"gradient_options.{key}")
            elif value is not None and key != "nan_inf_policy":
                if key == "centralize":
                    valid = isinstance(value, bool)
                elif key == "accumulation_steps":
                    valid = type(value) is int and value > 0
                else:
                    valid = isinstance(value, Real) and not isinstance(value, bool)
                if not valid:
                    raise ValueError(f"Invalid gradient_options.{key}: {value!r}")
        processor = GradientProcessor(options)
        processor.load_state_dict(state["gradient_processor"])
        # The live processor holds a reference to this exact dictionary.
        plan.writes.append(partial(self.gradient_options.update, options))
        plan.writes.append(partial(self.grad_processor.load_state_dict, processor.state_dict()))

        scaler = state["amp_scaler"]
        if not isinstance(scaler, dict) or scaler.keys() != amp.STATE.scaler.state_dict().keys():
            raise ValueError("Invalid amp_scaler fields")
        for key, value in scaler.items():
            if key in ("step", "good_steps"):
                valid = type(value) is int and value >= (0 if key == "good_steps" else 1)
            else:
                valid = isinstance(value, Real) and not isinstance(value, bool) and value > 0
            if not valid:
                raise ValueError(f"Invalid amp_scaler.{key}: {value!r}")
        plan.writes.append(partial(amp.STATE.scaler.load_state_dict, scaler))
        backend._checked_rng_state(state["rng"])
        plan.writes.append(partial(backend._set_rng_state, state["rng"]))

    def load_state_dict(self, state):
        """Restore a complete training snapshot between epochs.

        Build the same architecture, losses and schedulers first. Run one
        forward pass through all lazy layers, including auxiliary heads,
        to create the parameters used by the optimizer. Loading also resets
        the global NumPy and available CuPy generators and AMP scaler.
        A pending CuPy seed takes effect immediately on GPU or on the
        first GPU use if you load the snapshot on CPU.

        Args:
            state (dict): Output of Trainer.state_dict() or lunarlearn.load().

        Raises:
            RuntimeError: An epoch is running.
            KeyError: Required state is missing or a key is unexpected.
            ValueError: The snapshot is incompatible with the configured trainer.

        Example:
            trainer.load_state_dict(lunarlearn.load(path))
            trainer.train(loader, epochs=n)  # Total epochs, including saved ones.
        """
        self._check_epoch_boundary()
        if not isinstance(state, dict) or state.get("_type", "Trainer") != "Trainer":
            raise ValueError("Expected a Trainer state dictionary")
        plan = _StateLoad(strict=True)
        expected = {"_type", "model", "optimizer", "trained_epochs", "trained_steps", "history",
                    "gradient_options", "gradient_processor", "amp_scaler", "rng"}
        if self.deep_supervision is not None:
            expected.add("deep_supervision")
        if self.regularizer is not None:
            expected.add("regularizer")
        plan.missing.extend(sorted(expected - state.keys()))
        plan.unexpected.extend(key for key in state if key not in expected)
        if not plan.missing:
            plan.module(self.model, state["model"], "model")
            self.optimizer._plan_owned_load(plan, state["optimizer"], "optimizer.", self._training_scope())
            if self.deep_supervision is not None:
                plan.module(self.deep_supervision, state["deep_supervision"], "deep_supervision")
            if self.regularizer is not None:
                self.regularizer._plan_load(plan, state["regularizer"], "regularizer.")
            self._plan_training_state(plan, state)
        plan.finish()

    def register_hook(self, event, func):
        """Register a function to run before callbacks for the same event.

        Args:
            event (str): on_train_start, on_epoch_start, on_batch_start,
                on_batch_end, on_validation_start, on_validation_end,
                on_epoch_end or on_train_end. Validation events receive epoch.
            func (callable): Called as func(trainer, **logs). Epoch and batch
                indices start at zero. Epoch end includes all history fields
                with the zero-based epoch index.

        Raises:
            ValueError: If the event name is unknown.
        """
        if event not in self.hooks:
            raise ValueError(f"Unknown hook event '{event}'")
        self.hooks[event].append(func)

    def _handlers(self, event):
        yield from self.hooks[event]
        for callback in self.callbacks:
            # Callbacks written before validation events may omit both methods.
            method = getattr(callback, event, None)
            if method is not None:
                yield method

    def _run_hooks(self, event, **kwargs):
        for func in self._handlers(event):
            func(self, **kwargs)

    def register_callbacks(self, callbacks):
        """Replace the registered callbacks with one Callback or an ordered list."""
        if not isinstance(callbacks, list):
            callbacks = [callbacks]
        self.callbacks = callbacks

    def regularization(self, reg):
        """Set the global penalty added once per batch before loss scaling.

        Args:
            reg (callable or None): A scalar penalty called as reg(model), or
                None to disable it. With needs_batch=True, Trainer calls
                reg.batch_loss(model, X, y, preds, loss_fn) instead. These
                are the current inputs, targets, main predictions and main
                loss function, excluding auxiliary heads and other penalties.
                Calling loss_fn(preds, y) reuses the computed main loss.
                With needs_input_grad=True the forward uses a tracked copy
                of the floating-point input (B, ...), which must be one
                Tensor or array.

        A BaseRegularizer also activates the weight penalties set as
        layer.regularizer and param.regularizer, once per weight. In the
        'override' combine_mode a local penalty replaces the global weight
        penalty, and a parameter penalty replaces that of its layer. In
        'additive' mode they add up. Batch penalties and InformationBottleneck
        are not weight penalties, so local penalties never replace them: they
        count once per batch. This holds for one such penalty and for a sum
        with other terms.
        """
        self.regularizer = reg

    def normalization(self, norm):
        """Attach a global normalizer"""
        self.normalizer = norm

    def _clear_group(self, modules):
        """Discard the gradient sum and its batch count together."""
        self.grad_processor.reset()
        amp.update_scale()
        self.optimizer.zero_grad(modules.parameters())

    def _optimizer_step(self, modules):
        """Finish one full or partial group of accumulated gradients."""
        # Reject AMP overflow before applying gradient policies or clipping.
        if amp.unscale_grads(modules) and self.grad_processor.process(modules):
            amp.step_if_ready(self.optimizer, modules)
            if hasattr(self.regularizer, "_project_model"):
                self.regularizer._project_model(self.model)
            elif getattr(self.regularizer, "needs_batch", False):
                # A batch penalty without BaseRegularizer still activates local constraints.
                _with_local_penalties(self.regularizer)._project_model(self.model)
            self.trained_steps += 1
        self._clear_group(modules)

    def _initialize_lazy_layers(self, train_loader):
        """Create lazy parameters before callbacks inspect the model.

        The random state is restored, so the batch order is the same as with
        ready weights. Drawing the weights from the restored stream would use
        its numbers twice: the first auxiliary head would get a scaled copy of
        the first layer's weights. A seed drawn from that stream gives the
        weights a stream of their own that still follows set_seed() (D-140).
        """
        modules = self.model.modules()
        if not any(isinstance(m, BaseLayer) and m._awaiting_initialization() for m in modules):
            return

        modes = [m.training for m in modules]
        state = backend._rng_state()
        try:
            iterator = iter(train_loader)
            if iterator is train_loader:
                return
            batch = next(iterator, None)
            if batch is None:
                return  # The epoch loop reports an empty loader.
            if getattr(self.regularizer, "needs_input_grad", False):
                _check_tracked_input(self.regularizer, batch[0])
            backend.set_seed(int(backend.xp.random.randint(2**31 - 1)))
            self.model.eval()
            with backend.no_grad():
                self.model(batch[0])
        finally:
            for module, training in zip(modules, modes, strict=True):
                module.training = training
            backend._set_rng_state(state)

    def _batch_scores(self, preds, targets, loss, metrics):
        """Return loss, accuracy and optional position count for epoch reporting."""
        axis = getattr(self.loss_fn, "axis", 1)
        ignored = getattr(self.loss_fn, "ignore_index", None)
        # Custom losses can expose unrelated attributes with these names.
        if not isinstance(axis, Integral) or isinstance(axis, bool):
            axis = 1
        if not isinstance(ignored, Integral) or isinstance(ignored, bool):
            acc = accuracy(preds, targets, axis=axis)
            metrics.update(preds, targets, axis)
            return loss.data.item(), acc, None

        correct, count, valid = _accuracy_counts(preds, targets, 0.5, axis, ignored)
        # One host transfer for all three scalars, including on an empty batch.
        xp = backend.get_array_module(loss.data)
        stats = xp.stack((loss.data.reshape(()), correct, count))
        batch_loss, hits, weight = backend.to_device(stats, "cpu").tolist()
        if weight:
            metrics.update(preds, targets, axis, valid)
        return batch_loss, hits / weight if weight else float("nan"), int(weight)

    def train(self, train_loader, val_loader=None, epochs=1, train_amp=True, eval_amp=True):
        """Train until the total number of completed epochs reaches `epochs`.

        Before on_train_start, lazy layers initialize on the first batch of
        a separate iterator in evaluation mode without gradient tracking.
        Module modes and the backend RNG snapshot are restored afterwards.
        The weights come from a seed drawn from the current random stream, so
        the same set_seed() gives the same weights, and their random numbers do
        not return in auxiliary heads, Dropout masks or shuffles (D-140).
        On CPU, training without shuffling, Dropout or lazy heads draws nothing
        and leaves the stream unchanged, so call set_seed() before training
        another lazy model that should start from other weights.
        On GPU, taking the RNG snapshot gives CuPy a new seed, so a shuffled lazy
        model sees its batches in another order than a model that was
        initialized explicitly after the same set_seed().
        An initialized model needs no preview. One-shot iterators are never
        consumed early, so initialize the model explicitly before training
        if callbacks need its parameters before the first forward pass.
        Then, still before on_train_start, an output penalty, a batch penalty
        or InformationBottleneck set as the regularizer of a layer, container
        or parameter raises TypeError, also as a term of a sum and with or
        without a global regularizer (D-136). So does an output penalty in the
        global regularizer. Parameter penalties of a lazy layer that a one-shot
        iterator leaves uninitialized are not visible to this check.

        Each epoch uses the schedulers that the optimizer, layers, parameters
        and auxiliary heads, with their layers and parameters, hold after
        on_epoch_start. One assigned in on_train_start or on_epoch_start works
        from that epoch, and one assigned later, e.g. in on_batch_end or
        on_epoch_end, from the next. A replaced scheduler stops at the same
        time. Schedulers added with scheduler_manager.register() stay registered,
        also after an owner that holds the same scheduler drops it.
        If several schedulers set the same attribute, the last one wins. The order
        is: layers, layer optimizers, parameters, parameter optimizers, main
        optimizer, auxiliary heads, then the schedulers
        registered by hand in the order of registration.
        Layers inside an auxiliary head that is a plain function are invisible
        here: their parameters are not updated and their schedulers do not run.

        Each batch contributes one backward pass. Gradients are averaged over
        the actual number of batches in each group, including a short final
        group. This is a mean of batch means even with unequal padding.
        A fully ignored batch still contributes its zero gradient.
        AMP uses one loss scale per group and unscales before clipping.
        With AMP, nonfinite gradients of unfrozen parameters discard the
        group and update the scale regardless of nan_inf_policy. If training is interrupted,
        pending gradients are discarded and completed steps stand. Training loss
        and accuracy in history average batch means equally by default.
        With ignore_index, batches are weighted by counted positions.
        Fully ignored batches contribute nothing to these means, which
        are NaN if the entire epoch is ignored. The global
        regularizer and the pending activity penalties of this batch's forward
        (D-127) join the loss before scaling and backward, but not the history.

        Validation events surround evaluate() only inside train(). All
        on_validation_end handlers run even if a handler or evaluation fails.
        An exception interrupting an epoch skips on_epoch_end for that
        epoch and on_train_end for the run. A requested early stop runs both.

        Args:
            train_loader (iterable): Batches (X, y) with inputs (B, ...) and
                targets (B, ...) accepted by the loss and accuracy functions.
                Iterated once per epoch. The number of batches may be unknown.
            val_loader (iterable, optional): Batches for evaluate() after each
                epoch. Defaults to None, which disables validation.
            epochs (int): Total target across calls, default 1. No epochs run
                if this target has already been reached.
            train_amp (bool): Use autocast and loss scaling when available.
                Defaults to True. AMP is faster only on GPUs with Tensor Cores
                (Volta, compute capability 7.0, and newer) and for large matrix
                products with sizes divisible by 8. It is slower on Pascal
                (e.g. GTX 1060) and usually in small models, where the time
                Python needs to launch the extra kernels outweighs the gain.
            eval_amp (bool): Use autocast for validation when available.
                Defaults to True.

        Returns:
            None. Each completed epoch appends a record to `history`.
            The learning rate is captured before on_epoch_end hooks run.
            Named scores use metric.value() after all batches of each pass.
            Validation keys have a val_ prefix and are None without validation.

        Raises:
            TypeError: For a misplaced penalty, or an input that is not one
                floating-point Tensor or array when computing an input Jacobian.
            ValueError: If an epoch yields no batches, the gradient policy is
                unknown, or target shapes are incompatible with the predicted classes.
        """
        self.stop_training = False
        modules = self._training_scope()
        self._sync_schedulers()
        modules.train()
        if not hasattr(self, "history") or self.history is None:
            self.history = History()

        self._initialize_lazy_layers(train_loader)
        # Parameter penalties of lazy layers exist only after initialization.
        _check_penalty_roles(modules, self.regularizer)
        self._run_hooks("on_train_start")
        start_epoch = self.trained_epochs

        for epoch in range(start_epoch, epochs):
            self._epoch_running = True
            try:
                # ---------- Training ----------
                self._run_hooks("on_epoch_start", epoch=epoch)
                # Hooks may assign or replace schedulers. Without this step a new one would wait for
                # the next train() call or snapshot, so its rates would depend on saving (K-692).
                self._sync_schedulers()
                try:
                    total_batches = len(train_loader)
                except TypeError:
                    total_batches = None  # Streaming loaders may have no length.
                progress_bar = bar(total_batches, epoch, epochs)
                epoch_metrics = _EpochMetrics(self.metrics)

                # Epoch-level scheduler step
                self.scheduler_manager.step(epoch=epoch)

                i = None
                try:
                    for i, (X, y) in enumerate(train_loader):
                        self._run_hooks("on_batch_start", epoch=epoch, batch=i, X=X, y=y)

                        # A rejected group retries the same schedule index.
                        if self.grad_processor.accum_step == 0:
                            self.scheduler_manager.step(batch=self.trained_steps)

                        # Penalties of forwards without backward, e.g. an explicit
                        # initialization, must not reach this loss (D-135).
                        modules.pop_activity_penalties()

                        # Start a fresh leaf before building the graph. The loader
                        # may reuse its tensor, even across checkpoint replays.
                        reg = self.regularizer
                        if reg is not None and getattr(reg, "needs_input_grad", False):
                            _check_tracked_input(reg, X)
                            X = Tensor(X, dtype=X.dtype, requires_grad=True)

                        # Forward
                        with amp.autocast(enabled=train_amp):
                            if self.deep_supervision is None:
                                preds = self.model(X)
                            else:
                                preds, activations = self.model(X, return_activations=True, activations_mode='dict')
                            main_loss = self.loss_fn(preds, y)

                        if self.deep_supervision is not None:
                            # Compute deep supervision loss (already weighted inside)
                            ds_loss, ds_details = self.deep_supervision(activations, y, return_each_loss=True)
                            loss = main_loss + ds_loss
                        else:
                            loss = main_loss

                        batch_loss, acc, weight = self._batch_scores(preds, y, loss, epoch_metrics)

                        # Regularization
                        if reg is not None:
                            if getattr(reg, "needs_batch", False):
                                loss += _with_local_penalties(reg).batch_loss(
                                    self.model, X, y, preds, _batch_loss_fn(self.loss_fn, preds, y, main_loss)
                                )
                            elif isinstance(reg, InformationBottleneck):
                                # Called alone, it returns only the KL term of the model.
                                loss += _with_local_penalties(reg)(self.model)
                            else:
                                loss += reg(self.model)
                        # Output penalties of this forward, scaled with the loss (D-127).
                        for penalty in modules.pop_activity_penalties():
                            loss = loss + penalty

                        loss = amp.scale_loss(loss)

                        loss.backward()

                        self.grad_processor.accumulate()
                        if self.grad_processor.step_ready():
                            self._optimizer_step(modules)

                        progress_bar.update(i, acc, batch_loss, weight=1 if weight is None else weight)

                        self._run_hooks("on_batch_end", epoch=epoch, batch=i, loss=batch_loss, acc=acc)

                    if self.grad_processor.accum_step:
                        self._optimizer_step(modules)
                except BaseException:
                    # A retry must start clean even after Ctrl+C during backward.
                    self._clear_group(modules)
                    modules.pop_activity_penalties()
                    raise

                if i is None:
                    raise ValueError(
                        f"train_loader yielded no batches in epoch {epoch + 1}. "
                        "Provide a nonempty loader that can be iterated again each epoch."
                    )

                # ---------- Validation ----------
                scores = epoch_metrics.values()
                val_loss, val_acc = (None, None)
                if val_loader is not None:
                    with ExitStack() as cleanup:
                        # ExitStack unwinds in reverse. Preserve hook order even
                        # when an earlier handler raises before weights are restored.
                        for end in reversed(list(self._handlers("on_validation_end"))):
                            cleanup.callback(end, self, epoch=epoch)
                        self._run_hooks("on_validation_start", epoch=epoch)
                        if self.metrics:
                            validation = self.evaluate(val_loader, enable_amp=eval_amp, return_dict=True)
                            val_loss, val_acc = validation["loss"], validation["acc"]
                            scores.update({f"val_{name}": validation[name] for name in self.metrics})
                        else:
                            val_loss, val_acc = self.evaluate(val_loader, enable_amp=eval_amp)
                else:
                    scores.update({f"val_{name}": None for name in self.metrics})

                self.trained_epochs += 1
                progress_bar.finish(val_acc, val_loss, scores)
                metric = val_loss if val_loss is not None else progress_bar.epoch_avg_loss
                self.scheduler_manager.step(metric=metric)

                # A hook may mutate the optimizer's scalar array in place.
                rate = self.optimizer.learning_rate
                self.history.add(
                    epoch=epoch + 1,
                    loss=progress_bar.epoch_avg_loss,
                    acc=progress_bar.epoch_avg_acc,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    lr=rate.copy() if hasattr(rate, "copy") else rate,
                    time=progress_bar.epoch_time,
                    scale=amp.STATE.scaler.scale,
                    **scores,
                )
            finally:
                self._epoch_running = False

            # History counts completed epochs, events use zero-based indices.
            self._run_hooks("on_epoch_end", **dict(self.history.records[-1], epoch=epoch))
            if self.stop_training:
                break

        self._run_hooks("on_train_end")

    def evaluate(self, data_loader, enable_amp=True, *, return_dict=False):
        """Measure loss and accuracy without tracking gradients or updating weights.

        Both means weight batches by samples, or by counted positions when
        ignore_index is set. Both are NaN if all positions are ignored.
        Evaluation restores each module's previous training mode even
        if a batch raises an error.

        Args:
            data_loader (iterable): Nonempty stream of (X, y) batches with
                inputs (B, ...) and targets (B, ...). Batch sizes may differ.
            enable_amp (bool): Use autocast when available. Defaults to True.
                Evaluation does not scale the loss.
            return_dict (bool): Include configured metric scores by name
                alongside loss and acc in a dictionary. Defaults to False.

        Returns:
            tuple[float, float] or dict[str, float]: Mean loss and accuracy
            over counted positions, plus unprefixed scores in dictionary mode.

        Raises:
            ValueError: If target shapes are incompatible with predicted classes.
            ZeroDivisionError: If the loader yields no samples.
        """
        total_loss = 0.0
        total_correct = 0
        total_weight = 0
        weight = None
        metrics = _EpochMetrics(self.metrics if return_dict else {})

        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with backend.no_grad():
                for X, y in data_loader:
                    with amp.autocast(enabled=enable_amp):
                        preds = self.model(X)
                        loss = self.loss_fn(preds, y)
                    batch_loss, acc, weight = self._batch_scores(preds, y, loss, metrics)
                    if weight is None:
                        weight = len(y)
                    if weight:
                        total_loss += batch_loss * weight
                        total_correct += acc * weight
                        total_weight += weight
        finally:
            for module, training in modes:
                module.training = training

        if weight is None:
            raise ZeroDivisionError("Evaluation requires a nonempty loader.")
        mean_loss = total_loss / total_weight if total_weight else float("nan")
        mean_acc = total_correct / total_weight if total_weight else float("nan")
        if return_dict:
            return {"loss": mean_loss, "acc": mean_acc, **metrics.values()}
        return mean_loss, mean_acc
