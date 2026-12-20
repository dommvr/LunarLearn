import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.container import ModuleList
from lunarlearn.train.scheduler_manager import SchedulerManager 
from lunarlearn.train.gradient_processor import GradientProcessor
from lunarlearn.utils.loggers import History
from lunarlearn.utils.bar import bar
from lunarlearn.train.utils import accuracy
from lunarlearn.amp import amp

class Trainer:
    """Train a classifier and record training and validation metrics by epoch.

    Args:
        model (Module): Maps inputs of shape (B, ...) to predictions of shape
            (B, C) for C classes or (B, 1) for binary classification.
        optimizer (BaseOptimizer): Updates the model's parameters.
        loss_fn (callable): Takes predictions and targets and returns a scalar
            Tensor containing the mean batch loss.

    Attributes:
        deep_supervision (DeepSupervision or None): Optional auxiliary heads.
            Assign before train() to optimize them jointly with the model.
        gradient_options (dict): Options for GradientProcessor, including
            accumulation_steps (default 1), clip_norm and clip_value (both
            disabled by default). Edit this dictionary in place. The processor
            holds a reference to it and cannot see a replacement dictionary.
        trained_steps (int): Completed optimizer updates across all train calls.
        trained_epochs (int): Number of completed epochs, initially zero.
        history (History or None): Epoch records, initialized on the first
            call to train().

    Example:
        >>> trainer = Trainer(model, optimizer, loss_fn)
        >>> trainer.gradient_options.update(accumulation_steps=2, clip_norm=2.0)
        >>> trainer.train(train_loader, val_loader, epochs=1)
        >>> trainer.train(train_loader, val_loader, epochs=2)  # One more epoch.
        >>> loss, acc = trainer.evaluate(test_loader)
    """

    def __init__(self, model, optimizer, loss_fn):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.deep_supervision = None
        self.regularizer = None
        self.normalizer = None
        self.history = None
        self.grads_logger = None

        self.scheduler_manager = SchedulerManager(model, optimizer)
        self.scheduler_manager.auto_register_all()

        # Initialize hooks dictionary
        self.hooks = {
            "on_epoch_start": [],
            "on_epoch_end": [],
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

        self.trained_epochs = 0
        self.trained_steps = 0
        
    def register_hook(self, event, func):
        """
        Register a hook function to a specific event.
        Args:
            event (str): one of 'on_epoch_start', 'on_epoch_end', 'on_batch_start', 'on_batch_end'
            func (callable): function to call. Signature: func(model, **kwargs)
        """
        if event not in self.hooks:
            raise ValueError(f"Unknown hook event '{event}'")
        self.hooks[event].append(func)

    def _run_hooks(self, event, **kwargs):
        for func in self.hooks.get(event, []):
            func(self, **kwargs)

    def register_callbacks(self, callbacks):
        if not isinstance(callbacks, list):
            callbacks = [callbacks]
        self.callbacks = callbacks

    def regularization(self, reg):
        """Attach a global regularizer (e.g., model.regularization(L1(1e-4)))."""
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
            self.trained_steps += 1
        self._clear_group(modules)

    def train(self, train_loader, val_loader=None, epochs=1, train_amp=True, eval_amp=True):
        """Train until the total number of completed epochs reaches `epochs`.

        Each batch contributes one backward pass. Gradients are averaged over
        the actual number of batches in each group, including a short final
        group. AMP uses one loss scale per group and unscales before clipping.
        With AMP, NaN or infinite gradients discard the entire group and update
        the scale regardless of nan_inf_policy. If training is interrupted,
        pending gradients are discarded and completed steps stand. Training loss
        and accuracy in history are arithmetic means of batch values, so a
        smaller last batch has the same weight as a full batch.

        Args:
            train_loader (iterable): Batches (X, y) with inputs (B, ...) and
                targets (B, ...) accepted by the loss and accuracy functions.
                Iterated once per epoch. The number of batches may be unknown.
            val_loader (iterable, optional): Batches for evaluate() after each
                epoch. Defaults to None, which disables validation.
            epochs (int): Total target across calls, default 1. No epochs run
                if this target has already been reached.
            train_amp (bool): Use autocast and loss scaling when available.
                Defaults to True.
            eval_amp (bool): Use autocast for validation when available.
                Defaults to True.

        Returns:
            None. Each completed epoch appends a record to `history`.

        Raises:
            ValueError: If an epoch yields no batches, the gradient policy is
                unknown, or target shapes are incompatible with the predicted classes.
        """
        modules = self.model
        if self.deep_supervision is not None:
            # Keep one parameter tree for unscaling, clipping, stepping and clearing.
            modules = ModuleList([self.model, self.deep_supervision])
            for classifier in self.deep_supervision.classifiers:
                self.scheduler_manager.register(classifier.scheduler)
            self.scheduler_manager.register(self.deep_supervision.global_scheduler)
        modules.train()
        if not hasattr(self, "history") or self.history is None:
            self.history = History()

        start_epoch = self.trained_epochs

        for epoch in range(start_epoch, epochs):
            # ---------- Training ----------
            self._run_hooks("on_epoch_start", epoch=epoch)
            epoch_loss = 0.0
            try:
                total_batches = len(train_loader)
            except TypeError:
                total_batches = None  # Streaming loaders may have no length.
            progress_bar = bar(total_batches, epoch, epochs)

            # Epoch-level scheduler step
            self.scheduler_manager.step(epoch=epoch)

            i = None
            try:
                for i, (X, y) in enumerate(train_loader):
                    self._run_hooks("on_batch_start", epoch=epoch, batch=i, X=X, y=y)

                    # A rejected group retries the same schedule index.
                    if self.grad_processor.accum_step == 0:
                        self.scheduler_manager.step(batch=self.trained_steps)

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

                    acc = accuracy(preds, y)

                    batch_loss = loss.data.item()

                    # Regularization
                    if self.regularizer is not None:
                        loss += self.regularizer(self.model)

                    loss = amp.scale_loss(loss)

                    loss.backward()

                    self.grad_processor.accumulate()
                    if self.grad_processor.step_ready():
                        self._optimizer_step(modules)

                    epoch_loss += batch_loss

                    progress_bar.update(i, acc, batch_loss)

                    for cb in self.callbacks:
                        cb.on_batch_end(epoch, i, modules.parameters(), batch_loss, acc)

                    self._run_hooks("on_batch_end", epoch=epoch, batch=i, loss=batch_loss, acc=acc)

                if self.grad_processor.accum_step:
                    self._optimizer_step(modules)
            except BaseException:
                # A retry must start clean even after Ctrl+C during backward.
                self._clear_group(modules)
                raise

            if i is None:
                raise ValueError(
                    f"train_loader yielded no batches in epoch {epoch + 1}. "
                    "Provide a nonempty loader that can be iterated again each epoch."
                )

            # ---------- Validation ----------
            val_loss, val_acc = (None, None)
            if val_loader is not None:
                val_loss, val_acc = self.evaluate(val_loader, enable_amp=eval_amp)

            self.trained_epochs += 1
            progress_bar.finish(val_acc, val_loss)
            metric = val_loss if val_loss is not None else progress_bar.epoch_avg_loss
            self.scheduler_manager.step(metric=metric)

            # History logging
            self.history.add(
                epoch=epoch + 1,
                loss=progress_bar.epoch_avg_loss,
                acc=progress_bar.epoch_avg_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                lr=self.optimizer.learning_rate,
                time=progress_bar.epoch_time,
                scale=amp.STATE.scaler.scale
            )

            self._run_hooks("on_epoch_end", epoch=epoch, val_loss=val_loss, val_acc=val_acc)

            # ---------- Callbacks ----------
            for cb in self.callbacks:
                    cb.on_epoch_end(epoch, i, modules.parameters(), epoch_loss, acc)

    def evaluate(self, data_loader, enable_amp=True):
        """Measure loss and accuracy without tracking gradients or updating weights.

        Both means weight each batch by its sample count. Evaluation restores
        each module's previous training mode even if a batch raises an error.

        Args:
            data_loader (iterable): Nonempty stream of (X, y) batches with
                inputs (B, ...) and targets (B, ...). Batch sizes may differ.
            enable_amp (bool): Use autocast when available. Defaults to True.
                Evaluation does not scale the loss.

        Returns:
            tuple[float, float]: Mean loss and accuracy over all samples.

        Raises:
            ValueError: If target shapes are incompatible with predicted classes.
            ZeroDivisionError: If the loader yields no samples.
        """
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with backend.no_grad():
                for X, y in data_loader:
                    with amp.autocast(enabled=enable_amp):
                        preds = self.model(X)
                        loss = self.loss_fn(preds, y)
                    batch_size = len(y)
                    total_loss += loss.data.item() * batch_size
                    total_correct += accuracy(preds, y) * batch_size
                    total_samples += batch_size
        finally:
            for module, training in modes:
                module.training = training

        mean_loss = total_loss / total_samples
        mean_acc = total_correct / total_samples
        return mean_loss, mean_acc
