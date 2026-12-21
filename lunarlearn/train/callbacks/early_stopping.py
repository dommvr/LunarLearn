import math
import warnings

from .callback import Callback


class EarlyStopping(Callback):
    """Stop after consecutive epochs without a significant improvement.

    NaN counts as a miss, including in the first epoch. Infinities compare
    normally. If every score is NaN, the final weights stay in place.
    With restoration enabled, best_weights holds a copy of the best model
    state. An exception interrupts training without restoring that snapshot,
    which remains available until the next train() call.

    Args:
        monitor (str): Metric name, default 'val_loss'.
        mode (str): 'min' (default) or 'max'.
        patience (int): Misses before stopping, default 5. Zero stops on
            the first miss.
        min_delta (float): Improvement must exceed this margin, default 0.
        restore_best_weights (bool): Restore the best model snapshot at
            train end, even without an early stop (default True).

    Raises:
        ValueError: If mode is unknown.
    """

    def __init__(self, monitor='val_loss', mode='min', patience=5, min_delta=0.0, restore_best_weights=True):
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best = None
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None

        if mode not in ['min', 'max']:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.monitor_op = (lambda a, b: a < b - self.min_delta) if mode == 'min' else (lambda a, b: a > b + self.min_delta)

    def on_train_start(self, trainer, **logs):
        """Start a fresh patience window for this train() call."""
        self.best = None
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None

    def on_epoch_end(self, trainer, **logs):
        """Track improvements and request a stop when patience runs out."""
        current = logs.get(self.monitor)
        if current is None:
            warnings.warn(f"EarlyStopping skipped missing metric {self.monitor!r}", stacklevel=2)
            return

        if not math.isnan(current) and (self.best is None or self.monitor_op(current, self.best)):
            self.best = current
            self.wait = 0
            if self.restore_best_weights:
                # Model snapshots already copy the arrays and leave the RNG alone.
                self.best_weights = trainer.model.state_dict()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = logs["epoch"]
                trainer.stop_training = True

    def on_train_end(self, trainer, **logs):
        """Restore the best model if a monitored value was available."""
        if self.restore_best_weights and self.best_weights is not None:
            trainer.model.load_state_dict(self.best_weights)
