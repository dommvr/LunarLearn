import math
import warnings

from .callback import Callback
from lunarlearn.utils.state_file import load, save


class ModelCheckpoint(Callback):
    """Save a complete Trainer snapshot to an NPZ file between epochs.

    Each save after GPU use reseeds CuPy. Resuming reproduces the stream
    after that save, which can differ from training without checkpoints.
    To resume, call trainer.load_state_dict(lunarlearn.load(filepath)).

    In best-only mode, NaN never triggers a save or changes best. Periodic
    saves ignore the metric. The same callback retains best across train()
    calls, but the file omits it. After resuming in a new process, the first
    non-NaN score overwrites the previous file even if it is worse.

    Args:
        filepath (str or Path): Destination overwritten on each save.
        monitor (str): Metric name, default 'val_loss'.
        mode (str): 'min' (default) or 'max'.
        save_best_only (bool): Save only strict improvements (default True).
        period (int): Save every period epochs in periodic mode, default 1.

    Raises:
        ValueError: If mode is unknown or period is not positive.
    """

    def __init__(self, filepath, monitor='val_loss', mode='min', save_best_only=True, period=1):
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        if period <= 0:
            raise ValueError(f"period must be positive, got {period}")
        self.period = period
        self.best = None
        self.epochs_since_last_save = 0

        if mode not in ['min', 'max']:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.monitor_op = (lambda a, b: a < b) if mode == 'min' else (lambda a, b: a > b)

    def on_epoch_end(self, trainer, **logs):
        """Save on improvement or at the configured interval, never both."""
        if self.save_best_only:
            current = logs.get(self.monitor)
            if current is None:
                warnings.warn(f"ModelCheckpoint skipped missing metric {self.monitor!r}", stacklevel=2)
                return
            if math.isnan(current) or (self.best is not None and not self.monitor_op(current, self.best)):
                return
            self.best = current
        else:
            self.epochs_since_last_save += 1
            if self.epochs_since_last_save < self.period:
                return
            self.epochs_since_last_save = 0

        save(trainer, self.filepath)

    @staticmethod
    def load(filepath, model):
        """Load model weights from a checkpoint and return completed epochs.

        Args:
            filepath (str or Path): NPZ file written by this callback.
            model (Module): Matching model to restore in place.

        Returns:
            int: Number of epochs completed at the time of saving.
        """
        state = load(filepath)
        model.load_state_dict(state["model"])
        return state["trained_epochs"]
