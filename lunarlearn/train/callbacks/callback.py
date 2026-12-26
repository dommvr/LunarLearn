class Callback:
    """Override selected training events. All methods receive the Trainer first.

    Events run after registered hooks in registration order. Epoch and batch
    indices start at zero. Set trainer.stop_training to finish the current
    epoch and run on_train_end.
    """

    def on_train_start(self, trainer, **logs):
        """Run once before the first epoch of each train() call."""

    def on_epoch_start(self, trainer, **logs):
        """Run before the epoch given by logs["epoch"]."""

    def on_batch_start(self, trainer, **logs):
        """Receive epoch, batch, inputs X and targets y before the forward pass."""

    def on_batch_end(self, trainer, **logs):
        """Receive epoch, batch, loss and acc for the completed batch."""

    def on_validation_start(self, trainer, **logs):
        """Run before train() validates the epoch given by logs["epoch"]."""

    def on_validation_end(self, trainer, **logs):
        """Clean up after validation, including a failed start or interrupted evaluation."""

    def on_epoch_end(self, trainer, **logs):
        """Receive the history record with a zero-based epoch index."""

    def on_train_end(self, trainer, **logs):
        """Run after normal completion or an early stop.

        An exception interrupting an epoch skips its on_epoch_end and
        the training run's on_train_end.
        """
