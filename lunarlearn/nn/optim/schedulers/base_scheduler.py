import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful


class BaseScheduler(Stateful):
    """
        Universal base scheduler for optimizers, layers, etc.

        Args:
            target: Any object whose attribute should be scheduled
                    (e.g. optimizer, DropPath layer, etc.)
            attr_name (str): Name of the attribute to update (e.g. "learning_rate", "keep_prob")
            mode (str): 'epoch' or 'step'
    """
    def __init__(self, target, attr_name: str, mode='epoch'):
        self.target = target
        self.attr_name = attr_name
        self.mode = mode
        self.epoch = 0
        self.last_step = 0

        self.initial_value = getattr(target, attr_name)

    def state_dict(self):
        """Return a dictionary of scalar and array state without the target."""
        out = {
            "epoch": self.epoch,
            "last_step": self.last_step,
            "initial_value": self.initial_value
        }

        for k, v in self.__dict__.items():
            if k in ("target", "attr_name", "mode"):
                continue
            if isinstance(v, np.generic):
                out[k] = v.item()
            elif isinstance(v, (int, float, str, bool)) or backend.is_array(v):
                out[k] = v

        return out
    
    def load_state_dict(self, state):
        """Restore known scheduler fields from a state dictionary in place."""
        for name, value in state.items():
            if hasattr(self, name):
                setattr(self, name, value)
    
    def get_value(self):
        """Return the current value of the scheduled attribute."""
        return getattr(self.target, self.attr_name)
    
    def step(self, step=None):
        """Return the supplied zero-based index (int) or advance the active counter."""
        if self.mode == "epoch":
            self.epoch = step if step is not None else self.epoch + 1
            return self.epoch
        else:
            self.last_step = step if step is not None else self.last_step + 1
            return self.last_step

    @staticmethod
    def _warmup_progress(index, length):
        """Map zero-based warmup indices to 1/length, ..., 1."""
        return min((index + 1) / length, 1.0)

    @staticmethod
    def _decay_progress(index, start, end):
        """Return elapsed fraction from the peak through the final plateau."""
        if end <= start:
            return 1.0
        return min((index - start) / (end - start), 1.0)

    def set_new_value(self, new_value):
        """Store the new scalar on the target using the active backend dtype."""
        xp = backend.xp
        setattr(self.target, self.attr_name, xp.array(new_value, dtype=backend.DTYPE))