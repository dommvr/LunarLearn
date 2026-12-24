from functools import partial
from numbers import Integral, Real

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
        """Return a snapshot without the target object.

        Returns:
            dict: Class name under _type, counters, settings and copies of
            arrays. Metric schedules also save the current target value
            because their next update is relative to it.

        Example:
            state = scheduler.state_dict()
        """
        out = {"_type": type(self).__name__}
        for name, value in vars(self).items():
            if name in ("target", "attr_name", "mode"):
                continue
            if backend.is_array(value):
                out[name] = value.copy()
            elif isinstance(value, np.generic):
                out[name] = value.item()
            elif isinstance(value, (int, float, str, bool)):
                out[name] = value
        if getattr(self, "requires_metric", False) is True:
            value = self.get_value()
            out["current_value"] = value.copy() if backend.is_array(value) else value
        return out

    def load_state_dict(self, state):
        """Restore a complete snapshot while keeping the configured target.

        Args:
            state (dict): Output of state_dict() for the same scheduler class.

        Raises:
            KeyError: Missing or unexpected fields.
            ValueError: Incompatible class, field type or array shape.

        Example:
            resumed.load_state_dict(scheduler.state_dict())
        """
        # Import lazily to avoid a cycle through the layer and optimizer packages.
        from lunarlearn.nn.module import _StateLoad

        plan = _StateLoad(strict=True)
        self._plan_load(plan, state, "")
        plan.finish()

    def _plan_load(self, plan, state, prefix):
        """Validate all fields before modifying either scheduler or target."""
        if not isinstance(state, dict):
            raise ValueError(f"Expected a scheduler dictionary at '{prefix.rstrip('.')}', got {state!r}")
        plan.check_copy(id(self), prefix.rstrip("."), state)
        expected = self.state_dict()
        plan.unexpected.extend(f"{prefix}{k}" for k in state if k not in expected)
        fields = {}
        for name, current in expected.items():
            path = prefix + name
            if name not in state:
                plan.missing.append(path)
                continue
            value = state[name]
            if name == "_type":
                if not isinstance(value, str) or value != current:
                    raise ValueError(f"Expected {current} at '{path}', got {value!r}")
            elif isinstance(current, dict):
                getattr(self, name)._plan_load(plan, value, path + ".")
            else:
                fields[name] = self._checked_value(current, value, path)
        plan.writes.append(partial(self._apply_state_dict, fields))

    @staticmethod
    def _checked_value(current, value, path):
        """Accept both scalar and zero-dimensional representations of a rate."""
        if isinstance(current, (str, bool)):
            if not isinstance(value, type(current)):
                raise ValueError(f"Expected {type(current).__name__} at '{path}', got {value!r}")
            return value
        if isinstance(current, Integral):
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise ValueError(f"Expected an integer at '{path}', got {value!r}")
            return value
        if backend.is_array(value):
            if value.dtype.kind not in "iuf":
                raise ValueError(f"Expected real values at '{path}', got {value!r}")
            shape = value.shape
        elif isinstance(value, Real) and not isinstance(value, bool):
            shape = ()
        else:
            raise ValueError(f"Expected a number at '{path}', got {value!r}")
        expected = current.shape if backend.is_array(current) else ()
        if shape != expected:
            raise ValueError(f"Expected shape {expected} at '{path}', got {shape}")
        if backend.is_array(current):
            return backend.to_device(value, backend.device_of(current)).astype(current.dtype, copy=True)
        return value.item() if backend.is_array(value) else value

    def _apply_state_dict(self, fields):
        for name, value in fields.items():
            if name == "current_value":
                setattr(self.target, self.attr_name, value)
            else:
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
        """Store a scalar as a Python float or an array of the active dtype."""
        if backend.is_array(self.get_value()):
            xp = backend.xp
            value = xp.array(new_value, dtype=backend.DTYPE)
        else:
            value = float(new_value)
        setattr(self.target, self.attr_name, value)
