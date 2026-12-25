from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from typing import Any
from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """Batch and accumulated metrics. Set expect_vector=True for class scores.

    Classification and regression accept Tensor, NumPy or CuPy inputs. A class
    result is (micro, macro, weighted, per_class), with three Python floats
    and a NumPy vector. Scalar metrics return a Python float.

    Without _statistics, update gives each compute call equal weight.
    For whole-dataset results define _statistics for one batch, _merge
    to combine states (elementwise addition by default), and _result
    to reduce the accumulated statistics to a score.
    """
    # Whether value() is a number or class scores that Metric can log for Trainer.
    _is_loggable = True

    def __init__(self, expect_vector=False):
        self.expect_vector = expect_vector
        self.reset()

    def __call__(self, *args, **kwargs) -> Any:
        """Evaluate one batch without changing accumulated statistics."""
        return self.compute(*args, **kwargs)

    @abstractmethod
    def compute(self, *args, **kwargs) -> Any:
        """Return the metric for one batch in the subclass input format."""
        raise NotImplementedError
    
    def update(self, preds, targets, **kwargs):
        """Accumulate predictions and targets and return the current batch result."""
        if self._statistics is not None:
            batch = self._statistics(preds, targets, **kwargs)
            result = self._result(*batch)
            self._state = batch if self._state is None else self._merge(self._state, batch)
            self.count += 1
            return result

        # Preserve compute-only metrics that have no aggregation rule of their own.
        result = self.compute(preds, targets, **kwargs)

        if self.expect_vector:
            micro_val, macro_val, weighted_val, per_class_val = result
            self.micro_total += micro_val
            self.macro_total += macro_val
            self.weighted_total += weighted_val

            if self.per_class_total is None:
                self.per_class_total = per_class_val.astype(float)
            else:
                self.per_class_total += per_class_val

        else:
            self.scalar_total += result

        self.count += 1
        return result
    
    _statistics = None

    def _merge(self, state, batch):
        return tuple(a + b for a, b in zip(state, batch, strict=True))

    def value(self):
        """Return the metric since reset, or 0.0 before the first update."""
        if self._state is not None:
            return self._result(*self._state)
        if self.count == 0:
            return 0.0
        
        if self.expect_vector:
            return (
                self.micro_total / self.count,
                self.macro_total / self.count,
                self.weighted_total / self.count,
                self.per_class_total / self.count
            )
        else:
            return self.scalar_total / self.count

    def reset(self):
        """Discard all accumulated batches.

        Assign fresh state objects instead of clearing containers in place.
        Trainer makes shallow copies that would otherwise share mutable state.
        """
        self._state = None
        self.micro_total = 0.0
        self.macro_total = 0.0
        self.weighted_total = 0.0
        self.scalar_total = 0.0
        self.per_class_total = None
        self.count = 0


class _BatchMetric(BaseMetric):
    def compute(self, preds, targets, **kwargs):
        """Score one batch of tensors or arrays without updating the running state."""
        return self._result(*self._statistics(preds, targets, **kwargs))


def _arrays(preds, targets):
    preds = preds.data if isinstance(preds, Tensor) else preds
    targets = targets.data if isinstance(targets, Tensor) else targets
    xp = backend.get_array_module(preds, targets)
    if preds.ndim not in (1, 2) or targets.ndim not in (1, 2) or len(preds) != len(targets):
        raise ValueError(f"Expected matching batches (N,) or (N, C), got {preds.shape} and {targets.shape}")
    return xp, preds, targets


class _RegressionMetric(_BatchMetric):
    def _statistics(self, preds, targets, **kwargs):
        xp, preds, targets = _arrays(preds, targets)
        # Accumulate in at least float32 to avoid half-precision overflow. Promote
        # integer data before subtraction to avoid unsigned wraparound.
        dtype = xp.result_type(preds.dtype, targets.dtype)
        if dtype.kind == "f":
            dtype = xp.result_type(dtype, xp.float32)
        else:
            dtype = xp.float64
        preds = preds.reshape(len(preds), -1).astype(dtype, copy=False)
        targets = targets.reshape(len(targets), -1).astype(dtype, copy=False)
        if preds.shape != targets.shape:
            raise ValueError(f"Expected matching regression shapes, got {preds.shape} and {targets.shape}")
        sums = self._sums(xp, preds - targets, targets)
        return len(targets), backend.to_device(sums, "cpu")
