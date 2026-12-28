"""Named epoch metrics for Trainer."""

from copy import copy

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.train.metrics.basemetric import BaseMetric


class Metric:
    """Select a scalar from an accumulated metric for Trainer logs.

    Args:
        metric (BaseMetric): Template reset on a fresh copy for each pass.
            Its value() determines aggregation across batches.
        average (str or None): Required for class scores. Choose 'micro'
            (pooled counts), 'macro' (class mean) or 'weighted' (support
            weighted). Leave as None for scalars, mAP and InceptionScoreSplit.
            The latter two log their first result, the overall score.
        transform (callable or None): Map detached predictions (B, ...) and
            targets (B, ...) to a tuple of positional update arguments.
            For classification with index targets, Trainer passes counted
            positions as (M, C) and (M,). Other inputs retain their shapes.
            For example, return five lists by image for MeanAveragePrecision.

    Raises:
        TypeError: If metric or transform has an incompatible type.
        ValueError: If average is missing, unknown or inapplicable, or if the
            metric returns a matrix (ConfusionMatrix).

    Example:
        >>> from lunarlearn.train.metrics import F1_score, Metric
        >>> metrics = {"f1": Metric(F1_score(), average="macro")}
    """

    def __init__(self, metric, average=None, transform=None):
        if not isinstance(metric, BaseMetric):
            raise TypeError(f"Expected a BaseMetric instance, got {type(metric).__name__}")
        if transform is not None and not callable(transform):
            raise TypeError(f"Expected a callable transform, got {transform!r}")
        if not metric._is_loggable:
            raise ValueError(
                f"{type(metric).__name__} returns a matrix, but Trainer logs one number per metric. "
                "Call its update() and value() yourself, e.g. in an evaluation loop."
            )
        averages = ("micro", "macro", "weighted")
        if metric.expect_vector and average not in averages:
            raise ValueError(f"Choose average from {averages} for class scores, got {average!r}")
        if not metric.expect_vector and average is not None:
            raise ValueError(f"Leave average=None for {type(metric).__name__}, got {average!r}")
        self.metric = metric
        self.average = average
        self.transform = transform
        self._index = averages.index(average) if average is not None else 0


def _configure_metrics(metrics):
    if metrics is None:
        return {}
    if not isinstance(metrics, dict):
        raise TypeError(f"Expected a dictionary of named metrics, got {type(metrics).__name__}")
    reserved = {"loss", "acc", "epoch", "lr", "time", "scale", "self", "event", "trainer"}
    configured = {}
    for name, spec in metrics.items():
        if not isinstance(name, str) or not name.strip() or name.startswith("val_") or name in reserved:
            raise ValueError(f"Use a nonempty, unreserved metric name without 'val_' prefix, got {name!r}")
        configured[name] = spec if isinstance(spec, Metric) else Metric(spec)
    return configured


class _EpochMetrics:
    """Keep evaluation independent even when called from a training hook."""

    def __init__(self, specs):
        self.specs = specs
        self.metrics = {}
        for name, spec in specs.items():
            metric = copy(spec.metric)
            metric.reset()
            self.metrics[name] = metric

    def update(self, preds, targets, axis=1, valid=None):
        """Accumulate one batch without retaining its computation graph."""
        if not self.metrics:
            return
        with backend.no_grad():
            if valid is not None or (preds.ndim > 2 and len(targets.shape) == preds.ndim - 1):
                # Move classes last so each retained position becomes one row.
                xp = backend.get_array_module(preds.data)
                rows = xp.moveaxis(preds.data, axis, -1)
                labels = targets.data if isinstance(targets, Tensor) else targets
                labels = backend.to_device(labels, preds.device)
                if valid is not None:
                    inputs = (Tensor._from_result(rows[valid]), Tensor._from_result(labels[valid]))
                else:
                    inputs = (Tensor(rows.reshape(-1, rows.shape[-1]), dtype=rows.dtype),
                              Tensor(labels.reshape(-1), dtype=labels.dtype))
            else:
                inputs = (preds.detach(), targets.detach() if isinstance(targets, Tensor) else targets)
            for name, metric in self.metrics.items():
                transform = self.specs[name].transform
                args = inputs if transform is None else transform(*inputs)
                if not isinstance(args, tuple):
                    raise TypeError(f"Metric {name!r} transform must return a tuple, got {type(args).__name__}")
                metric.update(*args)

    def values(self):
        """Return one Python float per name for the complete pass."""
        scores = {}
        with backend.no_grad():
            for name, metric in self.metrics.items():
                result = metric.value()
                if isinstance(result, tuple):
                    result = result[self.specs[name]._index]
                if getattr(result, "ndim", 0):
                    raise ValueError(f"Metric {name!r} must return a scalar score, got shape {result.shape}")
                scores[name] = float(result)
        return scores
