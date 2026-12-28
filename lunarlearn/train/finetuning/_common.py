from contextlib import contextmanager

from lunarlearn.nn.layers.base_layer import BaseLayer


@contextmanager
def _freeze_base(model, method):
    """Validate targets before freezing, so rejected requests leave the model usable."""
    if method in getattr(model, "_finetuning_methods", ()):
        raise ValueError(f"{method} has already been applied to this model")
    named = model.named_parameters()
    if not named or any(isinstance(m, BaseLayer) and m._awaiting_initialization() for m in model.modules()):
        raise RuntimeError(f"{method} needs initialized weights. Run a forward pass through all layers first.")
    yield named
    model.freeze()
    model._finetuning_methods = (*getattr(model, "_finetuning_methods", ()), method)
