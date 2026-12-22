from copy import deepcopy
from functools import partial
from numbers import Integral, Real

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter
from lunarlearn.core.tensor.tensor import _check_state_shape


def _scope(owner):
    """Use the model's canonical paths even for temporarily frozen layers."""
    if owner is None:
        return []
    if isinstance(owner, Parameter):
        return [("self", owner)]
    return [(name, p) for name, p, _ in owner._named_parameter_members(include_non_trainable=True)]


def _counter(value, path):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"Expected an integer at '{path}', got {value!r}")
    return int(value)


def _copy_like(value, template):
    """Restore a private buffer on the destination device in its working precision."""
    return backend.to_device(value, backend.device_of(template)).astype(template.dtype, copy=True)


def _setting(name, value, current, path):
    if name == "enable_weight_decay":
        if not isinstance(value, bool):
            raise ValueError(f"Expected a bool at '{path}', got {value!r}")
        return value
    if name in ("t", "step_counter"):
        return _counter(value, path)
    if backend.is_array(value):
        if value.shape != () or value.dtype.kind not in "iuf":
            raise ValueError(f"Expected a real scalar at '{path}', got {value!r}")
    elif not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"Expected a real scalar at '{path}', got {value!r}")
    if backend.is_array(current):
        return _copy_like(value, current)
    return value.item() if backend.is_array(value) else value


def _load_entry(value, template, path):
    """Validate a parameter's entire state against its first-step layout."""
    if isinstance(template, dict):
        if not isinstance(value, dict):
            raise ValueError(f"Expected a state dict at '{path}', got {type(value).__name__}")
        for key in template.keys() - value.keys():
            raise ValueError(f"Missing optimizer buffer at '{path}.{key}'")
        for key in value.keys() - template.keys():
            raise ValueError(f"Unexpected optimizer buffer at '{path}.{key}'")
        return {k: _load_entry(value[k], item, f"{path}.{k}") for k, item in template.items()}
    if isinstance(template, list):
        # Shampoo keeps one matrix per non-singleton axis.
        if not isinstance(value, list) or len(value) != len(template):
            raise ValueError(f"Expected a list of {len(template)} items at '{path}'")
        return [_load_entry(value[i], item, f"{path}.{i}") for i, item in enumerate(template)]
    if template is None:
        if value is not None:
            raise ValueError(f"Expected None at '{path}', got {value!r}")
        return None
    if isinstance(template, int):
        return _counter(value, path)
    # NumPy arithmetic can turn a zero-dimensional buffer into a NumPy scalar.
    if not (backend.is_array(value) or isinstance(value, np.generic)) or value.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real array at '{path}', got {value!r}")
    _check_state_shape(value, template.shape, path)
    return _copy_like(value, template)


class BaseOptimizer(Stateful):
    """Manage a learning rate, optional decay and parameter-specific update state.

    Args:
        learning_rate (float): Base step size before parameter and layer overrides.
    """

    _saved_fields = ("learning_rate", "enable_weight_decay", "weight_decay", "t")

    def __init__(self, learning_rate):
        xp = backend.xp
        self.learning_rate = xp.array(learning_rate, dtype=backend.DTYPE)

        self.scheduler = None
        self.enable_weight_decay = False

    def state_dict(self, model=None):
        """Copy optimizer state using model parameter paths as keys.

        Args:
            model (Module or Parameter, optional): Owner of all updated parameters.
                May be omitted when there are no parameter buffers.

        Returns:
            dict: Optimizer type, learning rate, decay settings, applicable counters,
            optional scheduler and, for stateful optimizers, a mapping from names
            to buffers under `state`. Constructor options such as betas are excluded.

        Raises:
            ValueError: A parameter with state has no name in the supplied model.

        Example:
            saved = optimizer.state_dict(model)
        """
        if model is None and getattr(self, "state", None):
            raise ValueError("Parameter state requires a model. Use optimizer.state_dict(model).")
        return self._snapshot_state(model, strict=True)

    def _owned_state_dict(self, owner):
        """Only include buffers belonging to the attaching layer or parameter."""
        return self._snapshot_state(owner, strict=False)

    def _snapshot_state(self, owner, *, strict):
        out = {"_type": type(self).__name__}
        for name in self._saved_fields:
            if hasattr(self, name):
                out[name] = getattr(self, name)
        if hasattr(self, "state"):
            scope = _scope(owner)
            if strict:
                outside = self.state.keys() - {p for _, p in scope}
                if outside:
                    shapes = [p.shape for p in outside]
                    raise ValueError(f"{len(outside)} parameter(s) outside the model have state, shapes: {shapes}")
            out["state"] = {name: self.state[p] for name, p in scope if p in self.state}
        if self.scheduler is not None:
            out["scheduler"] = self.scheduler.state_dict()
        # Copy only after replacing live Parameter keys with paths.
        return deepcopy(out)

    def load_state_dict(self, state, model=None):
        """Restore named buffers and settings from an optimizer snapshot.

        Args:
            state (dict): Output of `state_dict` for the same optimizer class.
            model (Module or Parameter, optional): Destination for named buffers.
                Run a forward pass first to create lazy parameters. Parameters in
                this model without saved buffers lose their previous state.

        Raises:
            KeyError: Required state is missing or a key or parameter path is unknown.
            ValueError: The model is missing for nonempty buffers, the optimizer
                type differs, or a setting, buffer shape or entry is invalid.

        Example:
            new_optimizer.load_state_dict(saved, new_model)
        """
        from lunarlearn.nn.module import _StateLoad

        plan = _StateLoad(strict=True)
        self._plan_owned_load(plan, state, "", model)
        plan.finish()

    def _plan_owned_load(self, plan, state, prefix, owner):
        """Check settings and bind validated copies to the destination parameters."""
        kind = type(self).__name__
        path = prefix.rstrip(".") or kind
        if not isinstance(state, dict):
            raise ValueError(f"Expected an optimizer state dict at '{path}', got {type(state).__name__}")
        if state.get("_type", kind) != kind:
            raise ValueError(f"Expected {kind} at '{prefix}_type', got {state['_type']!r}")

        fields = [name for name in self._saved_fields if hasattr(self, name)]
        required = []
        if hasattr(self, "state"):
            required.append("state")
        if self.scheduler is not None:
            required.append("scheduler")
        allowed = {"_type", *fields, *required}
        plan.missing.extend(prefix + k for k in required if k not in state)
        plan.unexpected.extend(f"{prefix}{k}" for k in state if k not in allowed)
        settings = {
            k: _setting(k, state[k], getattr(self, k), prefix + k)
            for k in fields if k in state
        }
        plan.check_copy((id(self), "settings"), path, settings)

        params = {}
        entries = {}
        if "state" in required and "state" in state:
            saved = state["state"]
            if not isinstance(saved, dict):
                raise ValueError(f"Expected a dict at '{prefix}state', got {type(saved).__name__}")
            if saved and owner is None:
                raise ValueError("Parameter state requires a model. Use optimizer.load_state_dict(state, model).")
            params = dict(_scope(owner))
            for name, entry in saved.items():
                entry_path = f"{prefix}state.{name}"
                if name not in params:
                    plan.unexpected.append(entry_path)
                    plan.hint = " Run a forward pass on models with lazy layers before loading optimizer state."
                    continue
                param = params[name]
                xp = backend.get_array_module(param.data)
                template = self._init_state(param, xp.zeros_like(param.data))
                entries[param] = _load_entry(entry, template, entry_path)

        plan.writes.append(partial(self._apply_loaded_state, settings, params.values(), entries))
        if self.scheduler is not None and "scheduler" in state:
            self.scheduler._plan_load(plan, state["scheduler"], prefix + "scheduler.")

    def _apply_loaded_state(self, settings, params, entries):
        for name, value in settings.items():
            setattr(self, name, value)
        # Shared optimizers may also hold buffers from other owners.
        for param in params:
            if param in entries:
                self.state[param] = entries[param]
            else:
                self.state.pop(param, None)

    @staticmethod
    def _unit_reduce_axes(param):
        """Return axes within one output unit, or None for a scalar or vector.

        A bias of shape (out, 1) with unit_axes=() is a single vector.
        A dense (out, in) matrix reduces axis 1, its transpose axis 0.
        Grouped kernels (G, out, in, *k) keep axes (0, 1), transposed
        kernels (G, in, out, *k) keep (0, 2). Unmarked weights keep axis 0.
        """
        ndim = param.data.ndim
        if ndim <= 1 or param.unit_axes == ():
            return None
        units = param.unit_axes if param.unit_axes is not None else (0,)
        return tuple(axis for axis in range(ndim) if axis not in units)

    @staticmethod
    def _parameter_entries(params):
        """Unpack parameters and optional layer context without training filters."""
        for desc in params:
            if isinstance(desc, dict):
                param = desc["param"]
                layer = desc.get("layer", None)
            else:
                param = desc
                layer = None

            if isinstance(param, Parameter):
                yield param, layer

    def _iter_params(self, params):
        """Yield trainable parameters with gradients and optimizer overrides."""
        for param, layer in self._parameter_entries(params):
            if param.grad is None:
                continue

            # Skip frozen parameters
            if getattr(param, "frozen", False):
                continue
            if layer is not None and getattr(layer, "frozen", False):
                continue

            # Priority: per-param optimizer > per-layer optimizer > global optimizer
            custom_optim = param.optimizer or (layer.optimizer if layer else None)

            yield param, layer, custom_optim
    
    def _get_lr(self, param, layer=None):
        """Compute the effective learning rate without changing the configured rate.

        A parameter's base rate takes precedence over the layer's base rate,
        then the optimizer's rate. A non-default parameter scale overrides the
        layer scale. The default scale is 1.0.
        """
        if getattr(param, "base_lr", None) is not None:
            lr = param.base_lr
        elif layer is not None and getattr(layer, "base_lr", None) is not None:
            lr = layer.base_lr
        else:
            lr = self.learning_rate

        scale = getattr(param, "lr_scale", 1.0)
        if scale == 1.0 and layer is not None:
            scale = getattr(layer, "lr_scale", 1.0)

        return lr * scale
    
    def _get_weight_decay(self, param, layer=None):
        """Return the scaled parameter, layer or optimizer decay without changing weights."""
        if not self.enable_weight_decay:
            return 0.0
        for source in (param, layer):
            if getattr(source, "decay_exempt", False) or getattr(source, "frozen", False):
                return 0.0

        wd = 0.0
        # 1. Per-param setting
        if getattr(param, "weight_decay", None) is not None:
            wd = param.weight_decay

        # 2. Per-layer setting
        elif layer is not None and getattr(layer, "weight_decay", None) is not None:
            wd = layer.weight_decay

        # 3. Global optimizer default
        elif hasattr(self, "weight_decay"):
            wd = self.weight_decay

        # If no weight decay, bail out
        if wd == 0.0:
            return 0.0

        wd = wd * getattr(param, "weight_decay_scale", 1.0)
        if layer is not None:
            wd = wd * getattr(layer, "weight_decay_scale", 1.0)

        return wd

    def _apply_weight_decay(self, param, layer=None, lr=None):
        """Subtract lr * wd * weights in place before the gradient update."""
        wd = self._get_weight_decay(param, layer)
        if wd == 0.0:
            return

        # Resolve LR if not passed
        if lr is None:
            lr = self._get_lr(param, layer)

        # Decoupled weight decay update
        param.data -= lr * wd * param.data

    def _init_state(self, param, grad):
        """Return fresh buffers and counters for one parameter and its first gradient."""
        raise NotImplementedError

    def step(self, params):
        """Update parameters based on their gradients."""
        raise NotImplementedError

    def zero_grad(self, params):
        """Set every supplied gradient to None, even after tracking stops.

        Frozen parameters can still accumulate gradients during backward.
        Clear them too so the first update after thawing uses fresh gradients.

        Args:
            params (Iterable[Parameter | dict]): Parameters or descriptors
                from `Module.parameters(with_layer=True)`.
        """
        for param, _ in self._parameter_entries(params):
            param.zero_grad()
