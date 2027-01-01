from contextlib import contextmanager
from functools import partial
from math import prod

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.stateful import Stateful


_BIAS_NAMES = {
    "b", "bias", "bq", "bk", "bv", "bxh", "bhh", "bi", "bf", "bo", "bg",
    "ubi", "ubf", "ubo", "ubg",
    "bz_ih", "br_ih", "bh_ih", "bz_hh", "br_hh", "bh_hh",
}


def _trainable_params(model, with_layer):
    """Select the coordinates of the loss gradient, including trainable biases."""
    params = []
    for entry in model.parameters(with_layer=with_layer):
        layer = entry.get("layer") if isinstance(entry, dict) else None
        p = entry["param"] if isinstance(entry, dict) else entry
        if p.requires_grad and not getattr(p, "frozen", False) and not getattr(layer, "frozen", False):
            params.append(p)
    return params


def _unit_axes(param):
    """Return axes identifying output units and axes within each unit."""
    ndim = len(param.shape)
    units = getattr(param, "unit_axes", None)
    if units is None:
        units = (0,) if ndim > 1 else ()
    return units, tuple(i for i in range(ndim) if i not in units)


def _unit_matrix(param):
    """Arrange a weight as (output units, weights per unit), preserving autograd."""
    units, remaining = _unit_axes(param)
    rows = prod(param.shape[i] for i in units)
    order = units + remaining
    if order != tuple(range(len(param.shape))):
        param = ops.transpose(param, axes=order)
    return ops.reshape(param, (rows, -1))


class BaseRegularizer(Stateful):
    """
    Combine differentiable penalties over trainable parameters.

    Args:
        combine_mode (str): Local penalties replace global ones ('override',
            the default) or accumulate with them ('additive').

    Raises:
        ValueError: If combine_mode is unknown.

    Matrix penalties use one row per output unit. Dense(out, in) weights
    keep axis 0, transposed Dense weights keep axis 1, and Conv2D kernels
    (groups, out/group, in/group, height, width) keep axes (0, 1).
    For unmarked weights of rank two or higher, axis 0 indexes units
    and reductions span all other axes. An unmarked scalar or vector
    forms one unit, as does any weight with empty unit_axes.

    Methods:
        __call__(model):
            Compute total regularization loss across all model parameters.
        loss(param):
            Compute regularization loss for a single parameter tensor.
    """
    # Class attributes keep the dispatch policy out of saved hyperparameters.
    needs_batch = False
    needs_input_grad = False

    @property
    def _batch_penalty_name(self):
        """Return the name used in errors about missing batch data."""
        return type(self).__name__

    def __init_subclass__(cls, **kwargs):
        """Suspend autocast once per loss override, including direct calls."""
        super().__init_subclass__(**kwargs)
        if "loss" in cls.__dict__:
            cls.loss = amp._suspend_casting()(cls.loss)

    def __init__(self, combine_mode="override"):
        if combine_mode not in ["override", "additive"]:
            raise ValueError("combine_mode must be 'override' or 'additive'")
        self.combine_mode = combine_mode

    def _state_items(self):
        for name, value in vars(self).items():
            if isinstance(value, (BaseRegularizer, int, float, str, bool)) or backend.is_array(value):
                yield name, value
            elif isinstance(value, list) and all(isinstance(r, BaseRegularizer) for r in value):
                yield name, value

    def state_dict(self):
        """Return flat settings and nested, typed states for component penalties.

        Only children carry type tags so simple penalties retain their original
        format. List order distinguishes repeated terms of the same type.
        """
        out = {}
        for name, value in self._state_items():
            if isinstance(value, BaseRegularizer):
                out[name] = value._component_state()
            elif isinstance(value, list):
                out[name] = [r._component_state() for r in value]
            else:
                out[name] = value
        return out

    def _component_state(self):
        return {"_type": type(self).__name__, **self.state_dict()}

    def load_state_dict(self, state):
        """Restore settings from a dict, retaining children for legacy mode-only states.

        Raises:
            ValueError: A component has a different type, position or structure.
                Validation precedes all changes.
        """
        from lunarlearn.nn.module import _StateLoad

        plan = _StateLoad(strict=True)
        self._plan_load(plan, state, "")
        plan.finish()

    def _plan_load(self, plan, state, prefix):
        """Check child identities before scheduling any setting changes."""
        path = prefix.rstrip(".") or type(self).__name__
        if not isinstance(state, dict):
            raise ValueError(f"Expected a penalty state dict at '{path}'")
        if "_type" in state and state["_type"] != type(self).__name__:
            raise ValueError(f"Expected {type(self).__name__} at '{path}', got {state['_type']}")
        state = {k: v for k, v in state.items() if k != "_type"}
        plan.check_copy(id(self), path, state)
        fields = dict(self._state_items())
        for name in state.keys() - fields.keys():
            raise ValueError(f"Unexpected penalty field at '{prefix}{name}'")
        legacy = state.keys() == {"combine_mode"}
        for name, current in fields.items():
            key = prefix + name
            if name not in state:
                if isinstance(current, (list, BaseRegularizer)) and not legacy:
                    raise ValueError(f"Missing component at '{key}'")
                continue
            value = state[name]
            if isinstance(current, list):
                if not isinstance(value, list) or len(value) != len(current):
                    raise ValueError(f"Expected {len(current)} components at '{key}'")
                for i, (child, saved) in enumerate(zip(current, value, strict=True)):
                    child._plan_component(plan, saved, f"{key}.{i}")
            elif isinstance(current, BaseRegularizer):
                current._plan_component(plan, value, key)
            else:
                if isinstance(current, (int, float)) and not isinstance(value, (int, float)):
                    raise ValueError(f"Expected a numeric setting at '{key}', got {value!r}")
                if isinstance(value, (dict, list)) or (
                    name == "combine_mode" and value not in ("override", "additive")
                ):
                    raise ValueError(f"Invalid penalty setting at '{key}': {value!r}")
                plan.writes.append(partial(setattr, self, name, value))

    def _plan_component(self, plan, state, path):
        if not isinstance(state, dict) or "_type" not in state:
            raise ValueError(f"Missing component type at '{path}'")
        self._plan_load(plan, state, path + ".")

    def _regularizers(self, model):
        """Yield active (parameter, regularizer) pairs in model order."""
        if hasattr(model, "named_parameters"):
            parameters = model.named_parameters(with_layer=True)
        else:
            parameters = (("", desc) for desc in model.parameters(with_layer=True))

        for name, desc in parameters:
            p = desc["param"]
            layer = desc.get("layer")
            if not p.requires_grad or getattr(p, "frozen", False) or getattr(layer, "frozen", False):
                continue

            local = getattr(p, "regularizer", None)
            layer_reg = getattr(layer, "regularizer", None)
            if self.combine_mode == "override":
                if local is not None:
                    yield p, local
                    continue
                if layer_reg is not None:
                    yield p, layer_reg
                    continue

            is_bias = name.rsplit(".", 1)[-1] in _BIAS_NAMES or p is getattr(layer, "b", None)
            exempt = getattr(p, "decay_exempt", False) or getattr(layer, "decay_exempt", False)
            if not is_bias and not exempt:
                yield p, self
            if layer_reg is not None:
                yield p, layer_reg
            if local is not None:
                yield p, local

    def __call__(self, model):
        """Return a scalar Tensor for a model, suspending autocast for the penalty.

        Weight penalties use the master precision even inside an AMP forward
        pass. Model-level terms such as KL use the supplied latent statistics.
        InformationBottleneck raises ValueError if either statistic is missing.

        Global penalties skip decay_exempt parameters and layers. Biases are
        identified by the layer's b attribute or the final parameter name
        (b, bias, attention offsets bq, bk, bv and bo, or recurrent gate
        biases such as bxh, bi and bz_ih), regardless of rank. Explicit
        local penalties still apply to these exclusions.
        In override mode parameter settings take precedence over layer settings,
        then global settings. Additive mode sums all applicable penalties.
        """
        with amp._suspend_casting():
            return self._model_loss(model)

    def _model_loss(self, model):
        """Sum weight penalties under the precision policy of __call__."""
        total = None
        for param, regularizer in self._regularizers(model):
            value = regularizer.loss(param)
            total = value if total is None else total + value
        return Tensor(0.0, requires_grad=False) if total is None else total

    def _project_model(self, model):
        """Apply active constraints in place after a successful optimizer step."""
        for param, regularizer in self._regularizers(model):
            project = getattr(regularizer, "project", None)
            if project is not None:
                project(param)

    def loss(self, param):
        """Return a scalar Tensor for one parameter of arbitrary shape.

        Subclass weight penalties use master weights even when loss is
        called directly inside autocast. The base penalty is zero.
        """
        return Tensor(0.0)

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return the penalty for one training forward of a layer (D-127).

        BaseLayer.__call__ calls this method on ``layer.activity_regularizer``
        right after the forward pass, in training mode with gradients enabled.

        Args:
            output (Tensor): Output of the layer, after its activation.
            inputs: First positional input of the layer call.
            layer (BaseLayer): The layer that produced ``output``.
            *args, **kwargs: Remaining arguments of the layer call, passed
                only when the call has any (D-136).

        Returns:
            Tensor: Scalar penalty connected to the graph of ``output``.

        Raises:
            TypeError: Always for weight penalties, which belong in
                ``layer.regularizer`` or ``Trainer.regularization``.
        """
        raise TypeError(
            f"{type(self).__name__} penalizes weights, not layer outputs. "
            "Set it as layer.regularizer or pass it to Trainer.regularization()."
        )

    def __add__(self, other):
        from lunarlearn.nn.regularizers.composite import CompositeRegularizer
        return CompositeRegularizer([self, other])

    def __or__(self, other):
        return self.__add__(other)


@contextmanager
def _master_precision(outputs):
    """Yield layer outputs in master precision and suspend autocast for a penalty formula.

    Backward multiplies the gradient of lam * mean(...) by the loss scale
    S = 65536, which is infinite in float16 (K-955). Suspending autocast alone
    would leave a half output in float16, where A² overflows for |A| > 255.
    Outside autocast the outputs keep their dtype.

    Args:
        outputs (Tensor | tuple[Tensor, ...]): Layer outputs used by the formula.
    """
    if amp.STATE.enabled:
        outputs = amp._walk_and_cast(outputs, backend.DTYPE, {})
    with amp._suspend_casting():
        yield outputs


class ActivityRegularizer(BaseRegularizer):
    """
    Base for penalties on layer outputs, set as ``layer.activity_regularizer`` (D-127).

    The layer computes the penalty once per training forward pass with
    gradients enabled, from its own output, and keeps it until
    ``Module.pop_activity_penalties()`` collects it. Trainer adds the sum of
    these penalties to the loss before backward, together with the global
    weight regularizer. No penalty arises in evaluation mode or in no_grad().

    Subclasses implement ``activity_loss(output, inputs, layer, *args, **kwargs)``.
    ``inputs`` is the first positional input of the layer call, and the
    remaining call arguments (for example ``initial_state`` of a recurrent
    layer) follow only when the call has any (D-136). A subclass with the
    older signature ``activity_loss(output, inputs, layer)`` keeps working on
    layers called with the input alone. Penalties that may run on layers
    with extra arguments should accept and ignore them, like Activity, or
    use them, like Noise in 'consistency' mode, which repeats the call.

    During the second forward pass of ``Noise(mode="consistency")`` no layer
    collects a penalty, so penalties of child layers count once per call.

    The layer calls ``activity_loss`` inside the caller's autocast. The built-in
    penalties convert the output to master precision and evaluate their formula
    without autocast, because the AMP loss scale can overflow float16 gradients
    of a scalar penalty (D-236). Own subclasses should do the same with
    ``output.astype(backend.DTYPE)`` inside ``amp.autocast(enabled=False)``.

    They are not weight penalties: ``loss`` and ``__call__`` raise TypeError
    instead of returning a silent zero.
    """
    def loss(self, param):
        """Raise TypeError: output penalties do not apply to single weights."""
        raise TypeError(self._misuse_message())

    def __call__(self, model):
        """Raise TypeError: output penalties are not global model penalties."""
        raise TypeError(self._misuse_message())

    def _misuse_message(self):
        return (
            f"{type(self).__name__} penalizes layer outputs. Set it as "
            "layer.activity_regularizer instead of layer.regularizer or Trainer.regularization()."
        )

    def activity_loss(self, output, inputs, layer, *args, **kwargs):
        """Return a scalar penalty for the layer output. See BaseRegularizer.activity_loss."""
        raise NotImplementedError


def _penalty_terms(penalty):
    """Return the terms of a sum, also of nested sums, or the penalty itself."""
    from lunarlearn.nn.regularizers.composite import CompositeRegularizer

    if isinstance(penalty, CompositeRegularizer):
        return [term for part in penalty.regularizers for term in _penalty_terms(part)]
    return [] if penalty is None else [penalty]


def _check_penalty_roles(model, global_penalty=None):
    """Reject penalties set in a place where they cannot work (D-136, D-288).

    ``layer.regularizer`` and ``param.regularizer`` are evaluated only for
    weights and only through a global penalty. An output, batch or latent
    penalty placed there would otherwise be ignored without an error, or fail
    in the middle of a step. The check therefore visits every module, also
    without weights, every parameter and every term of a sum. Trainer.train
    calls it once lazy layers have created their parameters, before
    on_train_start, with or without a global penalty.

    Args:
        model (Module): Model whose modules and parameters are checked.
        global_penalty (callable, optional): Penalty of the whole model. An
            output penalty in it is an error even if local penalties
            override it for every weight. Default is None.

    Raises:
        TypeError: For a misplaced penalty, naming its class and place.
    """
    for term in _penalty_terms(global_penalty):
        if isinstance(term, ActivityRegularizer):
            raise TypeError(f"{term._misuse_message()} Found in the global penalty.")

    parameters = model._named_parameter_members(include_non_trainable=True)
    owners = [(f"parameter '{name}'", param) for name, param, _ in parameters]
    for name, module in model.named_modules():
        kind = type(module).__name__
        owners.append((f"{kind} '{name}'" if name else f"the model ({kind})", module))

    for place, owner in owners:
        for term in _penalty_terms(getattr(owner, "regularizer", None)):
            if getattr(term, "needs_batch", False):
                message = f"{type(term).__name__} needs a batch. Use Trainer.regularization()."
            elif hasattr(term, "_misuse_message"):
                message = term._misuse_message()
            else:
                continue
            raise TypeError(f"{message} Found as the regularizer of {place}.")
