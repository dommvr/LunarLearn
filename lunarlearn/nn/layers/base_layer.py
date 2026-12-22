from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from reprlib import recursive_repr

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter
from lunarlearn.core.tensor.tensor import Tensor, _checkpoint_scope
from lunarlearn.nn.module import Module, _contains_model_members, _snapshot, _StateLoad


def _has_state(value):
    if isinstance(value, (list, tuple)):
        return any(_has_state(item) for item in value)
    return isinstance(value, Stateful) or backend.is_array(value)


def _recomputing_checkpoint():
    """Return True while backward recomputes a checkpointed segment.

    Recomputation repeats a forward pass whose loss already exists, so a
    penalty created there could never be added to it (D-136). The forward
    pass of a checkpoint nested in a recomputation is part of it and shares
    its list of tensors (see _CheckpointScope).
    """
    scope = _checkpoint_scope.get()
    return scope is not None and (scope.recomputing or scope._tensors is not None)


# False while an activity regularizer runs an auxiliary forward pass of its
# layer (the second pass of Noise consistency, D-136). A context variable keeps
# the setting local to the current thread and restores it on exit.
_collecting_penalties = ContextVar("collecting_activity_penalties", default=True)


@contextmanager
def _activity_penalties_paused():
    """Run a block in which BaseLayer.__call__ collects no activity penalties.

    The block keeps gradients and training mode. Penalties of layers called
    inside it were already collected by the first forward pass, so they are
    not added a second time (D-136). The previous setting returns even if the
    block raises.
    """
    token = _collecting_penalties.set(False)
    try:
        yield
    finally:
        _collecting_penalties.reset(token)


class BaseLayer(Module):
    """
    Base for layers with optional trainable parameters and lazy initialization.

    Subclasses implement ``initialize(input_shape)`` (called by ``forward`` on
    the first input when the weights do not exist yet) and ``forward(x)``.
    Calling the layer runs ``forward`` and then the activity penalty below.

    Parameters
    ----------
    trainable : bool, optional
        Whether parameter collection includes this layer. Default is False.

    Attributes
    ----------
    regularizer : BaseRegularizer or None
        Weight penalty for the parameters of this layer, applied through
        ``Trainer.regularization`` (see BaseRegularizer). Default is None.
    activity_regularizer : ActivityRegularizer or None
        Penalty on the output of this layer (D-127), for example
        ``Activity(1e-3, mode="l1")``. Default is None. In training mode
        with gradients enabled, each call computes
        ``activity_regularizer.activity_loss(output, x, layer)`` right after
        the forward pass and keeps only the scalar penalty, not the output.
        Remaining call arguments follow as ``*args, **kwargs`` when the
        layer receives any (D-136). During the second forward pass of
        ``Noise(mode="consistency")`` no layer collects a penalty.
        ``Module.pop_activity_penalties()`` returns and clears the pending
        penalties, and Trainer adds their sum to the loss before backward.
        Evaluation mode and ``no_grad()`` compute no penalty. Inside a
        checkpointed segment (``checkpoint`` or ``CheckpointBlock``) a
        training call with gradients raises ``NotImplementedError`` before
        the forward pass, and recomputation during backward adds no penalty
        (D-136). A penalty on the ``CheckpointBlock`` itself works.
    frozen : bool
        Skip optimizer updates and weight decay of this layer (D-126).
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        initialize = cls.__dict__.get("initialize")
        if initialize is None:
            return

        @wraps(initialize)
        def initialize_with_state(self, *args, **kwargs):
            # A subclass may call super().initialize() before creating its own weights.
            if getattr(self, "_initializing", False):
                return initialize(self, *args, **kwargs)

            self._initializing = True
            try:
                return self._run_with_pending_state(partial(initialize, self), *args, **kwargs)
            finally:
                vars(self).pop("_initializing", None)

        cls.initialize = initialize_with_state

    def __init__(self, trainable: bool = False):
        super().__init__()
        self.trainable = trainable
        self._initialized = False
        
        # Parameters
        self.W, self.b = None, None

        # Forward-pass cache
        self.A, self.Z, self.D = None, None, None

        # Shape/hyperparameters
        self.nodes = None
        self.shape, self.input_shape, self.output_shape = None, None, None
        self.kernel_size, self.filters = None, None
        self.strides, self.padding = None, None
        self.n_C, self.n_H, self.n_W = None, None, None

        # Config
        self.activation, self.w_init = None, None
        self.uniform, self.gain, self.keep_prob = None, None, None

        # LR tricks
        self.lr_scale = 1.0
        self.base_lr = None
        self.optimizer = None
        self.scheduler = None

        self.frozen = False

        self.param_settings = {}

        # Hook system
        self.hooks = {}
        self.custom_hook_metrics = []

        self.regularizer = None
        self.activity_regularizer = None
        # Penalties of training forwards not yet collected by pop_activity_penalties (D-135).
        self._activity_penalties = []
        self.weight_decay = None
        self.weight_decay_scale = 1.0
        self.decay_exempt = False

        self._state_fields = [
            "training",
            "lr_scale",
            "base_lr",
            "frozen",
            "weight_decay",
            "weight_decay_scale",
            "decay_exempt"
        ]

    def _awaiting_initialization(self):
        return type(self).initialize is not BaseLayer.initialize and not self._initialized

    def is_initialized(self):
        """Return True if initialization is complete and this layer owns parameters.

        A successful forward can finish lazy initialization without creating
        parameters. Layers with only buffers or parameters in child modules
        still return False.
        """
        if self._awaiting_initialization():
            return False
        return any(isinstance(value, Parameter) for _, value in self._named_members())

    def _parameter_layer(self):
        return self

    def _named_state_items(self):
        for name, value in vars(self).items():
            # Pending penalties are graph nodes of one forward pass, not state.
            if name != "_activity_penalties" and _has_state(value):
                yield name, value

        for name in self._state_fields:
            value = getattr(self, name, None)
            if value is not None and not _has_state(value):
                yield name, value

    def _plan_load(self, plan, state, prefix):
        if self._child_sequence_name:
            return super()._plan_load(plan, state, prefix)

        current = dict(self._named_state_items())
        for name in self._state_fields:
            current.setdefault(name, getattr(self, name, None))

        lazy = self._awaiting_initialization()
        pending = {}
        for name, value in list(state.items()):
            if name in current or getattr(self, name, None) is not None:
                continue
            # Initializers can create parameters and buffers without a placeholder.
            # Some blocks also create a child projection on the first forward.
            child = not self._initialized and isinstance(value, dict) and "_type" in value and hasattr(self, name)
            if child or (lazy and (backend.is_array(value) or _contains_model_members(value, serialized=True))):
                plan.check_copy((id(self), name), prefix + name, value)
                pending[name] = state.pop(name)

        plan.fields(self, current, state, prefix)
        # A snapshot of an unused layer contains settings only. Its future
        # weights should initialize normally, without a deferred empty load.
        if pending or (plan.strict and hasattr(self, "_pending_state")):
            plan.writes.append(partial(self._defer_state, _snapshot(pending), set(current), prefix, plan.strict))

    def _defer_state(self, pending, existing, prefix, strict):
        if not pending:
            self._clear_pending_state()
            return
        # A second partial load (including another path to this layer) can
        # supply different keys before the first forward creates the weights.
        if not strict and hasattr(self, "_pending_state"):
            pending = {**self._pending_state, **pending}
        self._pending_state = pending
        self._pending_context = (existing, prefix, strict)

    def _clear_pending_state(self):
        # A shared layer may receive the same empty snapshot along multiple paths.
        vars(self).pop("_pending_state", None)
        vars(self).pop("_pending_context", None)

    def apply_pending_state_if_any(self):
        """Check all newly created weights and buffers before restoring any of them.

        Called after initialize or, if skipped, after the first successful
        forward. Until then an unknown array in an unused layer (for example
        decoder cross-attention) cannot be distinguished from a future weight.

        Use the original model path and strict flag. Ignore unexpected keys
        in partial loads. On failure keep the deferred state for a retry.

        Raises
        ------
        KeyError
            For missing or unexpected keys in a strict load.
        ValueError
            For incompatible shapes or children.
        """
        if not hasattr(self, "_pending_state"):
            return
        existing, prefix, strict = self._pending_context
        created = {k: v for k, v in self._named_state_items() if k not in existing}
        plan = _StateLoad(strict)
        plan.fields(self, created, self._pending_state, prefix)
        plan.finish()
        self._clear_pending_state()

    def _run_with_pending_state(self, operation, /, *args, **kwargs):
        before = vars(self).copy() if hasattr(self, "_pending_state") else None
        try:
            result = operation(*args, **kwargs)
            # initialize may already have consumed the state during forward.
            self.apply_pending_state_if_any()
            self._initialized = True
            return result
        except Exception:
            # New weights or first-call flags must not bypass validation on retry.
            if before is not None:
                vars(self).clear()
                vars(self).update(before)
            raise

    def __call__(self, x: Tensor, *args, **kwargs) -> Tensor:
        penalized = self.activity_regularizer is not None and self.training
        if penalized and backend._CHECKPOINT_NO_GRAD and not _recomputing_checkpoint():
            # The forward pass of checkpoint builds no graph, so a penalty would
            # have no gradient, and recomputation during backward comes too late
            # to add it to the loss (D-136). Fail before the forward runs.
            raise NotImplementedError(
                f"{type(self).__name__} has an activity_regularizer inside a checkpointed "
                "segment. Activity penalties inside checkpoint() or a CheckpointBlock are not "
                "supported until F8 (D-008). Set the activity_regularizer on the CheckpointBlock "
                "itself, or run this layer without checkpointing. Evaluation mode and no_grad() "
                "are unaffected."
            )
        if self._initialized:
            out = self.forward(x, *args, **kwargs)
        else:
            out = self._run_with_pending_state(self.forward, x, *args, **kwargs)
        if (penalized and backend.is_grad_enabled() and _collecting_penalties.get()
                and not _recomputing_checkpoint()):
            # The single place of the activity penalty (D-127). Keeping the scalar
            # instead of the output lets the graph go after backward (D-091).
            # Remaining call arguments let Noise repeat the same call (D-136);
            # without them this is activity_loss(out, x, self), as before.
            penalty = self.activity_regularizer.activity_loss(out, x, self, *args, **kwargs)
            self._activity_penalties.append(penalty)
        return out
    
    @recursive_repr()
    def __repr__(self):
        children = self._repr_with_children()
        if children is not None:
            return children
        class_name = self.__class__.__name__
        extra = self.extra_repr()
        if extra:
            return f"{class_name}({extra})"
        shape_str = f"in={self.input_shape}, out={self.output_shape}"
        params = self.count_parameters()
        return f"{class_name}({shape_str}, params={params})"
            
    def extra_repr(self) -> str:
        """
        Override in subclasses to provide custom layer-specific
        information for __repr__. By default, shows input/output shape.
        """
        if self.input_shape and self.output_shape:
            return f"in={self.input_shape}, out={self.output_shape}"
        return ""
    
    def set_param(self, name, **kwargs):
        """Register settings for a parameter that might not exist yet."""
        self.param_settings.setdefault(name, {}).update(kwargs)
        return self  # allow chaining

    def _apply_param_settings(self):
        for name, settings in self.param_settings.items():
            param = getattr(self, name, None)
            if param is None:
                continue
            for k, v in settings.items():
                if k == "normalization" and v is not None:
                    if isinstance(v, tuple):
                        cls, kwargs = v
                        v = cls(param, **kwargs)
                    elif isinstance(v, type):
                        v = v(param)
                    setattr(param, k, v)
                else:
                    setattr(param, k, v)
            if "normalization" in settings and hasattr(param.normalization, "_bind_layer"):
                param.normalization._bind_layer(self, name)
    
    # -------------------------------
    # Abstracts (implemented in child)
    # -------------------------------
    def initialize(self, input_shape):
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
