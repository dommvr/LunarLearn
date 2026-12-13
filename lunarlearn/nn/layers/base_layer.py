from functools import wraps
from reprlib import recursive_repr

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter
from lunarlearn.core.tensor.tensor import Tensor
from lunarlearn.nn.module import Module, _restore, _snapshot


def _has_state(value):
    if isinstance(value, (list, tuple)):
        return any(_has_state(item) for item in value)
    return isinstance(value, Stateful) or backend.is_array(value)


class BaseLayer(Module):
    """Base for layers with optional trainable parameters and lazy initialization."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        initialize = cls.__dict__.get("initialize")
        if initialize is None:
            return

        @wraps(initialize)
        def initialize_with_state(self, *args, **kwargs):
            if not hasattr(self, "_pending_state") or getattr(self, "_applying_lazy_state", False):
                return initialize(self, *args, **kwargs)

            # Wait for the outermost initializer if a subclass calls super().initialize().
            self._applying_lazy_state = True
            try:
                result = initialize(self, *args, **kwargs)
                self.apply_pending_state_if_any()
                return result
            finally:
                del self._applying_lazy_state

        cls.initialize = initialize_with_state

    def __init__(self, trainable: bool = False):
        super().__init__()
        self.trainable = trainable
        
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

    def is_initialized(self):
        """Return whether this layer has created parameters of its own."""
        return any(isinstance(value, Parameter) for _, value in self._named_members())

    def _parameter_layer(self):
        return self

    def _named_state_items(self):
        for name, value in vars(self).items():
            if _has_state(value):
                yield name, value

    def state_dict(self):
        """Return a snapshot of layer state, including any deferred weights."""
        out = {"_type": self.__class__.__name__}
        out.update(_snapshot(getattr(self, "_pending_state", {})))
        for name, obj in self._named_state_items():
            out[name] = _snapshot(obj)
        for name in self._state_fields:
            value = getattr(self, name, None)
            if value is not None:
                out[name] = _snapshot(value)
        return out

    def load_state_dict(self, state):
        """Restore existing state and defer missing weights until initialization."""
        existing = dict(self._named_state_items())
        pending = {}
        initialized = self.is_initialized()
        for name, value in state.items():
            if name in existing:
                setattr(self, name, _restore(existing[name], value))
            elif name in self._state_fields:
                setattr(self, name, _snapshot(value))
            elif name != "_type" and not initialized:
                pending[name] = _snapshot(value)

        if pending:
            self._pending_state = pending
        elif hasattr(self, "_pending_state"):
            del self._pending_state

    def apply_pending_state_if_any(self):
        """Restore deferred weights after this layer creates them."""
        pending = getattr(self, "_pending_state", None)
        if pending is None:
            return
        for name, value in self._named_state_items():
            if name in pending:
                setattr(self, name, _restore(value, pending[name]))
        del self._pending_state

    def __call__(self, x: Tensor, *args, **kwargs) -> Tensor:
        return self.forward(x, *args, **kwargs)
    
    @recursive_repr()
    def __repr__(self):
        class_name = self.__class__.__name__
        
        # If this layer contains submodules (e.g. Sequential/Model), recurse
        if hasattr(self, "layers") and isinstance(self.layers, (list, tuple)):
            child_str = "\n".join(
                ["  (" + str(i) + "): " + repr(layer).replace("\n", "\n    ")
                for i, layer in enumerate(self.layers)]
            )
            return f"{class_name}(\n{child_str}\n)"
        else:
            # Layer-specific extra info
            extra = self.extra_repr()
            if extra:
                return f"{class_name}({extra})"
            else:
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
    
    # -------------------------------
    # Abstracts (implemented in child)
    # -------------------------------
    def initialize(self, input_shape):
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
