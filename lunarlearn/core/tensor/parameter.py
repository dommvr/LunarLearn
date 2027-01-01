from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .tensor import Tensor, _check_state_array, _check_state_shape, _copy_state_grad
import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful


# Function applied to every compute copy, or None. Quantization sets it, so core does not import
# quantization. checkpoint records it, because backward may run after the scope has ended.
_compute_transform = ContextVar("compute_transform", default=None)


@contextmanager
def _transform_compute(transform):
    """Apply `transform` to the results of Parameter.to_compute() inside this scope.

    Only the innermost scope counts. The setting is local to the current thread or task.

    Args:
        transform (callable or None): Map a compute Tensor to a Tensor of the same shape
            and dtype. None leaves the copies unchanged, even inside another scope.
    """
    token = _compute_transform.set(transform)
    try:
        yield
    finally:
        _compute_transform.reset(token)


def _check_real(data):
    """Reject complex values before conversion could discard the imaginary part."""
    if np.iscomplexobj(data):
        raise ValueError("Parameter weights and gradients must be real. Got complex data.")


def _restore_setting(current, value, path):
    """Match scalar settings to the destination without moving unrelated buffers."""
    if backend.is_array(value) and value.ndim == 0:
        if value.dtype.kind not in "biuf":
            raise ValueError(f"Expected a real or boolean scalar at '{path}', got {value.dtype}")
        if backend.is_array(current):
            _check_state_shape(value, current.shape, path)
            return backend.to_device(value, backend.device_of(current)).astype(current.dtype, copy=True)
        return value.item()
    return value


class Parameter(Stateful):
    """
    Trainable parameter with automatic AMP support:
    - Stores a master weight in the backend dtype
    - Casts the compute copy only inside active autocast. Enabling mixed
      precision alone leaves the copy in the master dtype.
    - Casts grads back to the master dtype during backward

    Set `frozen` to skip optimizer updates and detach the master weight
    in subsequent calls to `to_compute()`. This preserves `requires_grad`
    and any existing gradient on the master. Direct operations on the
    master still follow its own gradient flag.

    Args:
        data (array-like or Tensor): Initial weights of any shape.
        requires_grad (bool): Track gradients of the master weights. Defaults to True.

    Raises:
        ValueError: If the initial weights are complex.
    """
    def __init__(self, data, requires_grad=True):
        _check_real(data)
        self.master = Tensor(data, requires_grad=requires_grad, dtype=backend.DTYPE)
        # A parameter's tracking flag is independent of no_grad and the input tensor.
        self.requires_grad = requires_grad
        if getattr(self.master, "_checkpoint_scope", None) is not None:
            # A lazily initialized master survives the checkpoint's no-grad forward.
            self.master._checkpoint_scope = None
        self.frozen = False
        self.compute = self._compute_copy()
        self._share_activation_hooks()

        self.unit_axes = None
        self.normalization = None
        self.regularizer = None
        self.weight_decay = None
        self.weight_decay_scale = 1.0
        self.decay_exempt = False

        self.lr_scale = 1.0
        self.base_lr = None
        self.optimizer = None
        self.scheduler = None

        self._state_fields = [
            "requires_grad",
            "weight_decay",
            "weight_decay_scale",
            "decay_exempt",
            "lr_scale",
            "base_lr",
            "frozen"
        ]

    def state_dict(self):
        """Return a snapshot of the master weights, gradient and settings."""
        from copy import deepcopy

        grad = self.master.grad
        out = {
            "master_data": self.master.data.copy(),
            "master_grad": None if grad is None else grad.copy(),
            "dtype": str(self.master.dtype) if self.master.dtype is not None else None,
        }

        # Optional attached states can include arrays of their own.
        if self.normalization is not None:
            out["normalization"] = deepcopy(self.normalization.state_dict())
        if self.regularizer is not None:
            out["regularizer"] = deepcopy(self.regularizer.state_dict())
        if self.optimizer is not None:
            out["optimizer"] = self.optimizer._owned_state_dict(self)
        if self.scheduler is not None:
            out["scheduler"] = self.scheduler.state_dict()

        for name in self._state_fields:
            val = getattr(self, name, None)
            if val is not None:
                out[name] = deepcopy(val)
        
        return out
    
    def _validate_state_dict(self, state, path):
        for field in ("master_data", "master_grad"):
            if field in state and not (field == "master_grad" and state[field] is None):
                _check_state_array(state[field], self.master, f"{path}.{field}")

    def load_state_dict(self, state):
        """Restore master weights, gradients and settings from a dict on either device.

        Weights and non-None gradients must be real and match the master shape
        exactly. Both are copied in the master dtype using NumPy's same_kind
        rule. Invalid values raise ValueError before either array is changed.

        Args:
            state (dict): Any subset of state_dict(), with complete snapshots
                for the included normalizer, regularizer, optimizer or scheduler.

        Raises:
            KeyError: Missing or unexpected fields in an attached snapshot.
            ValueError: Incompatible arrays or attached state.

        Example:
            param.load_state_dict({"master_grad": None})
        """
        self._validate_state_dict(state, "Parameter")
        state = self._plan_settings(state, "Parameter")
        attachments = ("normalization", "regularizer", "optimizer", "scheduler")
        if any(name in state for name in attachments):
            # Module imports Parameter, so create the standalone plan lazily.
            from lunarlearn.nn.module import _StateLoad

            plan = _StateLoad(strict=True)
            for name in attachments:
                if name in state and getattr(self, name) is None:
                    plan.unexpected.append(f"Parameter.{name}")
            state = self._plan_attachments(plan, state, "Parameter")
            plan.finish()
        self._apply_state_dict(state)

    def _plan_settings(self, state, path):
        """Convert scalar settings before any weights or attached objects change."""
        state = state.copy()
        for name in self._state_fields:
            if name in state:
                state[name] = _restore_setting(getattr(self, name), state[name], f"{path}.{name}")
        return state

    def _plan_attachments(self, plan, state, path):
        """Join the owner's load plan without consuming the caller's snapshot."""
        state = state.copy()
        for name in ("normalization", "regularizer"):
            child = getattr(self, name)
            if name in state and hasattr(child, "_plan_load"):
                child._plan_load(plan, state.pop(name), f"{path}.{name}.")
        if "optimizer" in state and self.optimizer is not None:
            self.optimizer._plan_owned_load(plan, state.pop("optimizer"), f"{path}.optimizer.", self)
        if "scheduler" in state and self.scheduler is not None:
            self.scheduler._plan_load(plan, state.pop("scheduler"), f"{path}.scheduler.")
        return state

    def _apply_state_dict(self, state):
        # restore tensor data safely
        if "master_data" in state:
            self.master.data[...] = backend.to_device(state["master_data"], self.master.device)

        # restore grad, where a saved None clears the gradient from before loading
        if "master_grad" in state:
            self.master.grad = _copy_state_grad(state["master_grad"], self.master)
            self.master.grad_tensor = None

        # load submodules if present and initialized
        if "normalization" in state and self.normalization is not None:
            self.normalization.load_state_dict(state["normalization"])
        if "regularizer" in state and self.regularizer is not None:
            self.regularizer.load_state_dict(state["regularizer"])

        # restore scalars
        for name in self._state_fields:
            if name in state:
                setattr(self, name, state[name])

    @property
    def requires_grad(self):
        """Get or set whether autograd tracks the master weights (bool)."""
        return self.master.requires_grad

    @requires_grad.setter
    def requires_grad(self, value):
        self.master.requires_grad_(value)

    @property
    def data(self):
        """Get or set the master weight array in its current dtype and device."""
        return self.master.data

    @data.setter
    def data(self, value):
        _check_real(value)
        self.master.data = value

    @property
    def grad(self):
        """Get or set the master gradient array, or assign None to clear it."""
        return self.master.grad

    @grad.setter
    def grad(self, value):
        _check_real(value)
        self.master.grad = value

    @property
    def grad_tensor(self):
        """Differentiable gradient of the master weight, or None after zero_grad()."""
        return self.master.grad_tensor

    @property
    def shape(self):
        return self.master.shape
    
    def register_activation_hook(self, hook_fn):
        """Register a hook on the output of each operation that uses the master or compute copy.

        See `Tensor.register_activation_hook`.
        """
        return self.master.register_activation_hook(hook_fn)

    def register_grad_hook(self, hook_fn):
        """Register a hook on the master gradient, the sum over all compute copies.

        See `Tensor.register_grad_hook`.
        """
        return self.master.register_grad_hook(hook_fn)
    
    def parameters(self):
        return [p for _, p in self.named_parameters()]
    
    def named_parameters(self, prefix: str = ""):
        params = []
        # Add this parameter itself
        params.append((prefix, self))

        # If normalization exists, recurse into it
        norm = getattr(self, "normalization", None)
        if norm is not None and hasattr(norm, "named_parameters"):
            for n, p in norm.named_parameters(prefix=f"{prefix}.norm"):
                params.append((n, p))
        return params

    def _compute_copy(self):
        """Copy the weight once, using the current precision and freeze flag."""
        from lunarlearn.amp import amp

        if amp.STATE.enabled:
            dtype = amp.STATE.compute_dtype
            dtype = backend.C_DTYPE if dtype is None else dtype
            if self.frozen:
                # Cast the array directly so checkpointing sees no dependency on the master.
                return Tensor(self.master.data, dtype=dtype, device=self.master.device)
            return self.master.astype(dtype, copy=False)
        return self.master.detach() if self.frozen else self.master.clone()

    def to_compute(self):
        """Prepare weights for the current forward pass.

        Active autocast selects its dtype override or the backend compute dtype.
        Outside active autocast the copy keeps the master dtype, even when mixed
        precision is configured. Normalization runs in master precision before
        casting. Backward accumulates gradients from unfrozen copies into
        `master.grad` in the master dtype. A frozen weight is constant for
        this forward. Inputs and independently trainable normalization
        parameters can still receive gradients. Inside an active quantization scope
        the copy is quantized last, after normalization and casting.

        Returns:
            Tensor: Compute weights with the master's shape, after optional normalization
                and quantization.
        """
        if self.normalization is None:
            self.compute = self._compute_copy()
        else:
            from lunarlearn.amp import amp

            # Keep norms and power iteration in master precision. Only the
            # resulting weight participates in the layer's low-precision op.
            with amp._suspend_casting():
                self.compute = self.normalization(self._compute_copy())
            if amp.STATE.enabled:
                dtype = amp.STATE.compute_dtype
                self.compute = self.compute.astype(backend.C_DTYPE if dtype is None else dtype, copy=False)

        transform = _compute_transform.get()
        if transform is not None:
            self.compute = transform(self.compute)
        self._share_activation_hooks()
        return self.compute

    def _share_activation_hooks(self):
        # One list for both tensors, so a hook registered later also reaches the copy in use
        self.compute._activation_hooks = self.master._activation_hooks

    def zero_grad(self):
        """Clear the master gradient and release its derivative graph."""
        self.master.zero_grad()

    def __repr__(self):
        return f"Parameter(master={self.master}, compute={self.compute}, grad={self.master.grad})"
