from math import prod

import lunarlearn.core.backend.backend as backend
from lunarlearn.amp import amp
from lunarlearn.core import Tensor, ops
from lunarlearn.core.stateful import Stateful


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
    def __init_subclass__(cls, **kwargs):
        """Suspend autocast once per loss override, including direct calls."""
        super().__init_subclass__(**kwargs)
        if "loss" in cls.__dict__:
            cls.loss = amp._suspend_casting()(cls.loss)

    def __init__(self, combine_mode="override"):
        if combine_mode not in ["override", "additive"]:
            raise ValueError("combine_mode must be 'override' or 'additive'")
        self.combine_mode = combine_mode

    def state_dict(self):
        """Return a dictionary of scalar and array settings."""
        out = {"combine_mode": self.combine_mode}
        for k, v in self.__dict__.items():
            if isinstance(v, (int, float, str, bool)) or backend.is_array(v):
                out[k] = v
        return out
    
    def load_state_dict(self, state):
        """Restore recognized settings from a state dictionary."""
        for name, value in state.items():
            if hasattr(self, name):
                setattr(self, name, value)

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

            is_bias = name.rsplit(".", 1)[-1] in {
                "b", "bias", "bxh", "bhh", "bi", "bf", "bo", "bg",
                "ubi", "ubf", "ubo", "ubg",
                "bz_ih", "br_ih", "bh_ih", "bz_hh", "br_hh", "bh_hh",
            } or p is getattr(layer, "b", None)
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
        (b, bias or a recurrent gate bias such as bxh, bi or bz_ih), regardless
        of rank. Explicit local penalties still apply to these exclusions.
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

    def __add__(self, other):
        from lunarlearn.nn.regularizers.composite import CompositeRegularizer
        return CompositeRegularizer([self, other])

    def __or__(self, other):
        return self.__add__(other)