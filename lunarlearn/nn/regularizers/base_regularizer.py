import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core import Tensor



class BaseRegularizer(Stateful):
    """
    Base class for all regularizers.

    Defines the interface for computing regularization losses in an
    autograd-compatible way.

    Methods:
        __call__(model):
            Compute total regularization loss across all model parameters.
        loss(param):
            Compute regularization loss for a single parameter tensor.
    """
    def __init__(self, combine_mode="override"):
        if combine_mode not in ["override", "additive"]:
            raise ValueError("combine_mode must be 'override' or 'additive'")
        self.combine_mode = combine_mode

    def state_dict(self):
        out = {"combine_mode": self.combine_mode}
        for k, v in self.__dict__.items():
            if isinstance(v, (int, float, str, bool)) or backend.is_array(v):
                out[k] = v
        return out
    
    def load_state_dict(self, state):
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
        """Return the scalar penalty over the model's unique trainable parameters.

        Global penalties skip decay_exempt parameters and layers. Biases are
        identified by the layer's b attribute or the final parameter name
        (b, bias or a recurrent gate bias such as bxh, bi or bz_ih), regardless
        of rank. Explicit local penalties still apply to these exclusions.
        In override mode parameter settings take precedence over layer settings,
        then global settings. Additive mode sums all applicable penalties.
        """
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
        """Override in subclass."""
        return Tensor(0.0)

    def __add__(self, other):
        from lunarlearn.nn.regularizers.composite import CompositeRegularizer
        return CompositeRegularizer([self, other])

    def __or__(self, other):
        return self.__add__(other)