from numbers import Integral, Real

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Parameter, ops
from lunarlearn.nn.initializations.initializations import LeCun
from lunarlearn.nn.layers.dense import Dense

from ._common import _freeze_base


class LoRAParameter(Parameter):
    """LoRA (Hu et al., 2021) in the storage layout of param (rows, cols).

    Add (alpha / rank) B A to param, with random A (rank, cols) and zero
    B (rows, rank). Defaults are rank 8, alpha 16 and keep_prob 1. Only
    the low-rank input receives dropout. A non-matrix parameter, invalid
    rank or invalid keep probability raises ValueError.

    For (out, in) weights, random A projects the input and zero B produces
    the output, as in Hu et al. For (in, out) weights in attention and
    Dense(transpose_weight=True), x passes through zero B and then random A.
    Both layouts preserve the initial output and give an update of rank at most r,
    where r is the chosen rank.
    """

    def __init__(self, param: Parameter, rank: int = 8, alpha: float = 16.0, keep_prob: float = 1.0):
        if len(param.shape) != 2 or not isinstance(rank, Integral) or not 1 <= rank <= min(param.shape):
            raise ValueError(f"Expected a matrix and rank in [1, min(shape)], got {param.shape} and {rank}")
        if not isinstance(keep_prob, Real) or not 0 < keep_prob <= 1:
            raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")
        super().__init__(backend.xp.zeros((1, 1)), requires_grad=False)
        self.param = param
        self.scaling = alpha / rank
        self.keep_prob = keep_prob
        self._layer = None
        rows, cols = param.shape
        self.A = Parameter(LeCun((rank, cols)))
        self.B = Parameter(backend.xp.zeros((rows, rank), dtype=backend.DTYPE))
        self._state_fields = ["scaling", "keep_prob"]

    def _named_state_items(self):
        # The owning layer supplies the current mode and is not a child.
        for name in ("param", "A", "B"):
            yield name, getattr(self, name)

    def state_dict(self):
        """Snapshot the base, factors, scale and dropout probability."""
        out = {"_type": self.__class__.__name__}
        for name, obj in self._named_state_items():
            out[name] = obj.state_dict()
        for name in self._state_fields:
            val = getattr(self, name, None)
            if val is not None:
                out[name] = val
        return out

    def load_state_dict(self, state):
        """Restore a state_dict in place, retaining the owning layer."""
        for name, obj in self._named_state_items():
            if name in state:
                obj.load_state_dict(state[name])

        for name in self._state_fields:
            if name in state:
                setattr(self, name, state[name])

    def parameters(self, with_layer: bool = False):
        """Return base and factors, optionally with layer descriptors."""
        return [p for _, p in self.named_parameters(with_layer=with_layer)]

    def named_parameters(self, prefix: str = "", with_layer: bool = False):
        """Return dotted names and parameters or Module-style descriptors."""
        params = []
        for name, value in self._named_state_items():
            path = f"{prefix}.{name}" if prefix else name
            for key, p in value.named_parameters(prefix=path):
                params.append((key, {"param": p, "layer": self._layer} if with_layer else p))
        return params

    def to_compute(self):
        """Return the effective matrix W + (alpha / rank) B A without dropout."""
        A = self.A.to_compute()
        B = self.B.to_compute()
        param = self.param.to_compute()
        delta = ops.matmul(B, A) * self.scaling
        return param + delta

    def forward(self, x):
        """Map (..., in) to (..., out) using the owning projection layout."""
        A = self.A.to_compute()
        B = self.B.to_compute()
        param = self.param.to_compute()
        layer = self._layer
        training = layer is None or layer.training
        if isinstance(layer, Dense) and not layer.transpose_weight:
            # (BA).T = A.T B.T for Dense weights stored as (out, in).
            param, B, A = param.T, A.T, B.T
        branch = ops.dropout(x, self.keep_prob, training=training)
        delta = ops.matmul(ops.matmul(branch, B), A) * self.scaling
        return ops.matmul(x, param) + delta


def apply_lora(
        model,
        rank: int = 8,
        alpha: float = 16.0,
        target_attributes: list = ("Wq", "Wk", "Wv", "Wo"),
        keep_prob: float = 1.0
):
    """Freeze model and return it with LoRA factors for selected matrix names.

    Defaults target attention projections. Use ["W"] for Dense and Embedding.
    Only two-dimensional parameters match, so normalization vectors and
    convolution kernels are skipped. Shared weights share factors.
    See LoRAParameter for rank, alpha and dropout.
    Raises RuntimeError before initialization and ValueError for repeated use,
    missing targets or branch dropout with weight normalization.

    The base task head stays frozen even when it receives LoRA factors.
    To train the full head, call model.<head>.unfreeze() on the base model.
    A FreezeManager policy with freeze_until or unfreeze_at on a module
    also unfreezes its base weights when the policy takes effect.
    """
    with _freeze_base(model, "LoRA"):
        weights = {}
        replacements = []
        for module in model.modules():
            for attr in target_attributes:
                param = getattr(module, attr, None)
                if not isinstance(param, Parameter) or len(param.shape) != 2:
                    continue
                if isinstance(module, Dense) and module.weight_norm and keep_prob < 1:
                    raise ValueError("LoRA with weight_norm requires keep_prob=1 to normalize W + (alpha/rank) BA")
                if param not in weights:
                    weights[param] = LoRAParameter(param, rank, alpha, keep_prob)
                    weights[param]._layer = module
                if isinstance(module, Dense):
                    # A tied embedding uses to_compute, its output head uses forward.
                    weights[param]._layer = module
                replacements.append((module, attr, weights[param]))
        if not replacements:
            raise ValueError(f"No matching LoRA parameters for {target_attributes}")
    for module, attr, weight in replacements:
        setattr(module, attr, weight)
    return model
