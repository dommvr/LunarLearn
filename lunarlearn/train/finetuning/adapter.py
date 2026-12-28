import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.activations.activations import get_activation
from lunarlearn.core import ops

from ._common import _freeze_base


def _zeros(shape):
    return backend.xp.zeros(shape, dtype=backend.DTYPE)


class Adapter(BaseLayer):
    """Parallel variant of the Houlsby et al. (2019) bottleneck.

    For a layer preserving (..., d_model), add up(dropout(GELU(down(x))))
    to layer(x). The branch takes x directly and starts at zero. The hidden
    width defaults to 64 and keep_prob to 1. Invalid sizes or probabilities
    raise ValueError.
    """
    def __init__(self, layer, d_model, bottleneck=64, keep_prob=1.0):
        super().__init__(trainable=True)
        self.layer = layer
        self.down = Dense(bottleneck)
        self.up = Dense(d_model, w_init=_zeros)
        if not 0 < keep_prob <= 1:
            raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")
        self.down.initialize((d_model,))
        self.up.initialize((bottleneck,))
        self.act = get_activation("gelu")
        self.keep_prob = keep_prob

    def forward(self, x, *args, **kwargs):
        """Adapt the first output, forwarding masks, caches and other arguments."""
        out = self.layer(x, *args, **kwargs)
        adapter_out = self.down(x)
        adapter_out = self.act(adapter_out)
        adapter_out = ops.dropout(adapter_out, self.keep_prob, self.training)
        adapter_out = self.up(adapter_out)
        if isinstance(out, tuple):
            return (out[0] + adapter_out, *out[1:])
        return out + adapter_out


def add_adapter(
        model,
        d_model: int,
        bottleneck: int = 64,
        keep_prob: float = 1.0,
        target_modules: list = ("mhattention", "self_attn", "cross_attn", "feedforward"),
):
    """Freeze model and return it with parallel adapters at matching paths.

    Target names match whole path components at the end of a path. See
    Adapter for widths and dropout. Raises RuntimeError for lazy weights
    and ValueError for repeated application or no matching layer.

    Houlsby et al. train LayerNorm and the task head alongside serial
    adapters. Here both stay frozen and the adapters run in parallel.
    To train the full head, call model.<head>.unfreeze() on the base model.
    A FreezeManager policy with freeze_until or unfreeze_at on a module
    also unfreezes its base weights when the policy takes effect.
    """
    with _freeze_base(model, "Adapter"):
        replacements = []
        for name, module in model.named_modules():
            if name and any(name == t or name.endswith("." + t) for t in target_modules):
                path, _, attr = name.rpartition(".")
                parent = model.get_submodule(path)
                adapter = Adapter(module, d_model, bottleneck, keep_prob)
                if not module.training:
                    adapter.eval()
                replacements.append((parent, attr, adapter))
        if not replacements:
            raise ValueError(f"No matching adapter modules for {target_modules}")
    for parent, attr, adapter in replacements:
        setattr(parent, attr, adapter)
    return model
