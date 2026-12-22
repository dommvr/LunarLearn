from lunarlearn.nn.layers.base_layer import BaseLayer
from lunarlearn.core.tensor.tensor import Tensor
from lunarlearn.nn.module import Module

class ModuleList(BaseLayer):
    """Apply modules from an optional iterable in order (default empty).

    Calling the list runs BaseLayer.__call__, so its own
    ``activity_regularizer`` penalizes the output of the last module once per
    training call, in addition to the penalties of the children (D-136).
    Extra positional and keyword arguments reach every child.

    Checkpoints store children by index and include the list's own training
    mode, layer settings and penalties (``regularizer``,
    ``activity_regularizer``). Missing settings and penalties, as in
    snapshots saved before D-136, keep their current values.
    """

    # Penalties of the list itself, saved like the layer settings above.
    _penalty_names = ("regularizer", "activity_regularizer")

    _child_sequence_name = "_modules"

    def __init__(self, modules=None):
        super().__init__(trainable=True)
        # store list of submodules (EncoderBlock, DecoderBlock, etc.)
        self._modules = list(modules) if modules is not None else []

    def _state_metadata(self):
        return {"num_modules": len(self._modules)}

    def _named_state_items(self):
        for i, child in enumerate(self._modules):
            yield str(i), child
        # Pending penalties of one forward pass (_activity_penalties) are not state.
        for name in self._penalty_names:
            value = getattr(self, name)
            if value is not None:
                yield name, value
        for name in self._state_fields:
            value = getattr(self, name)
            if value is not None:
                yield name, value

    def _plan_load(self, plan, state, prefix):
        # A fresh list can receive settings omitted from its own snapshot (e.g. base_lr=None).
        current = dict(self._named_state_items())
        for name in self._state_fields:
            current.setdefault(name, getattr(self, name))
        # Snapshots saved before D-136 have no penalties of the list: keep the current ones.
        for name in self._penalty_names:
            if name not in state:
                current.pop(name, None)
        plan.fields(self, current, state, prefix)

    def append(self, module):
        """Add a new submodule to the list."""
        self._modules.append(module)

    def extend(self, modules):
        """Add multiple submodules."""
        self._modules.extend(modules)

    def __getitem__(self, idx):
        return self._modules[idx]

    def __len__(self):
        return len(self._modules)
    
    def __iter__(self):
        for m in self._modules:
            yield m

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        """Sequentially pass x through all modules."""
        for m in self._modules:
            x = m(x, *args, **kwargs)
        return x


class SharedBlock(BaseLayer):
    """Wrap an existing block, sharing its parameters and trainable setting."""

    def __init__(self, block):
        super().__init__(trainable=getattr(block, "trainable", True))
        self.block = block

    def __repr__(self):
        return f"SharedBlock({self.block.__class__.__name__})"

    def forward(self, x, **kwargs):
        return self.block(x, **kwargs)


class Sequential(Module):
    """
    Sequential container for stacking layers.

    Layers are applied in the order they are added. Checkpoints store
    layers by index and include the sequence's own training mode.
    Older checkpoints without this field leave the current mode unchanged.

    Example:
        model = Sequential(
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(10, activation="softmax")
        )
    """
    _child_sequence_name = "_layers"

    def __init__(self, *layers):
        super().__init__()
        self._layers = list(layers)

    def _state_metadata(self):
        return {"num_layers": len(self._layers)}

    def _named_state_items(self):
        for i, child in enumerate(self._layers):
            yield str(i), child
        for name in self._state_fields:
            value = getattr(self, name)
            if value is not None:
                yield name, value

    def add(self, layer: BaseLayer):
        """Append a new layer to the container."""
        self._layers.append(layer)

    def _summary_output_shapes(self, x):
        output, activations = self(x, return_activations=True)
        shapes = {"": tuple(output.shape)}
        shapes.update((str(i), tuple(value.shape)) for i, value in enumerate(activations))
        return shapes

    def forward(
        self,
        x: Tensor,
        return_activations: bool = False,
        activations_mode: str = "list"  # options: "list", "dict", "both"
    ):
        """
        Forward pass through all layers.

        Args:
            x (Tensor): Input tensor.
            return_activations (bool): Whether to return intermediate activations.
            activations_mode (str): Which activations format to return:
                - "list"  -> returns ordered list of activations
                - "dict"  -> returns dict of activations keyed by layer name
                - "both"  -> returns both list and dict

        Returns:
            - If return_activations=False: Tensor (final output)
            - If return_activations=True:
                - mode="list": (output, activations_list)
                - mode="dict": (output, activations_dict)
                - mode="both": (output, activations_list, activations_dict)
        """
        activations_list = [] if activations_mode in ("list", "both") else None
        activations_dict = {} if activations_mode in ("dict", "both") else None

        for idx, layer in enumerate(self._layers):
            x = layer(x)

            if return_activations:
                if activations_list is not None:
                    activations_list.append(x)
                if activations_dict is not None:
                    name = getattr(layer, "name", None) or layer.__class__.__name__.lower()
                    if name in activations_dict:
                        name = f"{name}_{idx}"
                    activations_dict[name] = x

        if not return_activations:
            return x

        if activations_mode == "list":
            return x, activations_list
        elif activations_mode == "dict":
            return x, activations_dict
        else:  # "both"
            return x, activations_list, activations_dict