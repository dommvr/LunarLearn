from reprlib import recursive_repr

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter
from lunarlearn.core.tensor.tensor import Tensor


def _snapshot(value):
    """Copy arrays and serialize stateful objects within a state value."""
    if isinstance(value, Stateful):
        state = value.state_dict()
        # Modules and parameters already copy their own state.
        return state if isinstance(value, (Module, Parameter)) else _snapshot(state)
    if backend.is_array(value):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    if isinstance(value, tuple):
        items = tuple(_snapshot(item) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    return value


def _is_module_state(value):
    """Recognize a module or the type marker from its state snapshot."""
    return isinstance(value, Module) or (
        isinstance(value, dict) and isinstance(value.get("_type"), str)
    )


def _contains_model_members(value, *, serialized=False):
    """Find modules or parameters inside a sequence or its saved state."""
    if isinstance(value, (list, tuple)):
        return any(_contains_model_members(item, serialized=serialized) for item in value)
    if isinstance(value, (Module, Parameter)):
        return True
    return serialized and (
        _is_module_state(value)
        or (isinstance(value, dict) and {"master_data", "master_grad", "dtype"} <= value.keys())
    )


def _restore(current, state, path):
    """Load state into existing objects and copy values owned by the snapshot."""
    if isinstance(current, Stateful):
        # Older snapshots could contain live children inside lists and tuples.
        current.load_state_dict(_snapshot(state) if isinstance(state, Stateful) else state)
        return current
    if isinstance(state, dict):
        previous = current if isinstance(current, dict) else {}
        return {key: _restore(previous.get(key), item, f"{path}.{key}") for key, item in state.items()}
    if isinstance(state, (list, tuple)):
        previous = current if isinstance(current, (list, tuple)) else ()
        if len(previous) != len(state) and (
            _contains_model_members(previous) or _contains_model_members(state, serialized=True)
        ):
            raise ValueError(
                f"Cannot load '{path}': expected {len(previous)} items, got {len(state)}"
            )
        items = [
            _restore(previous[i] if i < len(previous) else None, item, f"{path}.{i}")
            for i, item in enumerate(state)
        ]
        if isinstance(state, tuple):
            return type(state)(*items) if hasattr(state, "_fields") else tuple(items)
        if isinstance(current, list):
            current[:] = items
            return current
        return items
    if backend.is_array(state):
        if backend.is_array(current):
            state = backend.to_device(state, backend.device_of(current))
        return state.copy()
    return state


def _submodule_slot(current, part, target):
    """Find the object and key that hold a path component."""
    if isinstance(current, Module) and current._child_sequence_name and part.lstrip("-").isdecimal():
        current = getattr(current, current._child_sequence_name)
    if isinstance(current, (list, tuple)):
        try:
            return current, int(part)
        except ValueError as exc:
            raise KeyError(f"Non-integer index '{part}' for list/tuple in path: {target}") from exc
    return current, part


def _resolve_submodule_path(root, parts, target):
    """Traverse module attributes and sequence positions along a path."""
    current = root
    for i, part in enumerate(parts):
        if not part:
            raise ValueError(f"Invalid empty part in path: {target}")
        owner, key = _submodule_slot(current, part, target)
        if isinstance(owner, (list, tuple)):
            try:
                current = owner[key]
            except IndexError as exc:
                raise IndexError(f"Index {key} out of range in path: {target}") from exc
        else:
            try:
                current = getattr(owner, key)
            except AttributeError as exc:
                raise AttributeError(f"No attribute '{part}' in path: {target}") from exc
        if not isinstance(current, (Module, list, tuple)):
            raise ValueError(f"Path '{'.'.join(parts[:i + 1])}' leads to non-module/non-list: {target}")
    return current


class Module(Stateful):
    """
    Base class for models, similar to torch.nn.Module.

    - Subclass this to create custom models.
    - Define layers as attributes in __init__.
    - Implement forward() to define computation.
    - Parameters are automatically collected from child layers.
    """
    _child_sequence_name = None

    def __init__(self):
        self.training = True

    def state_dict(self):
        """Return a snapshot of this module's attributes and child states."""
        out = {"_type": self.__class__.__name__}
        out.update((name, _snapshot(value)) for name, value in vars(self).items())
        return out
    
    def load_state_dict(self, state):
        """Restore a snapshot into this module and its existing children.

        Raises ValueError for a missing child module or a length mismatch in
        a sequence of modules or parameters.
        """
        for name, value in state.items():
            if name != "_type":
                current = getattr(self, name, None)
                if current is None and _is_module_state(value):
                    raise ValueError(f"Cannot load module state into '{name}': initialize the module first")
                setattr(self, name, _restore(current, value, name))

    def __call__(self, *inputs, **kwargs) -> Tensor:
        return self.forward(*inputs, **kwargs)
    
    @recursive_repr()
    def __repr__(self):
        children = self._repr_with_children()
        if children is not None:
            return children
        extra = self.extra_repr()
        params = self.count_parameters()
        return f"{self.__class__.__name__}({extra + ', ' if extra else ''}params={params})"

    def _repr_with_children(self):
        """Format the module tree if there are children to display."""
        children = [
            f"  ({name}): " + repr(child).replace("\n", "\n  ")
            for name, child in self._named_members()
            if isinstance(child, Module)
        ]
        if children:
            child_repr = "\n".join(children)
            params = self.count_parameters()
            return f"{self.__class__.__name__}(\n{child_repr}\n)\nTotal params: {params}"

    def extra_repr(self):
        """Return additional information for the module representation."""
        return ""

    def _named_members(self):
        """Yield modules and parameters through nested sequences in declaration order."""
        active_sequences = set()

        def walk(value, path):
            if isinstance(value, (Module, Parameter)):
                yield path, value
            elif isinstance(value, (list, tuple)) and id(value) not in active_sequences:
                # Track only the current path so shared sequences keep all their names.
                active_sequences.add(id(value))
                for i, item in enumerate(value):
                    yield from walk(item, f"{path}.{i}" if path else str(i))
                active_sequences.remove(id(value))

        for name, value in vars(self).items():
            if name == self._child_sequence_name and isinstance(value, (list, tuple)):
                name = ""
            yield from walk(value, name)

    def parameters(self, with_layer: bool = False):
        """
        Collect unique parameters from trainable layers and module attributes.

        Args:
            with_layer (bool, optional): When True, return dictionaries with
                "param" and "layer" keys for optimizers that need layer context.
                The layer is None for direct Module parameters. Default is False.

        Returns:
            List[Parameter | dict]: List of parameters (with or without layer info).
        """
        return [p for _, p in self.named_parameters(with_layer=with_layer)]

    def named_parameters(self, prefix: str = "", with_layer: bool = False):
        """
        Recursively collect all trainable parameters with names.

        Args:
            prefix (str, optional): Prefix for each dotted path. Default is "".
            with_layer (bool, optional): Include the layer in each parameter
                payload, as in parameters(with_layer=True). Default is False.

        Returns:
            List[Tuple[str, Parameter | dict]]: Named parameters.
        """
        return [
            (name, {"param": param, "layer": owner._parameter_layer()} if with_layer else param)
            for name, param, owner in self._named_parameter_members(prefix)
        ]

    def _parameter_layer(self):
        return None

    def _named_parameter_members(self, prefix="", *, include_non_trainable=False):
        seen_modules, seen_parameters = set(), set()

        def walk(module, path):
            if id(module) in seen_modules:
                return
            if not include_non_trainable and not getattr(module, "trainable", True):
                return
            seen_modules.add(id(module))
            for name, member in module._named_members():
                member_path = f"{path}.{name}" if path else name
                if isinstance(member, Module):
                    yield from walk(member, member_path)
                else:
                    # Parameters can expose additional weights through normalization.
                    for param_path, param in member.named_parameters(prefix=member_path):
                        if id(param) not in seen_parameters:
                            seen_parameters.add(id(param))
                            yield param_path, param, module

        return walk(self, prefix)

    def modules(self):
        """Return this module and its unique descendants in traversal order."""
        return [module for _, module in self.named_modules()]

    def named_modules(self, prefix: str = ""):
        """Return (path, module) pairs, starting with this module at prefix."""
        seen = set()

        def walk(module, path):
            if id(module) in seen:
                return
            seen.add(id(module))
            yield path, module
            for name, member in module._named_members():
                if isinstance(member, Module):
                    yield from walk(member, f"{path}.{name}" if path else name)

        return list(walk(self, prefix))

    def get_submodule(self, target: str):
        """Return the module at a dotted path, with numeric sequence indices.

        An empty path returns this module. Invalid attributes and indices
        raise AttributeError and IndexError, respectively.
        """
        parts = target.split(".") if target else []
        module = _resolve_submodule_path(self, parts, target)
        if isinstance(module, (list, tuple)):
            raise ValueError(f"Path '{target}' points to a list/tuple, not a module")
        return module

    def set_submodule(self, target: str, new_module):
        """Set a module attribute or replace an item at a dotted path.

        The path can include numeric sequence indices. Setting the root
        raises ValueError, and replacing a tuple item raises TypeError.
        """
        if not target:
            raise ValueError("Cannot set root module via empty target")
        if not isinstance(new_module, Module):
            raise ValueError("new_module must be a BaseLayer or Module")

        *parents, part = target.split(".")
        if not part:
            raise ValueError(f"Invalid trailing dot in path: {target}")
        current = _resolve_submodule_path(self, parents, target)
        owner, key = _submodule_slot(current, part, target)
        if isinstance(owner, tuple):
            raise TypeError(f"Cannot set item in immutable tuple at path: {target}")
        if isinstance(owner, list):
            try:
                owner[key] = new_module
            except IndexError as exc:
                raise IndexError(f"Index {key} out of range in path: {target}") from exc
        else:
            setattr(owner, key, new_module)

    def forward(self, *inputs, **kwargs) -> Tensor:
        raise NotImplementedError("Subclasses must implement forward().")

    def train(self):
        """Set the module and all children to training mode."""
        for module in self.modules():
            module.training = True

    def eval(self):
        """Set the module and all children to evaluation mode."""
        for module in self.modules():
            module.training = False

    def count_parameters(self) -> int:
        """Return the total number of scalar weights, counting shared weights once."""
        return sum(
            param.data.size
            for _, param, _ in self._named_parameter_members(include_non_trainable=True)
        )

    def freeze(self):
        """Freeze all parameters in this module."""
        for p in self.parameters():
            p.frozen = True

    def unfreeze(self):
        """Unfreeze all parameters in this module."""
        for p in self.parameters():
            p.frozen = False

    def zero_grad(self):
        """Set gradients to zero."""
        for p in self.parameters():
            p.grad = None

    def summary(self, input_shape: tuple = None, as_dict: bool = False):
        """
        Print or return a detailed summary of the model, similar to Keras/PyTorch.

        Args:
            input_shape (tuple, optional): Shape of the input tensor 
                excluding batch size. If provided, a dummy forward pass 
                is performed to infer output shapes.
            as_dict (bool, optional): If True, return summary as a 
                dictionary instead of printing. Default is False.

        Returns:
            dict, optional: If as_dict=True, returns a dictionary with keys:
                - "layers": list of dicts, each with:
                    - "name": str
                    - "output_shape": tuple or str
                    - "params": int
                    - "trainable": bool
                - "total_params": int
                - "trainable_params": int
                - "non_trainable_params": int
                - "memory_MB": float
        """
        output_shapes = {}
        if input_shape is not None:
            modes = [(module, module.training) for module in self.modules()]
            self.eval()
            try:
                with backend.no_grad():
                    dummy = Tensor(backend.xp.zeros((1, *input_shape), dtype=backend.DTYPE))
                    output_shapes = self._summary_output_shapes(dummy)
            finally:
                for module, training in modes:
                    module.training = training

        trainable = {
            id(param) for param in self.parameters()
            if param.requires_grad and not param.frozen
        }
        total_params = trainable_params = memory_bytes = 0
        counts = {}
        for _, param, owner in self._named_parameter_members(include_non_trainable=True):
            owner_id = id(owner)
            size = param.data.size
            active = id(param) in trainable
            count, has_trainable = counts.get(owner_id, (0, False))
            counts[owner_id] = (count + size, has_trainable or active)
            total_params += size
            trainable_params += size if active else 0
            memory_bytes += param.data.nbytes

        layers_info = []
        for name, module in self.named_modules():
            params, has_trainable = counts.get(id(module), (0, False))
            layers_info.append({
                "name": f"({name}) {type(module).__name__}" if name else type(module).__name__,
                "output_shape": output_shapes.get(name, "-"),
                "params": params,
                "trainable": has_trainable,
            })

        non_trainable_params = total_params - trainable_params
        memory_MB = memory_bytes / (1024 ** 2)

        if as_dict:
            return {
                "layers": layers_info,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "non_trainable_params": non_trainable_params,
                "memory_MB": round(memory_MB, 2),
            }

        # Pretty print summary
        print("=" * 90)
        print(f"{self.__class__.__name__} Summary")
        print("=" * 90)
        print(f"{'Layer':25} {'Output Shape':25} {'Param #':15}")
        print("-" * 90)
        for layer in layers_info:
            print(f"{layer['name']:25} {str(layer['output_shape']):25} {layer['params']:15,d}")
        print("=" * 90)
        print(f"Total params:        {total_params:,}")
        print(f"Trainable params:    {trainable_params:,}")
        print(f"Non-trainable params:{non_trainable_params:,}")
        print(f"Model size (params): {memory_MB:.2f} MB")
        print("=" * 90)

    def _summary_output_shapes(self, x):
        output = self(x)
        return {"": tuple(output.shape)} if isinstance(output, Tensor) else {}
