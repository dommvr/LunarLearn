from functools import partial
from reprlib import recursive_repr

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core.stateful import Stateful
from lunarlearn.core.tensor.parameter import Parameter, _restore_setting
from lunarlearn.core.tensor.tensor import Tensor, _check_state_shape


# Attributes read by InformationBottleneck and Jacobian. A model assigns them in forward.
_FORWARD_NAMES = ("mu", "logvar", "last_input", "last_output")


def _is_forward_value(name, value):
    """Tell whether a module attribute only keeps a tensor of the last forward pass (D-290).

    Its shape follows the batch, so it is not state. grad_fn names the operation
    that created a tensor and stays after backward and under no_grad, unlike
    requires_grad. The model input is not the result of an operation, so any
    plain Tensor called last_input counts.
    """
    if name not in _FORWARD_NAMES:
        return False
    if value is None:
        return True
    return (isinstance(value, Tensor) and not isinstance(value, Parameter)
            and (name == "last_input" or value.grad_fn is not None))


def _is_tensor_state(state):
    """Recognize the saved entry of a plain Tensor. Weights have master_data instead."""
    return isinstance(state, dict) and "data" in state and state.keys() <= {"data", "grad", "requires_grad"}


def _snapshot(value, active=None):
    """Copy state, following each shared module once per non-cyclic path."""
    if active is None:
        active = set()
    if isinstance(value, Module):
        # A back edge inside a sequence needs a placeholder to keep indices stable.
        if id(value) in active:
            return None
        active.add(id(value))
        out = {"_type": type(value).__name__, **value._state_metadata()}
        out.update(_snapshot(getattr(value, "_pending_state", {}), active))
        for name, item in value._named_state_items():
            if id(item) not in active:
                if hasattr(item, "_owned_state_dict"):
                    out[name] = item._owned_state_dict(value)
                else:
                    out[name] = _snapshot(item, active)
        active.remove(id(value))
        return out
    if isinstance(value, Stateful):
        state = value.state_dict()
        return state if isinstance(value, Parameter) else _snapshot(state, active)
    if backend.is_array(value):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snapshot(item, active) for key, item in value.items() if id(item) not in active}
    if isinstance(value, list):
        return [_snapshot(item, active) for item in value]
    if isinstance(value, tuple):
        items = tuple(_snapshot(item, active) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    return value


def _same_state(left, right):
    """Compare copies of a shared weight, including gradients and settings."""
    if backend.is_array(left) or backend.is_array(right):
        if not (backend.is_array(left) and backend.is_array(right)):
            return False
        xp = backend.get_array_module(left)
        return xp.array_equal(left, backend.to_device(right, backend.device_of(left)), equal_nan=True)
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(_same_state(value, right[key]) for key, value in left.items()))
    if isinstance(left, (list, tuple)):
        return (isinstance(right, type(left)) and len(left) == len(right)
                and all(_same_state(a, b) for a, b in zip(left, right, strict=True)))
    return left == right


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


class _TreeWalk:
    """Collect the modules or the weights of a module tree, depth first, each object once.

    Trainer walks the tree several times for every batch, so this skips plain
    attributes with one isinstance and fills lists instead of passing each
    member through a generator per level of nesting. Nested functions that
    call each other would keep the lists, and so the model, alive until the
    garbage collector runs. An object of this class is freed at once.

    Args:
        with_parameters (bool): Collect weights too, not only modules.
        trainable_only (bool): Skip modules with trainable=False and their
            children, unless a child is also reachable through another parent.

    Attributes:
        modules (list): (path, module) pairs.
        parameters (list): (path, parameter, owner module) triples.
    """

    def __init__(self, *, with_parameters=False, trainable_only=False):
        self.kinds = (Module, Parameter, list, tuple) if with_parameters else (Module, list, tuple)
        self.trainable_only = trainable_only
        self.seen = set()  # ids of collected modules and parameters
        self.modules, self.parameters = [], []

    def module(self, module, path):
        """Collect a module at a dotted path, then its members in declaration order."""
        if id(module) in self.seen:
            return
        if self.trainable_only and not getattr(module, "trainable", True):
            return
        self.seen.add(id(module))
        self.modules.append((path, module))
        for name, value in vars(module).items():
            if not isinstance(value, self.kinds):
                continue
            if name == module._child_sequence_name and isinstance(value, (list, tuple)):
                # Paths of a container skip its list: "0" instead of "_layers.0".
                member_path = path
            else:
                member_path = f"{path}.{name}" if path else name
            self.member(value, member_path, module, ())

    def member(self, value, path, owner, active):
        """Collect a module, a parameter or a sequence, unless it encloses itself (its id is in active)."""
        if isinstance(value, Module):
            self.module(value, path)
        elif isinstance(value, Parameter):
            # Parameters can expose additional weights through normalization.
            for param_path, param in value.named_parameters(prefix=path):
                if id(param) not in self.seen:
                    self.seen.add(id(param))
                    self.parameters.append((param_path, param, owner))
        elif id(value) not in active:
            active += (id(value),)
            for i, item in enumerate(value):
                if isinstance(item, self.kinds):
                    self.member(item, f"{path}.{i}" if path else str(i), owner, active)


class _StateLoad:
    """Collect writes while checking a whole module tree, then apply them together."""

    def __init__(self, strict):
        self.strict = strict
        self.missing = []
        self.unexpected = []
        self.hint = ""
        self.active = set()
        self.copies = {}
        self.writes = []

    def finish(self):
        if self.strict and (self.missing or self.unexpected):
            raise KeyError(f"Missing keys: {self.missing}. Unexpected keys: {self.unexpected}{self.hint}")
        for write in self.writes:
            write()
        return self.missing, self.unexpected

    def check_copy(self, key, path, state):
        previous, value = self.copies.setdefault(key, (path, state))
        if previous != path and not _same_state(value, state):
            raise ValueError(f"Conflicting shared state at '{previous}' and '{path}'")

    def module(self, module, state, path=""):
        if not isinstance(state, dict):
            raise ValueError(f"Expected a state dict at '{path}', got {type(state).__name__}")
        expected = type(module).__name__
        if state.get("_type", expected) != expected:
            raise ValueError(f"Cannot load '{path or expected}': expected {expected}, got {state['_type']}")
        self.active.add(id(module))
        metadata = module._state_metadata()
        attributes = vars(module)
        # Files saved before D-290 contain mu, logvar, last_input and last_output of
        # the last batch. Skip them unless this model keeps real state there.
        fields = {
            k: v for k, v in state.items()
            if k != "_type" and k not in metadata
            and not (_is_forward_value(k, attributes.get(k)) and (v is None or _is_tensor_state(v)))
        }
        module._plan_load(self, fields, f"{path}." if path else "")
        self.active.remove(id(module))

    def fields(self, module, current, state, prefix):
        """Check required members and prepare the intersection with the snapshot."""
        for name, value in current.items():
            if id(value) in self.active:
                continue
            path = prefix + name
            if name not in state:
                if name not in module._state_fields:
                    self.missing.append(path)
                continue
            if not isinstance(value, Module):
                self.check_copy((id(module), name), path, state[name])
            saved = state[name]
            if name in module._state_fields and backend.is_array(saved) and saved.ndim == 0:
                restored = _restore_setting(value, saved, path)
            else:
                restored = self.restore(value, saved, path, owner=module)
            if restored is not value:
                self.writes.append(partial(setattr, module, name, restored))
        self.unexpected.extend(prefix + name for name in state if name not in current)

    def tensor(self, current, state, path):
        """Check tensor contents, including state attached to a master weight."""
        self.check_copy(id(current), path, state)
        current._validate_state_dict(state, path)
        if isinstance(current, Parameter):
            required = ["master_data"]
            allowed = {"master_grad", "dtype", *current._state_fields}
            for name in ("normalization", "regularizer", "optimizer", "scheduler"):
                if getattr(current, name) is not None:
                    required.append(name)
        else:
            required = ["data"]
            allowed = {"grad", "requires_grad"}
        self.missing.extend(f"{path}.{k}" for k in required if k not in state)
        self.unexpected.extend(f"{path}.{k}" for k in state if k not in required and k not in allowed)
        if isinstance(current, Parameter):
            state = current._plan_settings(state, path)
            state = current._plan_attachments(self, state, path)
        self.writes.append(partial(current._apply_state_dict, state))

    def restore(self, current, state, path, owner=None):
        """Return a replacement value or schedule an in-place load for an existing object."""
        if isinstance(current, Stateful):
            # Older snapshots could contain live children inside lists and tuples.
            if isinstance(state, Stateful):
                state = _snapshot(state)
            if isinstance(current, Module):
                if id(current) not in self.active:
                    self.module(current, state, path)
            elif hasattr(current, "_named_state_items"):
                # Composite parameters expose children instead of master_data.
                if state.get("_type", type(current).__name__) != type(current).__name__:
                    raise ValueError(f"Wrong parameter type at '{path}': got {state['_type']}")
                members = dict(current._named_state_items())
                members.update((k, getattr(current, k)) for k in current._state_fields)
                self.fields(current, members, {k: v for k, v in state.items() if k != "_type"}, path + ".")
            elif isinstance(current, (Tensor, Parameter)):
                self.tensor(current, state, path)
            elif hasattr(current, "_plan_owned_load"):
                current._plan_owned_load(self, state, path + ".", owner)
            elif hasattr(current, "_plan_load"):
                current._plan_load(self, state, path + ".")
            else:
                self.writes.append(partial(current.load_state_dict, state))
            return current
        if current is None and _is_module_state(state):
            raise ValueError(f"Cannot load module state into '{path}': initialize the module first")
        if backend.is_array(current):
            _check_state_shape(state, current.shape, path)
            saved = backend.to_device(state, backend.device_of(current))
            # Like a parameter, a buffer keeps the dtype of the model: float64 statistics
            # in a float32 layer would turn the rest of the forward pass into float64.
            # astype would silently drop imaginary parts and fractions, so check the kind first.
            if not np.can_cast(saved.dtype, current.dtype, "same_kind"):
                raise ValueError(
                    f"Cannot load '{path}': casting {saved.dtype} to the buffer dtype {current.dtype} "
                    "would lose information. Convert the saved array first."
                )
            return saved.astype(current.dtype, copy=True)
        if isinstance(state, dict):
            previous = current if isinstance(current, dict) else {}
            result = {k: v for k, v in previous.items() if id(v) in self.active}
            for key, item in state.items():
                result[key] = self.restore(previous.get(key), item, f"{path}.{key}")
            return result
        if isinstance(state, (list, tuple)):
            previous = current if isinstance(current, (list, tuple)) else ()
            if len(previous) != len(state) and (
                _contains_model_members(previous) or _contains_model_members(state, serialized=True)
            ):
                raise ValueError(
                    f"Cannot load '{path}': expected {len(previous)} items, got {len(state)}"
                )
            items = [
                self.restore(previous[i] if i < len(previous) else None, item, f"{path}.{i}")
                for i, item in enumerate(state)
            ]
            if isinstance(state, tuple):
                return type(state)(*items) if hasattr(state, "_fields") else tuple(items)
            if isinstance(current, list):
                self.writes.append(partial(current.__setitem__, slice(None), items))
                return current
            return items
        return _snapshot(state)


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

    _state_fields = ("training",)

    def _state_metadata(self):
        return {}

    def _named_state_items(self):
        for name, value in vars(self).items():
            if not _is_forward_value(name, value):
                yield name, value

    def _plan_load(self, plan, state, prefix):
        current = dict(self._named_state_items())
        # A None placeholder still accepts a saved array, e.g. a buffer created in forward.
        current.update((name, None) for name in _FORWARD_NAMES
                       if name in state and name in vars(self) and vars(self)[name] is None)
        plan.fields(self, current, state, prefix)

    def state_dict(self):
        """Snapshot each path to a shared module, omitting links to its ancestors.

        The names mu, logvar, last_input and last_output are reserved for the
        statistics read by InformationBottleneck and Jacobian. Values assigned to
        them in forward depend on the batch and are omitted: None and results of
        operations, for last_input any plain Tensor. A Parameter, an array or a
        constant made with Tensor(...) under these names is saved, but a constant
        from an operation such as ops.zeros(...) is omitted too. Tensors under
        any other name are buffers and are always saved.
        """
        return _snapshot(self)

    def load_state_dict(self, state, strict=True):
        """Restore existing children, parameters, buffers and settings in place.

        Weights and buffers keep the dtype and device of this model. Saved
        arrays are cast and copied, so a float64 snapshot loads into a float32
        model and the model never shares memory with the snapshot.

        Older snapshots can contain mu, logvar, last_input and last_output of
        the last batch. These entries are ignored in both modes if the model has
        no such attribute or keeps a value of its own forward pass there (see
        state_dict). The attribute of the model stays unchanged.

        Args:
            state (dict): A snapshot from state_dict(). Absent optional settings
                such as training, lr_scale and frozen keep their current values.
            strict (bool): Require all parameters, buffers and children and reject
                unknown keys (default True). False loads only matching entries.

        Returns:
            tuple[list[str], list[str]]: (missing_keys, unexpected_keys) with
                dot-separated paths. A complete load returns two empty lists.

        Raises:
            KeyError: All missing and unexpected paths when strict is True.
            ValueError: In either mode, incompatible module types, shapes, sequence
                lengths or conflicting copies of a shared weight. Also saved
                values that the model dtype cannot hold: complex for real
                weights and array buffers, or floating point for integer ones.

        Validation precedes writes. Lazy layers check deferred entries when
        initialization determines their names and shapes.
        """
        plan = _StateLoad(strict)
        plan.module(self, state)
        return plan.finish()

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
        """Return (path, parameter, owner module) triples in declaration order."""
        walk = _TreeWalk(with_parameters=True, trainable_only=not include_non_trainable)
        walk.module(self, prefix)
        return walk.parameters

    def modules(self):
        """Return this module and its unique descendants in traversal order."""
        return [module for _, module in self.named_modules()]

    def named_modules(self, prefix: str = ""):
        """Return (path, module) pairs, starting with this module at prefix."""
        walk = _TreeWalk()
        walk.module(self, prefix)
        return walk.modules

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

    def pop_activity_penalties(self):
        """Return and clear the pending activity penalties of this module tree (D-127).

        Each training forward pass with gradients enabled of a layer with an
        ``activity_regularizer`` leaves one scalar penalty on that layer.
        This method collects them from this module and its descendants and
        empties the lists, so a penalty is returned once. Trainer adds their
        sum to the loss before backward and discards stale penalties of
        forward passes without backward before each batch (D-135). A custom
        training loop does the same::

            loss = loss_fn(model(X), y)
            for penalty in model.pop_activity_penalties():
                loss = loss + penalty

        Returns:
            list[Tensor]: Scalar penalties in module traversal order, then in
                call order for a layer called several times.
        """
        penalties = []
        for module in self.modules():
            pending = getattr(module, "_activity_penalties", None)
            if pending:
                penalties.extend(pending)
                pending.clear()
        return penalties

    def count_parameters(self) -> int:
        """Return the total number of scalar weights, counting shared weights once."""
        return sum(
            param.data.size
            for _, param, _ in self._named_parameter_members(include_non_trainable=True)
        )

    def freeze(self):
        """Block optimizer updates and weight decay without changing training mode.

        The requires_grad flag stays unchanged. Starting with the next forward
        pass, to_compute() detaches frozen weights so they receive no gradients.
        """
        for p in self.parameters():
            p.frozen = True

    def unfreeze(self):
        """Allow optimizer updates again, preserving each parameter's gradient tracking flag."""
        for p in self.parameters():
            p.frozen = False

    def zero_grad(self):
        """Clear gradients of all returned parameters, including frozen ones and those with tracking off."""
        for p in self.parameters():
            p.zero_grad()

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
