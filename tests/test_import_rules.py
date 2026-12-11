"""Guard the package import rules documented in docs/STATUS.md §5."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TENSOR_CYCLE = frozenset(
    f"lunarlearn.core.tensor.{name}" for name in ("tensor", "ops", "utils", "parameter")
)


def _dotted_prefixes(name):
    parts = name.split(".")
    return {".".join(parts[:end]) for end in range(1, len(parts) + 1)}


@pytest.fixture(scope="module")
def module_sources():
    """Parse Python sources and index regular and namespace packages by name."""
    modules = {}
    packages = set()
    for path in sorted((_ROOT / "lunarlearn").rglob("*.py")):
        relative = path.relative_to(_ROOT)
        package = ".".join(relative.parent.parts)
        name = package if path.stem == "__init__" else f"{package}.{path.stem}"
        modules[name] = (relative, ast.parse(path.read_bytes(), filename=str(relative)))
        packages.update(_dotted_prefixes(package))
    return modules, packages


def _from_target(node, package):
    if node.level:
        return resolve_name("." * node.level + (node.module or ""), package)
    return node.module


def _reexport_source(package, name, modules, packages):
    """Follow explicit re-exports from a package to their defining module."""
    if package not in modules:
        return None
    _, tree = modules[package]
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        for alias in node.names:
            if (alias.asname or alias.name) == name:
                source = _from_target(node, package)
                member = f"{source}.{alias.name}"
                if source in packages and member not in modules and member not in packages:
                    return _reexport_source(source, alias.name, modules, packages)
                return source
    return None


def _ancestor_import_violations(modules, packages):
    # Dotted names from the file index are case-sensitive even on Windows.
    module_names = modules.keys() | packages
    violations = []
    for name, (path, tree) in modules.items():
        package = name if name in packages else name.rpartition(".")[0]
        ancestors = _dotted_prefixes(package)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _from_target(node, package)
            if target not in ancestors:
                continue
            for alias in node.names:
                source = _reexport_source(target, alias.name, modules, packages)
                is_module = f"{target}.{alias.name}" in module_names
                if is_module and source in (None, target):
                    continue
                message = f"{path.as_posix()}:{node.lineno}: from {target} import {alias.name}"
                if source:
                    message += f" -> from {source} import {alias.name}"
                violations.append(message)
    return violations


def _module_scope_imports(node):
    # Function bodies run when called, but class bodies run during module import.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _module_scope_imports(child)


def _import_graph(modules, packages):
    graph = {name: set() for name in modules.keys() | packages}
    for name, (_, tree) in modules.items():
        package = name if name in packages else name.rpartition(".")[0]
        ancestors = _dotted_prefixes(package)
        for node in _module_scope_imports(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            else:
                target = _from_target(node, package)
                targets = [target]
                if target in packages:
                    targets.extend(f"{target}.{alias.name}" for alias in node.names)
            for target in targets:
                # Importing a descendant only loads parent packages outside this chain.
                graph[name].update((_dotted_prefixes(target) & graph.keys()) - ancestors)
    return graph


def _strongly_connected_components(graph):
    """Find strongly connected components with Tarjan's algorithm."""
    indices = {}
    lowlinks = {}
    stack = []
    on_stack = set()
    components = []

    def visit(name):
        indices[name] = lowlinks[name] = len(indices)
        stack.append(name)
        on_stack.add(name)
        for target in graph[name]:
            if target not in indices:
                visit(target)
                lowlinks[name] = min(lowlinks[name], lowlinks[target])
            elif target in on_stack:
                lowlinks[name] = min(lowlinks[name], indices[target])

        if lowlinks[name] == indices[name]:
            component = set()
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.add(member)
                if member == name:
                    break
            components.append(frozenset(component))

    for name in graph:
        if name not in indices:
            visit(name)
    return components


def test_import_names_from_defining_modules(module_sources):
    """Enforce the rule for ancestor package re-exports in docs/STATUS.md §5."""
    violations = _ancestor_import_violations(*module_sources)
    assert not violations, "Imports from ancestor packages:\n" + "\n".join(violations)


def test_module_scope_import_cycles(module_sources):
    """Allow the Tensor import cycle documented in docs/STATUS.md §5."""
    graph = _import_graph(*module_sources)
    cycles = {group for group in _strongly_connected_components(graph) if len(group) > 1}
    assert cycles == {_TENSOR_CYCLE}, f"Module-level import cycles: {sorted(map(sorted, cycles))}"
