"""Conservative test selection from local imports, without importing the project."""

import ast
import os
import re
import sys
from collections import defaultdict
from importlib.util import resolve_name
from pathlib import PurePosixPath

try:
    from scripts import devtools
except ImportError:
    import devtools


SHARED = {
    "module.py", "trainer.py", "base.py", "basemetric.py", "loss.py", "callback.py",
}
ROOTS = ("lunarlearn", "tests", "scripts", "examples")
# Import names differ from distribution names (e.g. PyYAML). A new dependency
# needs review before we can assume it is external to the repository.
EXTERNAL = sys.stdlib_module_names | {
    "PIL", "cupy", "cupyx", "graphviz", "matplotlib", "nltk", "numpy", "pytest",
    "regex", "scipy", "sklearn", "torch", "yaml",
}


def changes(base):
    """Compare the working tree with a commit, including untracked files and both sides of moves."""
    commit = devtools.git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
    tracked = devtools.git("diff", "--no-renames", "--name-only", "-z", commit, "--")
    new = devtools.git("ls-files", "--others", "--exclude-standard", "-z")
    return set(os.fsdecode(tracked + new).split("\0")) - {""}


def fallback(path):
    """Explain why a changed file needs the full suite, or return None."""
    name = PurePosixPath(path).name
    if not (devtools.REPO / path).is_file():
        return f"deleted or moved file: {path}"
    base = name in SHARED or name.startswith("base_") or name.endswith("_base.py")
    if path.startswith(("lunarlearn/core/", "lunarlearn/amp/", "tests/helpers/")) or (
        path == "lunarlearn/data/dataloader/datasets.py" or path.startswith("lunarlearn/") and base
    ):
        return f"shared code: {path}"
    if name == "conftest.py" or path.startswith("scripts/") or name.endswith((".toml", ".yaml", ".yml", ".ini", ".cfg")):
        return f"configuration or tools: {path}"
    if not path.endswith(".md") and not (path.startswith(("lunarlearn/", "tests/")) and path.endswith(".py")):
        return f"unknown file: {path}"


def module(path):
    """Return a dotted name for a repository-relative Python path."""
    return path[:-3].replace("/", ".").removesuffix(".__init__")


class Imports:
    """Record imports and possible re-exports, including imports inside functions."""

    def __init__(self, path):
        package = path.rpartition("/")[0].replace("/", ".")
        tree = ast.parse((devtools.REPO / path).read_bytes(), filename=path)
        self.bindings = defaultdict(set)
        self.defined = set()
        self.dynamic = False
        self.references = set()
        self.loaders = set()
        self.stored = set()     # names bound by an assignment, def or class
        self.names = set()      # dotted lunarlearn names in strings and attribute chains
        self.functions = {}     # module-level library function -> names it uses
        library = path.startswith("lunarlearn/")
        imports_dynamic = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defined.add(node.name)
                self.stored.add(node.name)
                # Methods are left out: load_state_dict of one class says nothing about the others.
                if library and node in tree.body and not isinstance(node, ast.ClassDef):
                    self.functions.setdefault(node.name, set()).update(
                        getattr(n, "id", None) or getattr(n, "attr", "") for n in ast.walk(node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # monkeypatch.setattr("lunarlearn.x.y", ...) and importorskip name modules in strings.
                if re.fullmatch(r"lunarlearn(\.\w+)+", node.value):
                    self.names.add(node.value)
            elif isinstance(node, ast.Attribute):
                self.references.add(node.attr)
                if re.fullmatch(r"lunarlearn(\.\w+)+", chain := ast.unparse(node)):
                    self.names.add(chain)
                # The code behind a command or a scan of source files is unknown.
                if not library and node.attr in {"system", "popen", "rglob"}:
                    self.dynamic = True
                if library and node.attr == "__subclasses__":
                    raise ValueError(f"registry of subclasses in {path}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.defined.add(node.id)
                self.stored.add(node.id)
            elif isinstance(node, ast.Name) and (node.id == "__import__" or not library and node.id in {"exec", "eval"}):
                self.dynamic = True
            elif isinstance(node, ast.Name):
                self.references.add(node.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                source = None
                if isinstance(node, ast.ImportFrom):
                    source = resolve_name("." * node.level + (node.module or ""), package)
                for alias in node.names:
                    origin = source or alias.name
                    if path.startswith("scripts/") and origin in {"affected", "devtools"}:
                        origin = "scripts." + origin
                    root = origin.split(".")[0]
                    if root in {"subprocess", "runpy", "multiprocessing", "pkgutil"}:
                        self.dynamic = True
                    imports_dynamic |= root == "importlib"
                    self.references.add(alias.name)
                    key = alias.asname or (alias.name if source else alias.name.split(".")[0])
                    self.defined.add(key)
                    if root in ROOTS:
                        self.bindings[key].add((origin, alias.name if source else "*"))
                    elif root not in EXTERNAL:
                        raise ValueError(f"unknown import {origin} in {path}")
        # An attribute chain also contains its own prefixes. Only the longest one says what is used.
        self.names = {n for n in self.names if not any(m.startswith(n + ".") for m in self.names)}
        if library:
            self.check_registry(tree, path)
        if imports_dynamic:
            # AMP is reachable from every tensor. A loader in a method only
            # executes when called, so track references to that method separately.
            if path.startswith("lunarlearn/"):
                for func in ast.walk(tree):
                    if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                        isinstance(n, ast.Name) and n.id == "import_module"
                        or isinstance(n, ast.Attribute) and n.attr == "import_module"
                        for n in ast.walk(func)
                    ):
                        self.loaders.add(func.name)
            if not self.loaders:
                self.dynamic = True


    def check_registry(self, tree, path):
        """Refuse modules that register themselves elsewhere: no import leads from a user to them."""
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else []
            calls = [node.value] if isinstance(node, ast.Expr) else getattr(node, "decorator_list", [])
            names = [t.value for t in targets if isinstance(t, ast.Subscript)]
            for call in calls:
                func = call.func if isinstance(call, ast.Call) else call
                if "register" in ast.unparse(func) or isinstance(node, ast.Expr) and isinstance(call, ast.Call):
                    names.append(func)
            if any(ast.unparse(n).split(".")[0] in self.bindings for n in names):
                raise ValueError(f"registration at import time in {path}")


class Graph:
    """Index each test by its transitive dependencies, with separate edges for package names."""

    def __init__(self, paths):
        self.files = {module(p): p for p in paths}
        if len(self.files) != len(paths):
            raise ValueError("ambiguous module paths")
        self.imports = {m: Imports(p) for m, p in self.files.items()}
        # A library may load a class only in a deserializer. Mark callers of
        # those functions even when they reach them through another module.
        loaders = set().union(*(info.loaders for info in self.imports.values()))
        calls = [item for info in self.imports.values() for item in info.functions.items()]
        while more := {name for name, used in calls if used & loaders} - loaders:
            loaders |= more
        for name, info in self.imports.items():
            if name.split(".")[0] != "lunarlearn" and loaders & info.references:
                info.dynamic = True
        self.edges = defaultdict(set)
        self.always = set()
        self.users = defaultdict(set)
        for name, info in self.imports.items():
            for targets in info.bindings.values():
                for origin, attr in targets:
                    self.connect(name, origin, attr, set())
            for dotted in info.names:
                while dotted not in self.files and "." in dotted:
                    dotted = dotted.rpartition(".")[0]
                if dotted in self.files:
                    self.edges[name].add(dotted)
        for name, path in self.files.items():
            if is_test(path):
                self.index(name, path)

    def connect(self, user, origin, attr, seen):
        """Follow one named export through package initializers. A star needs all exports."""
        if (origin, attr) in seen:
            return
        seen.add((origin, attr))
        child = f"{origin}.{attr}"
        if attr != "*" and child in self.files:
            self.edges[user].add(child)
        if origin not in self.files:
            if child in self.files:
                return  # namespace package
            if attr == "*" and any(m.startswith(origin + ".") for m in self.files):
                self.edges[user].update(m for m in self.files if m.startswith(origin + "."))
                return
            raise ValueError(f"unknown import {origin} in {user}")
        info = self.imports[origin]
        if attr != "*" and attr not in info.defined and child not in self.files and "*" not in info.bindings:
            raise ValueError(f"unknown import {child} in {user}")
        if attr == "*" or not self.files[origin].endswith("/__init__.py"):
            self.edges[user].add(origin)
        elif attr in info.bindings:
            # Depend on edits to the initializer itself, without pulling in unrelated siblings.
            self.edges[user].add("@" + origin)
            for target, symbol in info.bindings[attr]:
                self.connect(user, target, symbol, seen)
            if attr in info.stored:  # imported and then replaced, so any import may matter
                self.edges[user].add(origin)
        elif child not in self.files:
            self.edges[user].add(origin)

    def index(self, name, path):
        """Walk cycles once per test. Include fixtures and implicit parent package imports."""
        if path.count("/") == 1:
            self.always.add(path)
        pending = [name, *(m for m, p in self.files.items() if p.endswith("/conftest.py")
                           and path.startswith(p.removesuffix("conftest.py")))]
        visited = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            parent = current.lstrip("@")
            while parent:
                if parent in self.files:
                    self.users[self.files[parent]].add(path)
                parent = parent.rpartition(".")[0]
            if current.startswith("@"):
                continue
            # Script tests launch isolated tools and fake packages. Follow
            # their real library imports here. Edits to scripts force a full run.
            if self.imports[current].dynamic and not path.startswith("tests/scripts/"):
                self.always.add(path)
            pending.extend(self.edges[current] - visited)


def is_test(path):
    """Match pytest's default test filenames below tests/."""
    name = PurePosixPath(path).name
    return path.startswith("tests/") and (name.startswith("test_") or name.endswith("_test.py"))


def sources():
    """Enumerate local modules, including newly created files."""
    return {p.relative_to(devtools.REPO).as_posix() for root in ROOTS
            for p in (devtools.REPO / root).rglob("*.py") if "__pycache__" not in p.parts}


def select(changed, paths=None, graph=None):
    """Return selected paths, total count and the reason for a full run, if any."""
    paths = sources() if paths is None else paths
    tests = {p for p in paths if is_test(p)}
    for path in sorted(changed):
        reason = fallback(path)
        if reason:
            return tests, len(tests), reason
    try:
        graph = graph or Graph(paths)
    except (ValueError, SyntaxError, OSError, ImportError) as exc:
        return tests, len(tests), f"cannot resolve imports: {exc}"
    selected = graph.always | (changed & tests)
    for path in changed:
        selected.update(graph.users[path])
    if len(selected) > len(tests) / 2:
        return tests, len(tests), "most test files selected"
    return selected, len(tests), None
