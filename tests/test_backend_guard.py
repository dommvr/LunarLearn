"""Guard runtime backend switches against import-time snapshots."""

import ast
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[1] / "lunarlearn"
_BACKEND = _PACKAGE / "core/backend/backend.py"
_STATE = {
    "CUSTOM_KERNELS",
    "xp", "USING", "SEED", "DTYPE", "C_DTYPE", "GLOBAL_DTYPE", "MIXED_PRECISION",
    "SCALING_FACTOR", "AUTOGRAD_ENABLED", "_CUPY_SEED_PENDING", "SAFE_FACTOR",
}
_STATE_READERS = {
    "device_name", "get_array_module", "get_device", "gpu_available", "is_gpu",
    "is_grad_enabled", "memory_info",
}


class _BackendAliases(ast.NodeVisitor):
    """Visit import-time expressions, including class bodies and control flow."""

    def __init__(self):
        self.violations = []
        self.backends = {"backend"}
        self.constructors = {"Tensor", "Parameter"}
        self.ops_modules = {"ops"}
        self.state_readers = set()

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.endswith(".backend") and alias.asname:
                self.backends.add(alias.asname)
            if alias.name.endswith(".ops") and alias.asname:
                self.ops_modules.add(alias.asname)

    def visit_ImportFrom(self, node):
        module = (node.module or "").split(".")[-1]
        for alias in node.names:
            name = alias.asname or alias.name
            if module == "backend" and alias.name in _STATE | {"*"}:
                self.violations.append((node.lineno, ast.unparse(node)))
            if alias.name == "backend":
                self.backends.add(name)
            if alias.name in self.constructors:
                self.constructors.add(name)
            if alias.name == "ops":
                self.ops_modules.add(name)
            if module in {"backend", "core"} and alias.name in _STATE_READERS:
                self.state_readers.add(name)

    def visit_Attribute(self, node):
        if (
            isinstance(node.ctx, ast.Load)
            and (
                isinstance(node.value, ast.Name) and node.value.id in self.backends
                or isinstance(node.value, ast.Attribute) and node.value.attr == "backend"
            )
            and node.attr not in {"no_grad", "enabled_grad"}
        ):
            self.violations.append((node.lineno, ast.unparse(node)))
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in _STATE:
            self.violations.append((node.lineno, node.id))

    def visit_Call(self, node):
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in self.constructors or func.id in self.state_readers:
                self.violations.append((node.lineno, ast.unparse(func)))
        elif isinstance(func, ast.Attribute):
            module = func.value
            if (
                func.attr in self.constructors
                or isinstance(module, ast.Name) and module.id in self.ops_modules
                or isinstance(module, ast.Attribute) and module.attr == "ops"
            ):
                self.violations.append((node.lineno, ast.unparse(func)))
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        # Type annotations are exempt, even without postponed evaluation.
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_FunctionDef(self, node):
        # Defaults and decorators run when defining the function, its body runs later.
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self.visit(node.args)

    def visit_arguments(self, node):
        for default in (*node.defaults, *node.kw_defaults):
            if default is not None:
                self.visit(default)


def _violations(source, filename="<snippet>"):
    visitor = _BackendAliases()
    visitor.visit(ast.parse(source, filename=filename))
    return visitor.violations


@pytest.mark.parametrize("source", [
    "xp = backend.xp",
    "DTYPE = backend.xp",
    "dtype: type = np.dtype(backend.DTYPE)",
    "class Amp:\n    compute_dtype = backend.C_DTYPE",
    "class Amp:\n    promote_dtype = backend.DTYPE",
    "class Amp:\n    scaler = DynamicLossScaler(backend.SCALING_FACTOR)",
    "if backend.MIXED_PRECISION:\n    pass",
    "seed = backend.SEED",
    "device = backend.USING",
    "factor = backend.SAFE_FACTOR",
    "if backend.is_gpu():\n    scatter = gpu_scatter",
    "book = backend.xp.array([1])",
    "is_array = isinstance(v, xp.ndarray)",
    "def f(dtype=DTYPE): pass",
    "async def f(*, dtype=backend.DTYPE): pass",
    "f = lambda dtype=backend.DTYPE: dtype",
    "@register(backend.xp)\ndef f(): pass",
    "@backend.decorate()\nclass Layer: pass",
    "from lunarlearn.core.backend.backend import xp as arrays",
    "from .backend import SEED",
    "import lunarlearn.core.backend.backend as b\nx = b.xp",
    "x = lunarlearn.core.backend.backend.DTYPE",
    "x = Tensor([1])",
    "class Layer:\n    w = core.Parameter([1])",
    "from lunarlearn.core import Parameter as P\nw = P([1])",
    "MASK = ops.ones((3, 3))",
    "from lunarlearn.core import get_device\nDEV = get_device()",
    "from lunarlearn.core.backend.backend import is_gpu\nif is_gpu(): ...",
    "from lunarlearn.core import ops as tensor_ops\nMASK = tensor_ops.ones((3, 3))",
    "import lunarlearn.core.tensor.ops as tensor_ops\nMASK = tensor_ops.ones((3, 3))",
    "MASK = lunarlearn.core.ops.ones((3, 3))",
    "from lunarlearn.core import is_grad_enabled as tracking\ndef f(flag=tracking()): pass",
])
def test_guard_detects_import_time_reads(source):
    assert _violations(source)


@pytest.mark.parametrize("source", [
    """def matmul(a, b):
    xp = _array_module(a, b)
    return Tensor(xp.matmul(a.data, b.data), device=a.device)""",
    """def zeros(shape, dtype=None):
    xp = backend.xp
    dtype = backend.DTYPE if dtype is None else dtype
    return xp.zeros(shape, dtype)""",
    """class Layer:
    def forward(self, x):
        xp = backend.xp
        return xp.zeros(x.shape, dtype=backend.DTYPE)""",
    "x: backend.xp.ndarray",
    "def f(x: xp.ndarray) -> backend.xp.ndarray: pass",
    "@backend.no_grad()\ndef f(): pass",
    "@backend.enabled_grad()\ndef f(): pass",
    "from .backend.backend import use_gpu",
    "f = lambda: backend.xp",
    """from lunarlearn.core import get_device, is_gpu, ops
def f():
    mask = ops.ones((3, 3))
    device = get_device()
    if is_gpu(): ...
    return mask, device""",
])
def test_guard_allows_runtime_reads_and_annotations(source):
    assert not _violations(source)


def test_no_module_level_backend_aliases():
    violations = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        if path == _BACKEND:
            continue
        for lineno, expression in _violations(path.read_bytes(), str(path)):
            violations.append(f"{path.relative_to(_PACKAGE)}:{lineno}: {expression}")

    assert not violations, "Import-time backend snapshots:\n" + "\n".join(violations)
