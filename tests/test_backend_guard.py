"""Guard runtime backend switches against module-level snapshots."""

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_NAMES = {"xp", "DTYPE", "C_DTYPE", "MIXED_PRECISION"}


class _BackendAliases(ast.NodeVisitor):
    """Find assignments in module scope, including within control flow."""

    def __init__(self):
        self.violations = []

    def visit_Assign(self, node):
        self._check_assignment(node.targets, node.value, node.lineno)

    def visit_AnnAssign(self, node):
        self._check_assignment([node.target], node.value, node.lineno)

    def visit_FunctionDef(self, node):
        """Skip local scopes."""

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def _check_assignment(self, targets, value, lineno):
        if (
            isinstance(value, ast.Attribute)
            and isinstance(value.value, ast.Name)
            and value.value.id == "backend"
            and value.attr in _BACKEND_NAMES
        ):
            for target in targets:
                if isinstance(target, ast.Name) and target.id == value.attr:
                    self.violations.append((lineno, target.id))


@pytest.mark.xfail(strict=True, reason="K-004", raises=AssertionError)
def test_no_module_level_backend_aliases():
    violations = []
    for path in sorted((_ROOT / "lunarlearn").rglob("*.py")):
        visitor = _BackendAliases()
        visitor.visit(ast.parse(path.read_bytes(), filename=str(path)))
        for lineno, name in visitor.violations:
            violations.append(
                f"{path.relative_to(_ROOT)}:{lineno}: {name} = backend.{name}"
            )

    assert not violations, "Module-level backend aliases:\n" + "\n".join(violations)
