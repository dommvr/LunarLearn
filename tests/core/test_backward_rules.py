"""Guard the differentiable backward contract for new operations and fusions."""

import ast
from pathlib import Path


_PACKAGE = Path(__file__).resolve().parents[2] / "lunarlearn"
_OPS = _PACKAGE / "core/tensor/ops.py"
# D8 excludes these operations. The two public custom operations and norm
# select a rule at runtime, so their calls must still pass rules explicitly.
_ARRAY_ONLY = {"_inv_impl", "_det_impl", "_einsum_impl", "_svd_impl",
               "_renorm_impl", "_scatter_impl", "_solve_impl"}


def _call_name(call):
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr


def _has_joint_rule(fn):
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if _call_name(node.value) == "_composite_rule":
            return any(isinstance(t, ast.Attribute) and t.attr == "_tensor_rules" for t in node.targets)
    return False


def test_record_backward_requires_rules():
    missing = []
    for path in _PACKAGE.rglob("*.py"):
        if "quantization" in path.relative_to(_PACKAGE).parts:
            continue
        source = path.read_bytes()
        if b"_record_backward" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        # Include nested functions, e.g. the factory for the three SVD outputs.
        exempt = set()
        if path == _OPS:
            for fn in tree.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                # Fusions assign one joint rule instead of a rule per operand.
                if fn.name in _ARRAY_ONLY or (fn.name == "_record_fusion" and _has_joint_rule(fn)):
                    exempt.update(ast.walk(fn))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node in exempt or _call_name(node) != "_record_backward":
                continue
            if any(k.arg == "rules" and not isinstance(k.value, ast.Constant) for k in node.keywords):
                continue
            missing.append((path.relative_to(_PACKAGE).as_posix(), node.lineno))

    assert not missing, f"Missing differentiable backward rules at {missing}"
