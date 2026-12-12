"""Check that the operation registry stays aligned with the public module."""

import inspect

import numpy as np

from tests.core.ops_registry import OPS


def test_registry_covers_public_operations():
    from lunarlearn.core.tensor import ops

    public = {
        name: fn
        for name, fn in inspect.getmembers(ops, inspect.isfunction)
        if not name.startswith("_") and fn.__module__ == ops.__name__
    }
    assert len({spec.name for spec in OPS}) == len(OPS)
    registered = {spec.name for spec in OPS}
    planned = {spec.name for spec in OPS if spec.planned}
    assert registered == public.keys() | planned
    assert {spec.group for spec in OPS} == set("ABCD")

    for spec in OPS:
        signature = (
            inspect.signature(public[spec.name]) if spec.name in public else None
        )
        cases = spec.inputs()
        assert cases, spec.name
        assert len({case.name for case in cases}) == len(cases), spec.name
        for case in cases:
            if signature is not None:
                signature.bind(*case.args, **case.kwargs)
            for i in spec.grad_args:
                assert 0 <= i < len(case.args), (spec.name, case.name, i)
                operand = case.args[i]
                arrays = operand if isinstance(operand, (list, tuple)) else (operand,)
                assert arrays and all(
                    isinstance(array, np.ndarray) and array.dtype.kind == "f"
                    for array in arrays
                ), (spec.name, case.name, i)
