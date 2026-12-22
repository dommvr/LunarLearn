"""Run the benchmark script in its quick CPU mode and check the JSON it writes."""

import json

from scripts import benchmark


def test_quick_mode_writes_complete_json(lunar, tmp_path):
    output = tmp_path / "bench.json"
    benchmark.main(["--quick", "--output", str(output)])
    document = json.loads(output.read_text(encoding="utf-8"))

    assert document["devices"] == ["cpu"]
    assert document["code"] != "unknown"
    assert document["cpu"]["logical_cpus"] >= 1
    # The quick mode is meant for tests and smoke checks: a few seconds at most.
    assert document["elapsed_s"] < 5

    models = {(m["model"], m["amp"]): m for m in document["models"]}
    assert set(models) == {("m1", False), ("m2", False), ("m3", False)}
    for entry in models.values():
        assert entry["device"] == "cpu"
        assert entry["step"]["n"] == document["settings"]["steps"]
        assert 0 < entry["step"]["min_ms"] <= entry["step"]["median_ms"] <= entry["step"]["max_ms"]

    ops = {entry["op"]: entry for entry in document["ops"]}
    assert set(ops) == {"matmul", "conv2d_im2col", "softmax", "layernorm", "gelu", "embedding", "adam_step"}
    for name, entry in ops.items():
        timed = ("step",) if name == "adam_step" else ("forward", "backward")
        for key in timed:
            assert entry[key]["median_ms"] > 0
            assert entry[key]["n"] == document["settings"]["repeats"]
        # GPU event times exist only on the GPU.
        assert entry.get("forward_gpu", entry.get("step_gpu")) is None


def test_profile_restores_library_functions(lunar, tmp_path):
    from lunarlearn.core.tensor import ops
    from lunarlearn.core.tensor.tensor import Tensor

    originals = (ops._record_backward, ops._matmul_impl, Tensor.backward, Tensor._copy)
    output = tmp_path / "profile.json"
    benchmark.main(["--quick", "--profile", "m3", "--steps", "2", "--output", str(output)])

    assert (ops._record_backward, ops._matmul_impl, Tensor.backward, Tensor._copy) == originals
    (entry,) = json.loads(output.read_text(encoding="utf-8"))["models"]
    categories = {c["category"]: c for c in entry["profile"]["categories"]}
    # Forward and backward of each matrix product are charged to matmul.
    assert categories["matmul"]["calls_per_step"] > 0
    assert {"normalization", "optimizer", "backward (other ops)"} <= set(categories)
    assert entry["profile"]["sum_of_categories_ms"] <= entry["step"]["max_ms"] * 1.5
