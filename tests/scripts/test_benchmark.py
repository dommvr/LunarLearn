"""Run the benchmark script in its quick CPU mode and check the JSON it writes."""

import json

import pytest

from scripts import benchmark


@pytest.mark.parametrize("args, expected", [([], "on"), (["--kernels", "off"], "off")])
def test_kernel_selection_applies_to_measurement_and_json(lunar, tmp_path, monkeypatch, args, expected):
    seen = []

    def measure(*args):
        seen.append(benchmark.backend.CUSTOM_KERNELS)
        return []

    monkeypatch.setattr(benchmark, "run_ops", measure)
    path = tmp_path / "kernels.json"
    benchmark.main(["--quick", "--suite", "ops", "--output", str(path), *args])
    assert seen == [expected == "on"]
    assert json.loads(path.read_text(encoding="utf-8"))["settings"]["kernels"] == expected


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


def test_fusion_cases_and_attention_profile(lunar, tmp_path):
    output = tmp_path / "fusions.json"
    names = ["rotary", "gelu", "swish", "swiglu"]
    benchmark.main(["--quick", "--suite", "ops", "--ops", *names, "--output", str(output)])
    entries = json.loads(output.read_text(encoding="utf-8"))["ops"]
    assert {row["op"] for row in entries} == set(names)
    for row in entries:
        assert row["forward"]["median_ms"] > 0 and row["backward"]["median_ms"] > 0

    benchmark.main(["--quick", "--profile", "m3", "--output", str(output)])
    model, = json.loads(output.read_text(encoding="utf-8"))["models"]
    categories = {c["category"]: c for c in model["profile"]["categories"]}
    for name in ("attention scores", "softmax", "matmul"):
        assert categories[name]["host_ms_per_step"] > 0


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


@pytest.mark.gpu
def test_casts_of_each_weight(lunar, gpu, monkeypatch):
    monkeypatch.setattr(benchmark.amp, "STATE", benchmark.amp._AmpState())
    originals = (gpu.ndarray.astype, benchmark.amp.dispatch_amp, benchmark.Parameter.to_compute,
                 benchmark.BaseLayer.__call__, benchmark.Tensor._parent_grads)

    def weight_casts(name):
        casts = benchmark.count_casts(name, steps=2, warmup=1, quick=True)["casts"]
        rows = [row for row in casts["casts"] if row["caller"] == "to_compute"]
        assert {(row["from"], row["to"]) for row in rows} == {("float32", "float16")}
        assert casts["casts_per_step"] == sum(row["calls_per_step"] for row in casts["casts"])
        return sum(row["calls_per_step"] for row in rows), sum(row["repeated_per_step"] for row in rows)

    # M1 has two weights and two biases. In M3 the embedding table is also the output projection:
    # 1 table + 4 attention weights + 2 dense layers with bias + 1 output bias, and the table again.
    assert weight_casts("m1") == (4, 0)
    assert weight_casts("m3") == (1 + 4 + 4 + 1 + 1, 1)
    assert (gpu.ndarray.astype, benchmark.amp.dispatch_amp, benchmark.Parameter.to_compute,
            benchmark.BaseLayer.__call__, benchmark.Tensor._parent_grads) == originals


@pytest.mark.parametrize("arguments", [["--casts", "--quick"], ["--casts", "--device", "cpu"]])
def test_casts_require_a_gpu(arguments, capsys):
    with pytest.raises(SystemExit):
        benchmark.parse_args(arguments)
    assert "--casts requires --device gpu" in capsys.readouterr().err


def test_large_gpt_runs_only_on_request(lunar, tmp_path):
    assert "m3l" not in benchmark.parse_args(["--quick"]).models
    output = tmp_path / "m3l.json"
    benchmark.main(["--quick", "--suite", "models", "--models", "m3l", "--output", str(output)])
    (entry,) = json.loads(output.read_text(encoding="utf-8"))["models"]
    assert (entry["model"], entry["tokens"]) == ("m3l", "text")
    assert entry["step"]["n"] == 3
    # The full size is the point of the model: every matrix dimension is divisible by 64.
    full = benchmark.MODELS["m3l"]["full"]
    assert all(full[key] % 64 == 0 for key in ("batch", "context", "vocab", "d_model", "ff"))
    assert full["d_model"] // full["heads"] % 64 == 0
