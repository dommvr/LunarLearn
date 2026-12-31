"""Measure LunarLearn training steps and single operations on CPU and GPU.

The benchmark answers two questions: how long one training step of the three
milestone models takes (M1 MLP, M2 CNN, M3 character GPT, with and without
mixed precision, and on request M3L, a GPT large enough to gain from it), and
how long the forward and backward passes of a few operations take for several
sizes (matmul, conv2d through im2col, softmax, LayerNorm, rotary, GELU, Swish,
SwiGLU, embedding and an Adam step).

Every measurement warms up first, synchronizes the GPU before reading the clock
and reports the median and mean of the repetitions. On the GPU an operation also
gets its time from CUDA events. Events measure the GPU timeline, including the
gaps while the GPU waits for Python to launch the next kernel, so for small
operations they are close to the wall time. The time spent inside kernels
comes from Nsight Systems (see below).

The synthetic M3 tokens follow text-like frequencies by default (`--tokens text`).
Repeated IDs make the embedding backward add many gradients to the same row. The
sums run in float32 also under mixed precision, because atomic float16 additions
to a few rows are much slower; compare with `--tokens uniform`.

Run from the repository root with LunarLearn installed:
    python scripts/benchmark.py --quick                       # tiny shapes on CPU, a few seconds
    python scripts/benchmark.py --device gpu --output gpu.json
    python scripts/benchmark.py --device cpu --suite ops --output cpu.json
    python scripts/benchmark.py --device gpu --profile m3 --amp both --output m3.json
    python scripts/benchmark.py --device gpu --suite models --models m3l --amp both

`--profile` splits the host time of the M2 or M3 step into categories (matrix
products, im2col/col2im, normalization, dtype casts, loss scaler checks, ...)
and marks them with NVTX ranges. Under Nsight Systems, the measured steps
are the capture range:
    nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o m3 \\
        python scripts/benchmark.py --device gpu --profile m3 --amp on --nvtx

`--casts` lists the array casts of a mixed precision step instead of its time: who
asked for them, from and to which dtype, and which repeat a conversion of the same array.
    python scripts/benchmark.py --device gpu --casts --models m2 m3 --steps 3 --output casts.json

The models use synthetic data with the shapes of examples/01-03, already on the
device, so the times exclude data loading. The result is one JSON document
with the device, library versions and the code version.
"""

import argparse
import contextlib
import functools
import io
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    # Allow `python scripts/benchmark.py` from a checkout without installation.
    sys.path.insert(0, str(ROOT))

from lunarlearn.amp import amp  # noqa: E402
from lunarlearn.core import Parameter, Tensor, ops, synchronize  # noqa: E402
from lunarlearn.core.backend import backend  # noqa: E402
from lunarlearn.nn import Module, Sequential  # noqa: E402
from lunarlearn.nn.activations.activations import gelu, swish  # noqa: E402
from lunarlearn.nn.transformer.utils.positional_encoding import _rotate_pairs  # noqa: E402
from lunarlearn.nn.transformer.feedforward import _swiglu  # noqa: E402
from lunarlearn.nn.layers import (  # noqa: E402
    BaseLayer,
    BatchNorm2D,
    Conv2D,
    Dense,
    Embedding,
    Flatten,
    GlobalAveragePool2D,
    LayerNorm,
    MaxPool2D,
    ReLU,
)
from lunarlearn.nn.loss import CrossEntropy  # noqa: E402
from lunarlearn.nn.optim.optimizers import Adam  # noqa: E402
from lunarlearn.nn.transformer import Transformer  # noqa: E402
from lunarlearn.train import Trainer  # noqa: E402

SEED = 42
SCHEMA_VERSION = 1


# =====================================================================
# Run description: device, versions and code version
# =====================================================================
def code_version(root=ROOT):
    """Name the commit and whether the tree had changes, as remote_gpu.py does.

    A copy synced by scripts/remote_gpu.py has no .git directory. It carries
    the description of the local tree in `.remote_source` instead.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{head} + uncommitted changes" if dirty else f"{head} (clean)"
    except (OSError, subprocess.CalledProcessError):
        source = root / ".remote_source"
        return source.read_text().strip() if source.is_file() else "unknown"


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _usable_cpus():
    """CPUs this process may run on; containers often allow fewer than the host has."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # Windows and macOS
        return os.cpu_count()


def _cpu_quota():
    """CPU time limit of a Linux container in CPUs, or None without a limit.

    A container can see all host CPUs and still get time for fewer. BLAS
    libraries start one thread per visible CPU, so they then oversubscribe.
    """
    candidates = [("/sys/fs/cgroup/cpu.max", None),  # cgroup v2: "<quota> <period>" or "max <period>"
                  ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")]
    for quota_file, period_file in candidates:
        try:
            fields = Path(quota_file).read_text().split()
            if period_file is not None:
                fields.append(Path(period_file).read_text().strip())
        except OSError:
            continue
        if fields[0] in ("max", "-1"):
            return None
        return round(int(fields[0]) / int(fields[1]), 2)
    return None


def describe_run(devices):
    """Collect what the reader needs to compare two result files."""
    info = {
        "schema_version": SCHEMA_VERSION,
        "code": code_version(),
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": {"model": _cpu_model(), "logical_cpus": os.cpu_count(), "usable_cpus": _usable_cpus(),
                "quota_cpus": _cpu_quota()},
        # Thread counts of NumPy's BLAS and the TF32 switch change the results.
        "env": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUPY_TF32", "CUPY_CACHE_DIR")},
        "devices": list(devices),
    }
    if "gpu" in devices:
        import cupy

        props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
        info["gpu"] = {
            "name": props["name"].decode(errors="ignore"),
            "compute_capability": f"{props['major']}.{props['minor']}",
            "memory_mib": props["totalGlobalMem"] // 2**20,
            "driver": cupy.cuda.runtime.driverGetVersion(),
            "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
            "cupy": cupy.__version__,
        }
    return info


def select_device(device, mixed_precision=False):
    """Switch the backend to one device in float32 with a fixed seed."""
    if device == "gpu":
        backend.use_gpu()
    else:
        backend.use_cpu()
    backend.set_dtype("float32")
    backend.set_seed(SEED)
    backend.set_mixed_precision(mixed_precision)


# =====================================================================
# Timing helpers
# =====================================================================
class _Clock:
    """Wall time between synchronized points, plus GPU time from CUDA events."""

    def __init__(self, device):
        self.gpu = device == "gpu"
        if self.gpu:
            import cupy

            self._cupy = cupy

    def start(self):
        synchronize()
        event = None
        if self.gpu:
            event = self._cupy.cuda.Event()
            event.record()
        return time.perf_counter(), event

    def stop(self, mark):
        """Return (wall_ms, gpu_ms) since `mark`; gpu_ms is None on CPU."""
        wall_start, event_start = mark
        gpu_ms = None
        if self.gpu:
            event_end = self._cupy.cuda.Event()
            event_end.record()
            event_end.synchronize()
            gpu_ms = self._cupy.cuda.get_elapsed_time(event_start, event_end)
        synchronize()
        return 1000 * (time.perf_counter() - wall_start), gpu_ms


def _summary(values):
    """Median, mean and spread of a list of milliseconds, rounded for reading.

    The median ignores rare pauses (garbage collection, pool growth); the
    mean includes them, like an epoch time does.
    """
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "median_ms": round(median(values), 4),
        "mean_ms": round(sum(values) / len(values), 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "n": len(values),
    }


# =====================================================================
# Models M1-M3 (architectures of examples/01-03)
# =====================================================================
class _CharGPT(Module):
    """Decoder-only Transformer returning one row of logits per position, as in example 03."""

    def __init__(self, vocab_size, context, d_model, n_heads, n_layers, ff_dim):
        super().__init__()
        self.gpt = Transformer(
            decoder_only=True, vocab_size=vocab_size, max_len=context, pos_mode="rotary",
            d_model=d_model, n_heads=n_heads, n_dec_layers=n_layers, ff_dim=ff_dim,
        )

    def forward(self, tokens):
        logits, _, _ = self.gpt(tokens)
        # (B, T, V) -> (B * T, V): each position is one classification example.
        return logits.reshape(-1, logits.shape[-1])


def _mlp():
    return Sequential(Flatten(), Dense(256, activation="relu"), Dense(10))


def _cnn(filters):
    layers = []
    for i, f in enumerate(filters, start=1):
        layers.extend([Conv2D(f, 3, padding=1, bias=False), BatchNorm2D(), ReLU()])
        if i in (1, 3, 4):
            layers.append(MaxPool2D(2, 2))
    return Sequential(*layers, GlobalAveragePool2D(), Dense(10))


def _image_batches(count, batch, shape, classes=10):
    xp = backend.xp
    rng = np.random.default_rng(SEED)
    return [
        (Tensor(xp.asarray(rng.standard_normal((batch, *shape), dtype=np.float32))),
         Tensor(xp.asarray(rng.integers(classes, size=batch)), dtype=xp.int64))
        for _ in range(count)
    ]


# Character frequencies in English text fall roughly like 1 / rank**0.85: with 65 symbols the
# two most frequent get 15.6% and 8.6% of positions (Tiny Shakespeare: space 15.0%, 'e' 9.3%).
# The skew matters: the embedding backward sums the gradients of repeated IDs with atomic
# additions, which are much slower in float16 when many positions hit the same row.
TEXT_ZIPF_EXPONENT = 0.85


def _token_ids(rng, vocab, size, tokens):
    """Draw token IDs uniformly or with text-like frequencies (`tokens` = 'uniform' or 'text')."""
    if tokens == "uniform":
        return rng.integers(vocab, size=size)
    weights = 1.0 / np.arange(1, vocab + 1) ** TEXT_ZIPF_EXPONENT
    return rng.choice(vocab, size=size, p=weights / weights.sum())


def _token_batches(count, batch, context, vocab, tokens="text"):
    xp = backend.xp
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(count):
        windows = _token_ids(rng, vocab, (batch, context + 1), tokens)
        batches.append((Tensor(xp.asarray(windows[:, :-1]), dtype=xp.int64),
                        Tensor(xp.asarray(windows[:, 1:].reshape(-1)), dtype=xp.int64)))
    return batches


# Full sizes follow the examples. Quick sizes keep the structure but finish in milliseconds.
MODELS = {
    "m1": {
        "full": {"batch": 128},
        "quick": {"batch": 16},
        "build": lambda s: (_mlp(), Adam(1e-3)),
        "data": lambda s, n, tokens: _image_batches(n, s["batch"], (1, 28, 28)),
        "describe": lambda s: f"MLP 784-256-10, batch {s['batch']}",
    },
    "m2": {
        "full": {"batch": 128, "size": 32, "filters": (32, 48, 64, 96, 128, 128)},
        "quick": {"batch": 4, "size": 16, "filters": (4, 4, 8, 8, 8, 8)},
        "build": lambda s: (_cnn(s["filters"]), Adam(2e-3)),
        "data": lambda s, n, tokens: _image_batches(n, s["batch"], (3, s["size"], s["size"])),
        "describe": lambda s: f"CNN {s['filters']} on 3x{s['size']}x{s['size']}, batch {s['batch']}",
    },
    "m3": {
        "full": {"batch": 64, "context": 128, "vocab": 65, "d_model": 128, "heads": 4, "layers": 4, "ff": 512},
        "quick": {"batch": 2, "context": 16, "vocab": 65, "d_model": 16, "heads": 2, "layers": 1, "ff": 32},
        "build": lambda s: (_CharGPT(s["vocab"], s["context"], s["d_model"], s["heads"], s["layers"], s["ff"]),
                            Adam(0.0015, beta2=0.99)),
        "data": lambda s, n, tokens: _token_batches(n, s["batch"], s["context"], s["vocab"], tokens),
        "describe": lambda s: (f"GPT d{s['d_model']} h{s['heads']} L{s['layers']} ff{s['ff']}, "
                               f"context {s['context']}, batch {s['batch']}"),
    },
}
# A larger GPT, only on request. Tensor Cores need large matrix products to outweigh the cost of
# casts and loss scaling, and M3 is too small for that. All widths are divisible by 64, and the
# vocabulary of 65 characters is padded to 128 rows, so that GEMMs run at full speed.
MODELS["m3l"] = {
    **MODELS["m3"],
    "full": {"batch": 64, "context": 256, "vocab": 128, "d_model": 512, "heads": 8, "layers": 4, "ff": 2048},
    "quick": {"batch": 2, "context": 16, "vocab": 128, "d_model": 64, "heads": 2, "layers": 1, "ff": 128},
    # The padding rows never occur in the data.
    "data": lambda s, n, tokens: _token_batches(n, s["batch"], s["context"], 65, tokens),
}
DEFAULT_MODELS = ("m1", "m2", "m3")


def time_training(name, device, use_amp, steps, warmup, quick, tokens="text", on_measure=None, on_step=None):
    """Median wall time of one `Trainer` step after `warmup` steps.

    A hook synchronizes the device and reads the clock at the start of each
    batch, so step i lasts from the start of batch i to the start of batch i + 1.
    That covers forward, loss, backward, loss scaling and the optimizer step.

    Args:
        tokens (str): 'text' for text-like token frequencies in M3 and M3L, 'uniform' for uniform IDs.
        on_measure (callable, optional): Called with True when the first
            measured step starts and with False after the last one (profiling).
        on_step (callable, optional): Called without arguments at the start of every step.
    """
    spec = MODELS[name]
    sizes = spec["quick" if quick else "full"]
    select_device(device, mixed_precision=use_amp)
    model, optimizer = spec["build"](sizes)
    # One extra batch closes the last measured interval.
    batches = spec["data"](sizes, warmup + steps + 1, tokens)
    trainer = Trainer(model, optimizer, CrossEntropy())
    marks = []

    def on_batch_start(trainer, batch, **kwargs):
        synchronize()
        marks.append(time.perf_counter())
        if on_measure is not None and batch in (warmup, warmup + steps):
            on_measure(batch == warmup)
        if on_step is not None:
            on_step()

    trainer.register_hook("on_batch_start", on_batch_start)
    output = io.StringIO()
    # The progress bar and AMP overflow messages go to stdout, which may hold the JSON.
    with contextlib.redirect_stdout(output):
        trainer.train(batches, epochs=1, train_amp=use_amp)
    synchronize()

    times = [1000 * (b - a) for a, b in zip(marks[warmup:-1], marks[warmup + 1:], strict=True)]
    result = {
        "model": name,
        "description": spec["describe"](sizes),
        "device": device,
        "amp": use_amp,
        "tokens": tokens if name in ("m3", "m3l") else None,
        "warmup_steps": warmup,
        "step": _summary(times),
        "overflow_steps": output.getvalue().count("[AMP] Overflow"),
    }
    if use_amp:
        result["final_scale"] = float(amp.STATE.scaler.scale)
    if device == "gpu":
        import cupy

        result["pool_mib"] = round(cupy.get_default_memory_pool().total_bytes() / 2**20, 1)
    return result


# =====================================================================
# Single operations, forward and backward
# =====================================================================
def _randn(shape, scale=1.0):
    xp = backend.xp
    rng = np.random.default_rng(SEED)
    data = xp.asarray((scale * rng.standard_normal(shape)).astype(np.float32))
    return Tensor(data, requires_grad=True)


def _matmul_case(m, k, n, batch=None):
    lead = () if batch is None else (batch,)
    a, b = _randn((*lead, m, k)), _randn((*lead, k, n))
    return (a, b), lambda: ops.matmul(a, b)


def _conv_case(batch, c_in, c_out, size):
    x = _randn((batch, c_in, size, size))
    layer = Conv2D(c_out, 3, padding=1, bias=False)
    layer(x)  # create the weights outside the timed region
    return (x, layer.W), lambda: layer(x)


def _softmax_case(shape):
    x = _randn(shape)
    return (x,), lambda: ops.softmax(x, axis=-1)


def _layernorm_case(shape):
    x = _randn(shape)
    layer = LayerNorm()
    layer(x)
    return (x, layer.W, layer.b), lambda: layer(x)


def _gelu_case(shape, approximate=True):
    x = _randn(shape)
    return (x,), lambda: gelu(x, approximate=approximate)


def _rotary_case(shape):
    x = _randn(shape)
    return (x,), lambda: _rotate_pairs(x, 0)


def _swish_case(shape):
    x = _randn(shape)
    return (x,), lambda: swish(x)


def _swiglu_case(shape):
    a, b = _randn(shape), _randn(shape, scale=0.5)
    return (a, b), lambda: _swiglu(a, b)


def _embedding_case(batch, context, vocab, dim, tokens):
    rng = np.random.default_rng(SEED)
    ids = Tensor(backend.xp.asarray(_token_ids(rng, vocab, (batch, context), tokens)), dtype=backend.xp.int64)
    layer = Embedding(vocab, dim)
    layer(ids)
    return (layer.W,), lambda: layer(ids)


# Sizes named after the model that uses them; "full" and "quick" lists per operation.
OPS = {
    "matmul": {
        "full": [("512x512x512", lambda: _matmul_case(512, 512, 512)),
                 ("2048x2048x2048", lambda: _matmul_case(2048, 2048, 2048)),
                 ("m3_ffn 8192x128x512", lambda: _matmul_case(8192, 128, 512)),
                 ("m3_scores 256x(128x32x128)", lambda: _matmul_case(128, 32, 128, batch=256))],
        "quick": [("32x32x32", lambda: _matmul_case(32, 32, 32))],
    },
    "conv2d_im2col": {
        "full": [("m2_conv1 128x3->32 32x32", lambda: _conv_case(128, 3, 32, 32)),
                 ("m2_conv2 128x32->48 16x16", lambda: _conv_case(128, 32, 48, 16)),
                 ("m2_conv5 128x96->128 4x4", lambda: _conv_case(128, 96, 128, 4))],
        "quick": [("2x3->4 8x8", lambda: _conv_case(2, 3, 4, 8))],
    },
    "softmax": {
        "full": [("m3_attention 64x4x128x128", lambda: _softmax_case((64, 4, 128, 128))),
                 ("1024x1024", lambda: _softmax_case((1024, 1024)))],
        "quick": [("8x16", lambda: _softmax_case((8, 16)))],
    },
    "layernorm": {
        "full": [("m3 64x128x128", lambda: _layernorm_case((64, 128, 128))),
                 ("8192x512", lambda: _layernorm_case((8192, 512)))],
        "quick": [("8x16", lambda: _layernorm_case((8, 16)))],
    },
    "rotary": {
        "full": [("m3 64x4x128x32", lambda: _rotary_case((64, 4, 128, 32)))],
        "quick": [("1x2x4x8", lambda: _rotary_case((1, 2, 4, 8)))],
    },
    "swish": {
        "full": [("ffn 64x128x512", lambda: _swish_case((64, 128, 512)))],
        "quick": [("8x16", lambda: _swish_case((8, 16)))],
    },
    "swiglu": {
        "full": [("llama 64x128x512", lambda: _swiglu_case((64, 128, 512)))],
        "quick": [("8x16", lambda: _swiglu_case((8, 16)))],
    },
    "gelu": {
        "full": [("m3_ffn 64x128x512", lambda: _gelu_case((64, 128, 512))),
                 ("exact 64x128x512", lambda: _gelu_case((64, 128, 512), False)),
                 ("1024x1024", lambda: _gelu_case((1024, 1024)))],
        "quick": [("8x16", lambda: _gelu_case((8, 16)))],
    },
    # Backward sums the rows of repeated IDs (add.at); text-like IDs repeat a few rows often.
    "embedding": {
        "full": [("m3 64x128 ids, 65x128 table, text", lambda: _embedding_case(64, 128, 65, 128, "text")),
                 ("m3 64x128 ids, 65x128 table, uniform", lambda: _embedding_case(64, 128, 65, 128, "uniform"))],
        "quick": [("2x8 ids, 65x8 table, text", lambda: _embedding_case(2, 8, 65, 8, "text"))],
    },
}

ADAM_CASES = {
    # (number of tensors, elements per tensor): M3 has ~50 parameters, most below 70k elements.
    "full": [("1 x 1M", (1, 1_000_000)), ("50 x 16k", (50, 16_384)), ("200 x 4k", (200, 4096))],
    "quick": [("4 x 256", (4, 256))],
}


def time_op(build, device, use_amp, repeats, warmup):
    """Median forward and backward time of one operation case."""
    clock = _Clock(device)
    inputs, forward = build()
    forwards, backwards, gpu_forwards, gpu_backwards = [], [], [], []
    for i in range(warmup + repeats):
        for t in inputs:
            t.grad = None
        mark = clock.start()
        with amp.autocast(enabled=use_amp):
            out = forward()
        f_wall, f_gpu = clock.stop(mark)
        grad = backend.xp.ones(out.shape, dtype=out.dtype)
        mark = clock.start()
        out.backward(grad)
        b_wall, b_gpu = clock.stop(mark)
        if i >= warmup:
            forwards.append(f_wall)
            backwards.append(b_wall)
            gpu_forwards.append(f_gpu)
            gpu_backwards.append(b_gpu)
    return {
        "output_dtype": str(out.dtype),
        "forward": _summary(forwards),
        "backward": _summary(backwards),
        "forward_gpu": _summary(gpu_forwards),
        "backward_gpu": _summary(gpu_backwards),
    }


def time_adam(count, size, device, repeats, warmup):
    """Median time of one Adam step over `count` parameters of `size` elements."""
    xp = backend.xp
    clock = _Clock(device)
    params = []
    for _ in range(count):
        p = Parameter(xp.zeros(size, dtype=xp.float32))
        p.grad = xp.full(size, 0.01, dtype=xp.float32)
        params.append(p)
    optimizer = Adam(1e-3)
    walls, gpus = [], []
    for i in range(warmup + repeats):
        mark = clock.start()
        optimizer.step(params)
        wall, gpu = clock.stop(mark)
        if i >= warmup:
            walls.append(wall)
            gpus.append(gpu)
    return {"step": _summary(walls), "step_gpu": _summary(gpus)}


def time_raw_gemm(m, k, n, repeats):
    """CuPy matmul alone in float32 and float16, without autograd (Tensor Core check)."""
    import cupy
    from cupyx.profiler import benchmark

    rng = np.random.default_rng(SEED)
    result = {}
    for dtype in ("float32", "float16"):
        a = cupy.asarray(rng.standard_normal((m, k)), dtype=dtype)
        b = cupy.asarray(rng.standard_normal((k, n)), dtype=dtype)
        run = benchmark(cupy.matmul, (a, b), n_repeat=repeats, n_warmup=max(3, repeats // 5))
        gpu_ms = float(np.median(run.gpu_times[0])) * 1000
        result[dtype] = {
            "gpu_median_ms": round(gpu_ms, 4),
            "cpu_median_ms": round(float(np.median(run.cpu_times)) * 1000, 4),
            "tflops": round(2 * m * k * n / (gpu_ms / 1000) / 1e12, 2),
        }
    result["float16_speedup"] = round(result["float32"]["gpu_median_ms"] / result["float16"]["gpu_median_ms"], 2)
    return result


def time_raw_cast(shape, repeats):
    """CuPy float32 -> float16 copy, the cast AMP adds at the edge of each half operation."""
    import cupy
    from cupyx.profiler import benchmark

    x = cupy.ones(shape, dtype=cupy.float32)
    run = benchmark(x.astype, ("float16",), n_repeat=repeats, n_warmup=max(3, repeats // 5))
    return {
        "gpu_median_ms": round(float(np.median(run.gpu_times[0])) * 1000, 4),
        "cpu_median_ms": round(float(np.median(run.cpu_times)) * 1000, 4),
    }


RAW_GEMMS = [("m3_qkv 8192x128x128", (8192, 128, 128)), ("m3_ffn_up 8192x128x512", (8192, 128, 512)),
             ("m3_ffn_down 8192x512x128", (8192, 512, 128)), ("m3_logits 8192x128x65", (8192, 128, 65)),
             ("m2_conv2 48x288x32768", (48, 288, 32768)), ("4096x4096x4096", (4096, 4096, 4096))]


def run_ops(device, amp_modes, repeats, warmup, quick, only=None):
    results = []
    size_key = "quick" if quick else "full"
    for name, spec in OPS.items():
        # Keep the default quick smoke suite small. Extra fusions are selectable with --ops.
        if quick and not only and name in ("rotary", "swish", "swiglu"):
            continue
        if only and name not in only:
            continue
        for use_amp in amp_modes:
            select_device(device, mixed_precision=use_amp)
            for label, build in spec[size_key]:
                entry = {"op": name, "size": label, "device": device, "amp": use_amp}
                entry.update(time_op(build, device, use_amp, repeats, warmup))
                results.append(entry)
    if not only or "adam" in only:
        select_device(device)
        for label, (count, size) in ADAM_CASES[size_key]:
            entry = {"op": "adam_step", "size": label, "device": device, "amp": False}
            entry.update(time_adam(count, size, device, repeats, warmup))
            results.append(entry)
    if device == "gpu" and not quick:
        for label, (m, k, n) in RAW_GEMMS:
            results.append({"op": "cupy_matmul", "size": label, "device": device,
                            **time_raw_gemm(m, k, n, max(repeats, 50))})
        results.append({"op": "cupy_astype_f32_to_f16", "size": "8192x512", "device": device,
                        **time_raw_cast((8192, 512), max(repeats, 50))})
    return results


# =====================================================================
# Profile: host time of one training step by category
# =====================================================================
# (module path, attribute, category, backward rules recorded inside inherit the category)
_PROFILE_TARGETS = [
    ("lunarlearn.core.tensor.ops", "_matmul_impl", "matmul", True),
    ("lunarlearn.core.tensor.ops", "_dot_impl", "matmul", True),
    ("lunarlearn.core.tensor.ops", "_im2col_impl", "im2col/col2im", True),
    ("lunarlearn.core.tensor.ops", "_col2im_impl", "im2col/col2im", True),
    ("lunarlearn.core.tensor.utils", "im2col", "im2col/col2im", True),
    ("lunarlearn.core.tensor.utils", "col2im", "im2col/col2im", True),
    ("lunarlearn.core.tensor.ops", "_softmax_impl", "softmax", True),
    ("lunarlearn.nn.layers.batchnorm.BatchNorm", "forward", "normalization", True),
    ("lunarlearn.nn.layers.layernorm.LayerNorm", "forward", "normalization", True),
    ("lunarlearn.nn.layers.conv_nd.ConvND", "forward", "conv (pad, reshape, transpose)", True),
    ("lunarlearn.nn.transformer.multihead_attention.MultiHeadAttention", "forward",
     "attention (rotary, mask, reshape)", True),
    ("lunarlearn.nn.transformer.attention.scaled_dot_product_attention.ScaledDotProductAttention",
     "_attend", "attention scores", True),
    ("lunarlearn.nn.layers.embedding.Embedding", "forward", "embedding (lookup, add.at backward)", True),
    ("lunarlearn.amp.amp", "_walk_and_cast", "astype, to_compute", True),
    ("lunarlearn.core.tensor.tensor.Tensor", "astype", "astype, to_compute", True),
    ("lunarlearn.core.tensor.parameter.Parameter", "to_compute", "astype, to_compute", True),
    ("lunarlearn.amp.loss_scaler.BaseLossScaler", "scale_loss", "loss scaler: scale", False),
    ("lunarlearn.amp.loss_scaler.BaseLossScaler", "check_if_safe", "loss scaler: check_if_safe", False),
    ("lunarlearn.amp.loss_scaler.DynamicLossScaler", "unscale_grads", "loss scaler: unscale", False),
    ("lunarlearn.nn.loss.loss.CrossEntropy", "forward", "loss", True),
    ("lunarlearn.train.trainer", "accuracy", "accuracy (host sync)", False),
    ("lunarlearn.nn.optim.optimizers.adam.Adam", "step", "optimizer", False),
    ("lunarlearn.core.tensor.tensor.Tensor", "backward", "backward (other ops)", False),
    ("lunarlearn.nn.container.Sequential", "forward", "forward (other ops)", False),
    ("lunarlearn.nn.transformer.transformer.Transformer", "forward", "forward (other ops)", False),
]


def _resolve(path):
    """Import 'package.module' or 'package.module.Class' and return the object."""
    import importlib

    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(path)


class StepProfiler:
    """Exclusive host time per category, measured by wrapping library functions.

    Each wrapped call pushes its category on a stack. Its time minus the time
    of wrapped calls inside it is charged to its category, so nested categories
    are not counted twice. Backward rules recorded inside a category are
    wrapped with the same category, so `matmul` covers both passes.
    Time outside every category (Trainer bookkeeping, `loss.item()`) is the
    step time minus the sum of all categories.

    On the GPU most kernels run asynchronously, so host time is the time to
    launch work, except where the host waits: a `.item()`, `bool()` of a GPU
    array, or a synchronize. With `nvtx=True` each category is also an NVTX
    range, so Nsight Systems can attribute kernel time to it.
    """

    def __init__(self, nvtx=False):
        self.nvtx = None
        if nvtx:
            from cupy.cuda import nvtx as cuda_nvtx

            self.nvtx = cuda_nvtx
        self.active = False
        self.stack = []
        self.host = defaultdict(float)
        self.calls = Counter()
        self._restore = []

    def wrap(self, fn, category):
        profiler = self

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not profiler.active:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            profiler.stack.append([category, 0.0])
            if profiler.nvtx is not None:
                profiler.nvtx.RangePush(category)
            try:
                return fn(*args, **kwargs)
            finally:
                if profiler.nvtx is not None:
                    profiler.nvtx.RangePop()
                _, inner = profiler.stack.pop()
                total = time.perf_counter() - start
                profiler.host[category] += total - inner
                profiler.calls[category] += 1
                if profiler.stack:
                    profiler.stack[-1][1] += total

        return wrapper

    def install(self):
        inherit = set()
        for path, attr, category, inherits in _PROFILE_TARGETS:
            owner = _resolve(path)
            original = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
            setattr(owner, attr, self.wrap(original, category))
            self._restore.append((owner, attr, original))
            if inherits:
                inherit.add(category)

        # Backward rules of ops.py go through _record_backward; give them the category
        # that was active when the forward ran.
        ops_module = _resolve("lunarlearn.core.tensor.ops")
        original_record = ops_module._record_backward
        profiler = self

        def record_backward(out, backward, *parents, rules=None):
            if profiler.active and profiler.stack and profiler.stack[-1][0] in inherit:
                backward = profiler.wrap(backward, profiler.stack[-1][0])
            return original_record(out, backward, *parents, rules=rules)

        ops_module._record_backward = record_backward
        self._restore.append((ops_module, "_record_backward", original_record))

        # Tensor._copy (astype) sets _backward itself; wrap the cast's backward too.
        tensor_class = _resolve("lunarlearn.core.tensor.tensor.Tensor")
        original_copy = tensor_class.__dict__["_copy"]

        def _copy(tensor, data, name):
            out = original_copy(tensor, data, name)
            if profiler.active and name == "astype" and getattr(out, "_backward", None) is not None:
                out._backward = profiler.wrap(out._backward, "astype, to_compute")
            return out

        tensor_class._copy = _copy
        self._restore.append((tensor_class, "_copy", original_copy))

    def uninstall(self):
        for owner, attr, original in reversed(self._restore):
            setattr(owner, attr, original)
        self._restore.clear()


def profile_model(name, device, use_amp, steps, warmup, quick, nvtx, tokens="text"):
    """Run `time_training` with the step profiler and report time per category."""
    profiler = StepProfiler(nvtx=nvtx)
    cuda_profiler = None
    if nvtx:
        from cupy.cuda import profiler as cuda_profiler

    def on_measure(starting):
        profiler.active = starting
        if cuda_profiler is not None:
            # The measured steps are the Nsight Systems capture range.
            (cuda_profiler.start if starting else cuda_profiler.stop)()

    profiler.install()
    try:
        result = time_training(name, device, use_amp, steps, warmup, quick, tokens, on_measure=on_measure)
    finally:
        profiler.active = False
        profiler.uninstall()

    step_ms = result["step"]["median_ms"]
    per_step = {cat: 1000 * seconds / steps for cat, seconds in profiler.host.items()}
    measured_total = 1000 * sum(profiler.host.values()) / steps
    categories = [
        {"category": cat, "host_ms_per_step": round(ms, 3), "calls_per_step": round(profiler.calls[cat] / steps, 1)}
        for cat, ms in sorted(per_step.items(), key=lambda item: -item[1])
    ]
    result["profile"] = {
        "categories": categories,
        "sum_of_categories_ms": round(measured_total, 3),
        "note": ("host time, exclusive; the remainder of the profiled step is Trainer bookkeeping "
                 "and waits outside any category, such as loss.item()"),
    }
    result["profile"]["profiled_step_median_ms"] = step_ms
    return result


# =====================================================================
# Casts: floating-point dtype conversions in one training step
# =====================================================================
class CastCounter:
    """List the `astype` calls on GPU arrays that launch a copy kernel.

    `cupy.ndarray.astype` is wrapped while the counter is installed, so casts of
    operands, weights and gradients are all seen, wherever the library makes them.
    Wrappers around the AMP dispatcher, `Parameter.to_compute`, the layers and the
    backward rules only keep a stack of names that tells who asked for the cast.

    Only conversions between floating dtypes are listed.

    A cast is *repeated* if the same array was already converted to the same dtype
    earlier in the step. Calls that keep the dtype but still copy are counted
    separately as plain copies.
    """

    def __init__(self):
        self.active = False
        self.layers = []
        self.callers = []
        self.seen = {}
        self.casts = Counter()
        self.repeated = Counter()
        self.copies = Counter()
        self._restore = []

    def _record(self, array, result):
        if result is array or array.dtype.kind != "f" or result.dtype.kind != "f":
            return  # astype(copy=False) with the same dtype does no work
        caller = self.callers[-1] if self.callers else "outside operations"
        layer = self.layers[-1] if self.layers else "-"
        key = (layer, caller, str(array.dtype), str(result.dtype), "x".join(map(str, array.shape)) or "scalar")
        if array.dtype == result.dtype:
            self.copies[key] += 1
            return
        self.casts[key] += 1
        # Keep the source alive during the step, so that its id stays unique.
        source = (id(array), str(result.dtype))
        if source in self.seen:
            self.repeated[key] += 1
        self.seen[source] = array

    def _named(self, fn, stack, name):
        """Wrap `fn` so that `name(args)` is on `stack` during the call."""
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            stack.append(name(args))
            try:
                return fn(*args, **kwargs)
            finally:
                stack.pop()
        return wrapper

    def install(self):
        import cupy

        astype = cupy.ndarray.astype
        counter = self

        def counting_astype(array, *args, **kwargs):
            result = astype(array, *args, **kwargs)
            if counter.active:
                counter._record(array, result)
            return result

        targets = [
            (cupy.ndarray, "astype", counting_astype),
            (amp, "dispatch_amp", self._named(amp.dispatch_amp, self.callers, lambda args: args[0])),
            (Parameter, "to_compute", self._named(Parameter.to_compute, self.callers, lambda args: "to_compute")),
            (BaseLayer, "__call__", self._named(BaseLayer.__call__, self.layers, lambda args: type(args[0]).__name__)),
            (Tensor, "_parent_grads", self._named(Tensor._parent_grads, self.callers,
                                                  lambda args: f"backward of {args[0].grad_fn}")),
        ]
        for owner, attr, wrapper in targets:
            self._restore.append((owner, attr, getattr(owner, attr)))
            setattr(owner, attr, wrapper)

    def uninstall(self):
        for owner, attr, original in reversed(self._restore):
            setattr(owner, attr, original)
        self._restore.clear()
        self.seen.clear()


def count_casts(name, steps, warmup, quick, tokens="text"):
    """Run `time_training` with AMP on the GPU and report all casts per step."""
    counter = CastCounter()

    def on_measure(starting):
        counter.active = starting

    counter.install()
    try:
        # Weights change in place between steps, so a cast repeats only within one step.
        result = time_training(name, "gpu", True, steps, warmup, quick, tokens, on_measure=on_measure,
                               on_step=counter.seen.clear)
    finally:
        counter.uninstall()

    def rows(counts):
        fields = ("layer", "caller", "from", "to", "shape")
        return [{**dict(zip(fields, key, strict=True)), "calls_per_step": round(count / steps, 2),
                 "repeated_per_step": round(counter.repeated[key] / steps, 2)}
                for key, count in counts.most_common()]

    result["casts"] = {
        "casts_per_step": round(counter.casts.total() / steps, 2),
        "repeated_per_step": round(counter.repeated.total() / steps, 2),
        "same_dtype_copies_per_step": round(counter.copies.total() / steps, 2),
        "casts": rows(counter.casts),
        "same_dtype_copies": rows(counter.copies),
    }
    return result


# =====================================================================
# Command line
# =====================================================================
def _print_summary(document, stream):
    for entry in document.get("models", []):
        step = entry["step"]
        print(f"{entry['device']:>3} {entry['model']} amp={entry['amp']!s:5} "
              f"step {step['median_ms']:9.3f} ms  ({entry['description']})", file=stream)
        for cat in entry.get("profile", {}).get("categories", []):
            print(f"      {cat['category']:<36} {cat['host_ms_per_step']:8.3f} ms  "
                  f"{cat['calls_per_step']:7.1f} calls", file=stream)
        if "casts" in entry:
            casts = entry["casts"]
            print(f"      {casts['casts_per_step']} casts per step, {casts['repeated_per_step']} of them repeated, "
                  f"and {casts['same_dtype_copies_per_step']} copies without a dtype change", file=stream)
            for row in casts["casts"]:
                print(f"      {row['calls_per_step']:6.1f} ({row['repeated_per_step']:.1f} repeated)  "
                      f"{row['from']} -> {row['to']}  {row['shape']:<16} {row['layer']} / {row['caller']}", file=stream)
    for entry in document.get("ops", []):
        if "forward" in entry:
            gpu = entry["forward_gpu"]
            gpu_text = f" | gpu {gpu['median_ms']:.4f} / {entry['backward_gpu']['median_ms']:.4f}" if gpu else ""
            print(f"{entry['device']:>3} {entry['op']:<14} {entry['size']:<28} amp={entry['amp']!s:5} "
                  f"fwd {entry['forward']['median_ms']:9.4f} bwd {entry['backward']['median_ms']:9.4f} ms"
                  f"{gpu_text}", file=stream)
        elif "step" in entry:
            print(f"{entry['device']:>3} {entry['op']:<14} {entry['size']:<28} "
                  f"step {entry['step']['median_ms']:9.4f} ms", file=stream)
        elif "float16_speedup" in entry:
            print(f"{entry['device']:>3} {entry['op']:<14} {entry['size']:<28} "
                  f"f32 {entry['float32']['gpu_median_ms']:.4f} f16 {entry['float16']['gpu_median_ms']:.4f} ms "
                  f"x{entry['float16_speedup']}", file=stream)
        else:
            print(f"{entry['device']:>3} {entry['op']:<14} {entry['size']:<28} "
                  f"gpu {entry['gpu_median_ms']:.4f} ms", file=stream)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), action="append",
                        help="Device to measure; repeat for both. Defaults to CPU, and GPU when available.")
    parser.add_argument("--suite", choices=("all", "models", "ops"), default="all")
    parser.add_argument("--kernels", choices=("on", "off"), default="on",
                        help="Allow custom GPU kernels (default on) or use standard CuPy.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(DEFAULT_MODELS),
                        help="Models to measure. m3l is a larger GPT that runs only on request.")
    parser.add_argument("--ops", nargs="+", choices=[*OPS, "adam"], default=None,
                        help="Default: all. In quick mode request rotary, swish and swiglu explicitly.")
    parser.add_argument("--amp", choices=("off", "on", "both"), default="both",
                        help="Mixed precision variants on the GPU. The CPU always runs without AMP.")
    parser.add_argument("--steps", type=int, help="Measured training steps per model (default 30, quick 3).")
    parser.add_argument("--warmup", type=int, help="Warm-up steps or repetitions (default 5, quick 1).")
    parser.add_argument("--repeats", type=int, help="Measured repetitions per operation (default 20, quick 3).")
    parser.add_argument("--tokens", choices=("text", "uniform"), default="text",
                        help="Token frequencies of the synthetic M3 data (default: text-like).")
    parser.add_argument("--quick", action="store_true", help="Tiny shapes on the CPU only, a few seconds in total.")
    parser.add_argument("--profile", choices=("m2", "m3"), help="Split the host time of this model's step by category.")
    parser.add_argument("--casts", action="store_true",
                        help="List the dtype casts of one mixed precision step of --models. Requires --device gpu.")
    parser.add_argument("--nvtx", action="store_true",
                        help="With --profile: NVTX ranges and a CUDA profiler capture range for nsys.")
    parser.add_argument("--output", help="Write the JSON document here instead of standard output.")
    args = parser.parse_args(argv)

    if args.quick:
        if args.device and args.device != ["cpu"]:
            parser.error("--quick runs on the CPU only")
        args.device = ["cpu"]
    elif not args.device:
        args.device = ["cpu", "gpu"] if backend.gpu_available() else ["cpu"]
    args.device = list(dict.fromkeys(args.device))
    if "gpu" in args.device and not backend.gpu_available():
        parser.error("--device gpu requires CuPy and a CUDA device")
    if args.casts and args.device != ["gpu"]:
        parser.error("--casts requires --device gpu, because the CPU never uses mixed precision")
    if args.casts and args.profile:
        parser.error("--casts and --profile are separate measurements")
    if args.nvtx and not args.profile:
        parser.error("--nvtx requires --profile")
    if args.profile and args.device != ["gpu"] and args.nvtx:
        parser.error("--nvtx requires --device gpu")
    defaults = (3, 1, 3) if args.quick else (30, 5, 20)
    for attr, default in zip(("steps", "warmup", "repeats"), defaults, strict=True):
        value = getattr(args, attr)
        if value is None:
            setattr(args, attr, default)
        elif value < (0 if attr == "warmup" else 1):
            parser.error(f"--{attr} must be {'non-negative' if attr == 'warmup' else 'positive'}, got {value}")
    return args


def _amp_modes(device, choice):
    if device == "cpu":
        return [False]
    return {"off": [False], "on": [True], "both": [False, True]}[choice]


def main(argv=None):
    """Run the selected measurements and write one JSON document."""
    args = parse_args(argv)
    with backend.custom_kernels(args.kernels == "on"):
        return _measure(args)


def _measure(args):
    started = time.perf_counter()
    document = describe_run(args.device)
    document["settings"] = {key: getattr(args, key) for key in (
        "suite", "models", "ops", "amp", "kernels", "steps", "warmup", "repeats", "quick", "profile", "casts", "tokens")}

    if args.profile:
        document["models"] = [
            profile_model(args.profile, device, use_amp, args.steps, args.warmup, args.quick, args.nvtx, args.tokens)
            for device in args.device for use_amp in _amp_modes(device, args.amp)
        ]
    elif args.casts:
        document["models"] = [
            count_casts(name, args.steps, args.warmup, args.quick, args.tokens) for name in args.models
        ]
    else:
        if args.suite in ("all", "models"):
            document["models"] = [
                time_training(name, device, use_amp, args.steps, args.warmup, args.quick, args.tokens)
                for device in args.device for name in args.models for use_amp in _amp_modes(device, args.amp)
            ]
        if args.suite in ("all", "ops"):
            document["ops"] = [
                entry for device in args.device
                for entry in run_ops(device, _amp_modes(device, args.amp), args.repeats,
                                     args.warmup, args.quick, args.ops)
            ]
    document["elapsed_s"] = round(time.perf_counter() - started, 3)

    _print_summary(document, sys.stderr)
    text = json.dumps(document, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return document


if __name__ == "__main__":
    main()
