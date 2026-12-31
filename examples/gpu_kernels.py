"""Compare plain CuPy, cupy.fuse and custom CUDA kernels on float32 arrays.

Run from a checkout with LunarLearn and CuPy installed:
    python examples/gpu_kernels.py --quick
    python examples/gpu_kernels.py --repeats 30 --output timings.json

Read across a row to compare implementations on the same inputs. Each time
includes Python launch overhead and waits for the GPU. Compilation, checking
and input preparation happen outside the timed interval. A dash means that
elementwise fusion cannot express the window indexing. Backward measures the
input gradient given an upstream gradient. Adam consumes gradients in a step.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from lunarlearn.core.backend import backend, kernels
from lunarlearn.core.tensor import utils


# ReLU already needs just one pass. A custom kernel saves no intermediate array.
def _relu(cp, x, g):
    def forward(x):
        return cp.maximum(x, 0)

    def backward(x, g):
        return cp.where(x > 0, g, 0)

    relu = cp.ElementwiseKernel("T x", "T y", "y = x > 0 ? x : T(0);", "relu_forward")
    grad = cp.ElementwiseKernel("T x, T g", "T dx", "dx = x > 0 ? g : T(0);", "relu_backward")
    yield "forward", (x,), (forward, cp.fuse(forward), relu)
    yield "backward", (x, g), (backward, cp.fuse(backward), grad)


# GELU has enough arithmetic to benefit from fusion. The library uses
# cupy.fuse here. Compare it with the same tanh approximation written in CUDA.
def _gelu(cp, x, g):
    c, k = np.float32(np.sqrt(2 / np.pi)), np.float32(0.044715)

    def forward(x):
        t = cp.tanh(c * (x + k * x * x * x))
        return 0.5 * x * (1 + t)

    def backward(x, g):
        t = cp.tanh(c * (x + k * x * x * x))
        slope = (1 - t * t) * c * (1 + 3 * k * x * x)
        return g * 0.5 * (1 + t + x * slope)

    formula = """
        const float c = 0.7978845608f, k = 0.044715f;
        const float t = tanhf(c * (x + k * x * x * x));
    """
    gelu = cp.ElementwiseKernel("T x", "T y", formula + "y = 0.5f * x * (1 + t);", "gelu_forward")
    grad = cp.ElementwiseKernel("T x, T g", "T dx", formula + """
        const float slope = (1 - t * t) * c * (1 + 3 * k * x * x);
        dx = g * 0.5f * (1 + t + x * slope);
    """, "gelu_backward")
    yield "forward", (x,), (forward, lambda x: kernels.gelu(x, True), gelu)
    yield "backward", (x, g), (backward, lambda x, g: kernels.gelu(x, True, g), grad)


# Softmax shifts each row by its maximum to avoid overflow. With fuse we
# combine the elementwise work around ordinary reductions. ReductionKernel
# can also combine a map and a sum, at the cost of computing exp twice.
def _softmax(cp, x, g):
    def forward(x):
        e = cp.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    @cp.fuse()
    def shifted_exp(x, peak):
        return cp.exp(x - peak)

    def fused_forward(x):
        e = shifted_exp(x, x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    total = cp.ReductionKernel(
        "T x, T peak", "T total", "exp(x - peak)", "a + b", "total = a",
        "0", "lunarlearn_softmax_sum",
    )
    normalize = cp.ElementwiseKernel(
        "T x, T peak, T total", "T p", "p = exp(x - peak) / total;", "lunarlearn_softmax",
    )

    def custom_forward(x):
        peak = x.max(axis=-1, keepdims=True)
        return normalize(x, peak, total(x, peak, axis=-1, keepdims=True))

    # Multiplication by diag(p) - p p^T needs just one dot product per row.
    def backward(g, p):
        return p * (g - (g * p).sum(axis=-1, keepdims=True))

    @cp.fuse()
    def project(g, p, dot):
        return p * (g - dot)

    def fused_backward(g, p):
        return project(g, p, (g * p).sum(axis=-1, keepdims=True))

    dot = cp.ReductionKernel(
        "T g, T p", "T dot", "g * p", "a + b", "dot = a", "0", "lunarlearn_softmax_dot",
    )
    grad = cp.ElementwiseKernel(
        "T g, T p, T dot", "T dx", "dx = p * (g - dot);", "lunarlearn_softmax_grad",
    )

    def custom_backward(g, p):
        return grad(g, p, dot(g, p, axis=-1, keepdims=True))

    yield "forward", (x,), (forward, fused_forward, custom_forward)
    yield "backward", (g, forward(x)), (backward, fused_backward, custom_backward)


# LayerNorm saves standardized inputs and inverse standard deviations for
# backward. The library reduces both gradient projections in a single pass.
def _layernorm(cp, x, g):
    scale = cp.linspace(0.5, 1.5, x.shape[-1], dtype=x.dtype)
    shift = cp.full_like(scale, 0.1)
    eps = 1e-5

    def affine(centered, inv, scale, shift):
        normalized = centered * inv
        return normalized * scale + shift, normalized

    fused_affine = cp.fuse(affine)

    def forward(x, apply=affine):
        centered = x - x.mean(axis=-1, keepdims=True)
        var = (centered * centered).mean(axis=-1, keepdims=True)
        inv = 1 / cp.sqrt(var + eps)
        y, z = apply(centered, inv, scale, shift)
        return y, z, var, inv

    def custom_forward(x):
        return kernels.normalize(x, scale, shift, x.mean(axis=-1, keepdims=True), eps)

    def project(h, z, inv, avg, projection):
        return (h - avg - z * projection) * inv

    fused_project = cp.fuse(project)

    def backward(g, scale, z, inv, apply=project):
        h = g * scale
        return apply(h, z, inv, h.mean(axis=-1, keepdims=True), (h * z).mean(axis=-1, keepdims=True))

    yield "forward", (x,), (forward, lambda x: forward(x, fused_affine), custom_forward)
    _, z, _, inv = forward(x)
    yield "backward", (g, scale, z, inv), (backward, lambda *a: backward(*a, fused_project), kernels.normalize_grad)


# Adam updates three arrays. Restore them before each call so every variant
# sees the same first step, with bias corrections 1 - beta**1.
def _adam(cp, x, g):
    lr = cp.asarray(0.001, dtype=x.dtype)
    c1, sqrt_c2 = np.float32(0.1), np.float32(np.sqrt(0.001))

    def step(w, g, m, v, lr):
        m *= 0.9
        m += c1 * g
        v *= 0.999
        v += 0.001 * (g * g)
        w -= (lr / c1) * m / (cp.sqrt(v) / sqrt_c2 + 1e-8)
        return w, m, v

    def custom(w, g, m, v, lr):
        kernels.adam_step(w, g, m, v, lr, 0.9, 0.999, 1e-8, 0, 1)
        return w, m, v

    yield "step", (x, g, cp.zeros_like(x), cp.zeros_like(x), lr), (step, cp.fuse(step), custom)


# Bonus: im2col extracts 3x3 windows at stride two. One launch replaces nine
# slice copies, but decoding indices costs integer divisions. Its backward
# (col2im) must add overlapping contributions, which benefits more from fusion.
def _im2col(cp, x, g):
    images = x.reshape(-1, 1, 32, 32)
    gather = cp.ElementwiseKernel(
        kernels._WINDOW_ARGS, "T value",
        """
        ptrdiff_t q = i;
        int n = q % N; q /= N;
        int w = q % OW; q /= OW;
        int h = q % OH; q /= OH;
        int kj = q % KW; q /= KW;
        int ki = q % KH;
        int c = q / KH;
        ptrdiff_t y = h * SH + ki * DH;
        ptrdiff_t x = w * SW + kj * DW;
        value = src[(((ptrdiff_t)n * C + c) * H + y) * W + x];
        """, "lunar_im2col",
    )

    def forward(images):
        return utils.im2col2d(images, 3, 2)

    def custom(images):
        # (C * KH * KW, OH * OW * N), with N changing fastest.
        cols = cp.empty((9, 15 * 15 * images.shape[0]), dtype=x.dtype)
        gather(images, *images.shape, 3, 3, 15, 15, 2, 2, 1, 1, cols)
        return cols

    def fold(cols, enabled):
        with backend.custom_kernels(enabled):
            return utils.col2im2d(cols, images.shape, 3, 2)

    yield "forward", (images,), (forward, None, custom)
    cols = forward(g.reshape(images.shape))
    yield "backward", (cols,), (lambda c: fold(c, False), None, lambda c: fold(c, True))


# =====================================================================
# Check results first, then time warmed-up calls with a synchronized clock.
# =====================================================================
def _measure(cp, functions, args, repeats, direction):
    def prepare():
        if direction == "step":
            w, g, m, v, lr = args
            return w.copy(), g, m.copy(), v.copy(), lr
        return args

    stream = cp.cuda.get_current_stream()
    reference = None
    for version, fn in zip(("cupy", "fuse", "kernel"), functions, strict=True):
        if fn is None:
            yield version, None
            continue

        result = fn(*prepare())
        outputs = result if isinstance(result, tuple) else (result,)
        if reference is None:
            reference = outputs
        else:
            for actual, expected in zip(outputs, reference, strict=True):
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise AssertionError(f"{version} changed the shape or dtype")
                if not cp.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                    raise AssertionError(f"{version} disagrees with CuPy in {direction}")

        times = []
        for _ in range(repeats):
            inputs = prepare()
            stream.synchronize()
            start = perf_counter()
            fn(*inputs)
            stream.synchronize()
            times.append((perf_counter() - start) * 1000)
        yield version, median(times)


def _timings(cp, sizes, repeats):
    rng = cp.random.RandomState(42)
    cases = (_relu, _gelu, _softmax, _layernorm, _adam, _im2col)
    print(f"{'Operation':10} {'Direction':9} {'Elements':>9} {'CuPy ms':>11} {'fuse ms':>11} {'Kernel ms':>11}")
    for n in sizes:
        x = rng.standard_normal((n // 128, 128), dtype=cp.float32)
        g = rng.standard_normal(x.shape, dtype=cp.float32)
        for case in cases:
            op = case.__name__.lstrip("_")
            for direction, args, functions in case(cp, x, g):
                cells = []
                for version, ms in _measure(cp, functions, args, repeats, direction):
                    cells.append(f"{ms:11.5f}" if ms is not None else f"{'-':>11}")
                    yield dict(op=op, direction=direction, elements=n, version=version, median_ms=ms)
                print(f"{op:10} {direction:9} {n:9}", *cells)


def main():
    """Check all implementations, print medians and optionally save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="use two small sizes and three repeats by default")
    parser.add_argument("--repeats", type=int, help="timed calls per variant (default 20)")
    parser.add_argument("--output", type=Path, help="also save the table and system information as JSON")
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error(f"--repeats must be positive, got {args.repeats}")
    if not backend.gpu_available():
        parser.exit(1, "This example requires CuPy and an accessible NVIDIA GPU. Check the CUDA installation.\n")

    # Reuse the benchmark's Git and RunPod metadata from the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.benchmark import describe_run

    backend.use_gpu(warmup=False)
    sizes = (1024, 65536) if args.quick else (1024, 10240, 102400, 1024000, 10240000)
    repeats = args.repeats or (3 if args.quick else 20)
    info = describe_run(["gpu"])
    report = {key: info[key] for key in ("code", "started_utc", "cpu", "gpu", "python", "numpy")}
    print(report["gpu"]["name"], report["cpu"]["model"], report["code"])
    report["repeats"] = repeats
    report["timings"] = list(_timings(backend.xp, sizes, repeats))
    print("All variants agree with CuPy.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
