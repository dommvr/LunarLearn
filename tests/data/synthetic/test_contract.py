"""One table for the common contract of all generators: shapes, dtypes, devices and seeds."""

import inspect
from typing import NamedTuple

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data import synthetic
from tests.data.dataloader.checks import host, known


# ===========================
# Expected results: a tree with one of these leaves for every array, and str for a text
# ===========================
class Floats(NamedTuple):
    shape: tuple


class Ints(NamedTuple):
    shape: tuple


F, I = Floats, Ints  # noqa: E741
DIGITS = np.random.RandomState(0).uniform(0.2, 1, (3, 5, 4))

SHAPES = {"n_samples": 4, "image_size": 16}
IMAGE = F((1, 16, 16))
RGB = F((3, 16, 16))
MASK = I((16, 16))
RATINGS = {"n_users": 6, "n_items": 5, "rank": 2, "sparsity": 0.0}  # all 30 pairs are observed
FACTORS = (F((6, 2)), F((5, 2)), F(()), F((6,)), F((5,)))
SEQUENCES = {"n_samples": 6, "vocab_size": 20, "min_len": 2, "max_len": 5}
BOXES = {"min_objects": 1, "max_objects": 1}
BOUNCING = {"n_sequences": 3, "seq_len": 4, "frame_size": 16, "radius_range": (2, 3)}
VIDEO = F((3, 4, 1, 16, 16))
PAIR = F((3, 3, 1, 16, 16))
MOVING = {"digits": DIGITS, "n_sequences": 3, "seq_len": 4, "frame_size": 16}

# (generator, arguments, expected result). Every generator has at least one row, and more if
# an argument changes what it returns.
TABLE = [
    ("make_addition_next_token", {"n_samples": 6, "max_digits": 2},
     (I((6, 11)), I((6, 10)), I((6, 10)), I((6,)))),
    ("make_addition_seq2seq", {"n_samples": 6, "max_digits": 2},
     (I((6, 8)), I((6, 5)), I((6,)), I((6,)))),
    ("make_attribute_binding", SHAPES, [{"image": RGB, "text_pos": str, "text_neg": str}] * 4),
    ("make_attribute_binding", {**SHAPES, "shapes": ("circle", "triangle"), "channels": 1},
     [{"image": IMAGE, "text_pos": str, "text_neg": str}] * 4),
    ("make_bars_stripes", SHAPES, (F((4, 1, 16, 16)), I((4,)))),
    ("make_bars_stripes", {**SHAPES, "channels": 3, "blur_strength": 0.5},
     (F((4, 3, 16, 16)), I((4,)))),
    ("make_bouncing_shapes_tracking", {**BOUNCING, "n_objects": 2},
     (VIDEO, F((3, 4, 2, 4)), I((2,)), I((3, 4, 2)))),
    ("make_bouncing_shapes", BOUNCING, (VIDEO, I((3, 3)))),
    ("make_bouncing_shapes", {**BOUNCING, "return_events": False, "shapes": ("circle",)}, VIDEO),
    ("make_bouncing_shapes",
     {**BOUNCING, "return_next_frame_pairs": True, "shapes": ("circle", "square")},
     (VIDEO, PAIR, PAIR, I((3, 3)))),
    ("make_bouncing_shapes",
     {**BOUNCING, "return_next_frame_pairs": True, "return_events": False,
      "shapes": ("circle",), "channels": 3, "noise_std": 0.1},
     (F((3, 4, 3, 16, 16)), F((3, 3, 3, 16, 16)), F((3, 3, 3, 16, 16)))),
    ("make_checkerboard", {"n_samples": 12, "feature_noise": 0.1, "flip_y": 0.2},
     (F((12, 2)), I((12,)))),
    ("make_classification",
     {"n_samples": 12, "n_features": 8, "n_repeated": 1, "n_classes": 3, "flip_y": 0.2},
     (F((12, 8)), I((12,)))),
    ("make_copy_task", SEQUENCES, (I((6, 7)), I((6, 7)), I((6,)))),
    ("make_dyck_next_token", {"n_samples": 6, "max_len": 10},
     (I((6, 10)), I((6, 9)), I((6, 9)), I((6,)))),
    ("make_gaussian_blobs_segmentation", SHAPES, [{"mask": MASK, "image": IMAGE}] * 4),
    ("make_gaussian_blobs_segmentation", {**SHAPES, "channels": 3},
     [{"mask": MASK, "image": RGB}] * 4),
    ("make_gaussian_blobs_segmentation", {**SHAPES, "return_image": False}, [{"mask": MASK}] * 4),
    ("make_gaussian_quantiles",
     {"n_samples": 12, "n_features": 3, "noise": 0.1, "elliptical": True},
     (F((12, 3)), I((12,)))),
    ("make_imbalanced_classification", {"n_samples": 20, "n_features": 6},
     (F((20, 6)), I((20,)))),
    ("make_low_rank_subspace", {"n_samples": 12, "n_features": 6, "rank": 2}, F((12, 6))),
    ("make_low_rank_subspace",
     {"n_samples": 12, "n_features": 6, "rank": 2, "return_components": True},
     (F((12, 6)), F((6, 2)), F((12, 2)))),
    ("make_moving_mnist", MOVING, VIDEO),
    ("make_moving_mnist", {**MOVING, "return_next_frame_pairs": True, "noise_std": 0.1},
     (VIDEO, PAIR, PAIR)),
    ("make_outliers", {"n_samples": 20, "outlier_ratio": 0.2}, (F((20, 2)), I((20,)))),
    ("make_outliers", {"n_samples": 20, "outlier_ratio": 0.2, "outlier_mode": "far_gaussian"},
     (F((20, 2)), I((20,)))),
    ("make_procedural_textures", {**SHAPES, "n_samples": 8}, F((8, 1, 16, 16))),
    ("make_procedural_textures", {**SHAPES, "channels": 3, "return_labels": True},
     (F((4, 3, 16, 16)), I((4,)))),
    ("make_regression",
     {"n_samples": 12, "n_features": 6, "n_informative": 3, "noise": 0.1, "correlation": 0.5},
     (F((12, 6)), F((12,)))),
    ("make_regression",
     {"n_samples": 12, "n_features": 6, "n_informative": 3, "n_targets": 2, "noise": 0.1,
      "heteroscedastic": 0.5, "bias": 1.5, "coef": True},
     (F((12, 6)), F((12, 2)), F((6, 2)))),
    ("make_reverse_task", SEQUENCES, (I((6, 7)), I((6, 7)), I((6,)))),
    ("make_shapes_caption", {**SHAPES, "n_samples": 12}, [{"image": RGB, "text": str}] * 12),
    ("make_shapes_detection_occluded", {**SHAPES, **BOXES},
     [{"image": IMAGE, "boxes": F((1, 4)), "labels": I((1,))}] * 4),
    ("make_shapes_detection", {**SHAPES, **BOXES},
     [{"image": IMAGE, "boxes": F((1, 4)), "labels": I((1,))}] * 4),
    ("make_shapes_detection", {**SHAPES, "min_objects": 0, "max_objects": 0, "channels": 3},
     [{"image": RGB, "boxes": F((0, 4)), "labels": I((0,))}] * 4),
    ("make_shapes_segmentation", SHAPES, [{"image": IMAGE, "mask": MASK}] * 4),
    ("make_shapes_shortcut", SHAPES, (F((4, 1, 16, 16)), I((4,)))),
    ("make_shapes", SHAPES, (F((4, 1, 16, 16)), I((4,)))),
    ("make_shapes", {**SHAPES, "channels": 3, "background": "uniform", "flip_y": 0.5},
     (F((4, 3, 16, 16)), I((4,)))),
    ("make_sort_task", SEQUENCES, (I((6, 7)), I((6, 7)), I((6,)))),
    ("make_sparse_classification",
     {"n_samples": 12, "n_features": 30, "n_informative": 5, "density": 0.3, "flip_y": 0.2},
     (F((12, 30)), I((12,)), I((5,)))),
    ("make_sparse_regression",
     {"n_samples": 12, "n_features": 30, "n_informative": 5, "density": 0.2, "noise": 0.1},
     (F((12, 30)), F((12,)), I((5,)))),
    ("make_sparse_regression",
     {"n_samples": 12, "n_features": 30, "n_informative": 5, "density": 0.2, "coef": True},
     (F((12, 30)), F((12,)), F((30,)), I((5,)))),
    ("make_spirals", {"n_samples": 13, "n_classes": 3}, (F((13, 2)), I((13,)))),
    ("make_synthetic_qa", {"n_samples": 8},
     [{"context": str, "question": str, "answer": str}] * 8),
    ("make_synthetic_ratings", RATINGS, (I((30,)), I((30,)), F((30,)))),
    ("make_synthetic_ratings",
     {**RATINGS, "implicit": True, "seed_timestamp": True, "biased": False},
     (I((30,)), I((30,)), I((30,)), I((30,)))),
    ("make_synthetic_ratings", {**RATINGS, "return_factors": True, "seed_timestamp": True},
     (I((30,)), I((30,)), F((30,)), I((30,)), *FACTORS)),
    ("make_synthetic_ratings", {**RATINGS, "return_factors": True, "implicit": True},
     (I((30,)), I((30,)), I((30,)), *FACTORS)),
    ("make_varying_density_blobs", {"n_samples": 12, "noise_ratio": 0.25},
     (F((15, 2)), I((15,)))),
    ("make_voronoi_segmentation", SHAPES, [{"mask": MASK, "image": IMAGE}] * 4),
    ("make_voronoi_segmentation", {**SHAPES, "return_image": False}, [{"mask": MASK}] * 4),
    ("make_xor", {"n_samples": 12, "feature_noise": 0.1, "flip_y": 0.2},
     (F((12, 2)), I((12,)))),
]
FIRST = {}
for _name, _args, _ in TABLE:
    FIRST.setdefault(_name, _args)

# Generators that fail before the contract can be checked.
BROKEN = {"make_regression": "K-227", "make_shapes": "K-228"}
BROKEN_ROWS = {
    ("make_attribute_binding", 1): "K-228",
    ("make_bouncing_shapes", 0): "K-228",
    ("make_shapes_caption", 0): "K-228",
}
BROKEN_CPU = {"make_sparse_classification": "K-229"}
BROKEN_GPU = {
    "make_shapes_detection": "K-225",
    "make_shapes_detection_occluded": "K-225",
    "make_shapes_segmentation": "K-225",
    "make_bouncing_shapes_tracking": "K-225",
}
NO_BOXES = ("make_shapes_detection", 1)  # nothing to draw, so K-225 does not show


def _issue(name, row, device):
    issue = BROKEN.get(name) or BROKEN_ROWS.get((name, row))
    if (name, row) != NO_BOXES:
        issue = issue or (BROKEN_CPU if device == "cpu" else BROKEN_GPU).get(name)
    return issue


def _rows():
    seen = {}
    for name, args, expected in TABLE:
        row = seen[name] = seen.get(name, -1) + 1
        yield name, row, args, expected


def _cases(devices=("cpu", "gpu"), values=False):
    """
    Return the rows of the table for each device. With values=True the test compares
    the drawn numbers, which K-853 changes on GPU.
    """
    cases = []
    for device in devices:
        for name, row, args, expected in _rows():
            issue = _issue(name, row, device) or ("K-853" if values else None)
            marks = [known(issue)] if issue else []
            if device == "gpu":
                marks.append(pytest.mark.gpu)
            cases.append(
                pytest.param(device, name, args, expected, marks=marks, id=f"{name}-{row}-{device}")
            )
    return cases


def _generate(name, args, **options):
    return getattr(synthetic, name)(**{"random_state": 3, **args, **options})


def _leaves(tree):
    """Return the arrays and texts of a result, in order."""
    if isinstance(tree, dict):
        tree = list(tree.values())
    if isinstance(tree, (list, tuple)):
        return [leaf for value in tree for leaf in _leaves(value)]
    return [tree]


def _same(a, b):
    a, b = _leaves(a), _leaves(b)
    return len(a) == len(b) and all(
        x == y if isinstance(x, str) else np.array_equal(host(x), host(y))
        for x, y in zip(a, b, strict=True)
    )


def _check(actual, expected, device, dtype):
    if isinstance(expected, dict):
        assert type(actual) is dict and set(actual) == set(expected)
        for key, value in expected.items():
            _check(actual[key], value, device, dtype)
    elif isinstance(expected, (Floats, Ints)):
        assert backend.device_of(actual) == device
        assert isinstance(host(actual), np.ndarray)
        assert actual.dtype == (dtype if isinstance(expected, Floats) else np.int64)
        assert actual.shape == expected.shape
        assert np.isfinite(host(actual)).all()
    elif expected is str:
        assert type(actual) is str and actual
    else:
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            _check(a, b, device, dtype)


@pytest.fixture
def on(lunar, request):
    """Return a function that activates a device in the dtype of the case."""

    def activate(device, dtype=None):
        if device == "gpu":
            request.getfixturevalue("gpu")
            backend.use_gpu()
        else:
            backend.use_cpu()
        backend.set_dtype(dtype or ("float32" if device == "gpu" else "float64"))

    return activate


# ===========================
# Results
# ===========================
def test_table_covers_every_generator():
    generators = {name for name in synthetic.__all__ if name.startswith("make_")}
    assert set(FIRST) == generators
    assert len(generators) == 34


@pytest.mark.parametrize(("device", "name", "args", "expected"), _cases())
def test_shapes_dtypes_and_device(on, device, name, args, expected):
    """Floats have the backend dtype, labels and tokens are int64, all on the active device."""
    on(device)
    _check(_generate(name, args), expected, device, np.dtype(backend.DTYPE))


@pytest.mark.parametrize(("device", "name", "args", "expected"), _cases(devices=["cpu"]))
def test_dtype_argument(on, device, name, args, expected):
    if not {"dtype", "kwargs"} & set(inspect.signature(getattr(synthetic, name)).parameters):
        assert not any(isinstance(leaf, Floats) for leaf in _spec_leaves(expected))
        # The integer results still must not follow the dtype of the backend.
        on(device, "float32")
        _check(_generate(name, args), expected, device, np.float32)
        return
    on(device)
    _check(_generate(name, args, dtype=np.float32), expected, device, np.float32)


def _spec_leaves(expected):
    if isinstance(expected, dict):
        expected = list(expected.values())
    if isinstance(expected, (Floats, Ints)) or expected is str:
        return [expected]
    return [leaf for value in expected for leaf in _spec_leaves(value)]


@pytest.mark.parametrize(("device", "name", "args", "expected"), _cases())
def test_random_state(on, device, name, args, expected):
    """The seed decides the result, None means backend.SEED, and np.random is left alone."""
    on(device)
    np.random.seed(11)
    state = np.random.get_state()
    first = _generate(name, args)
    np.random.seed(12)
    assert _same(first, _generate(name, args))
    assert not _same(first, _generate(name, args, random_state=4))
    backend.SEED = 21
    assert _same(
        _generate(name, args, random_state=None), _generate(name, args, random_state=21)
    )
    np.random.seed(11)
    _generate(name, args)
    after = np.random.get_state()
    assert after[2] == state[2] and np.array_equal(after[1], state[1])


@pytest.mark.parametrize(
    ("device", "name", "args", "expected"), _cases(devices=["gpu"], values=True)
)
def test_same_values_on_both_devices(on, device, name, args, expected):
    """The numbers are drawn on the CPU, so a seed gives the same data on CPU and GPU."""
    on("cpu", "float32")
    on_cpu = _leaves(_generate(name, args))
    on("gpu", "float32")
    on_gpu = _leaves(_generate(name, args))
    for a, b in zip(on_gpu, on_cpu, strict=True):
        if isinstance(b, str):
            assert a == b
        elif b.dtype == np.int64:
            np.testing.assert_array_equal(host(a), b)
        else:
            np.testing.assert_allclose(host(a), b, rtol=1e-5, atol=1e-5)


# ===========================
# Wrong arguments
# ===========================
COUNTS = ("n_samples", "n_sequences", "n_users", "n_items")
DEVIATIONS = ("noise", "noise_std", "feature_noise", "inlier_std", "outlier_std")
CHECKED = [
    ("make_classification", {"class_weights": [1.0]}),
    ("make_classification", {"class_weights": [0.5, 0.5]}),
    ("make_classification", {"class_weights": [1.0, 0.5, -0.5]}),
    ("make_imbalanced_classification", {"class_weights": [0.2, 0.3, 0.5]}),
    ("make_imbalanced_classification", {"n_classes": 3}),
    ("make_imbalanced_classification", {"imbalance_ratio": 0.5}),
    ("make_sparse_classification", {"class_weights": [1.0]}),
    ("make_varying_density_blobs", {"weights": [0.5, 0.5]}),
    ("make_varying_density_blobs", {"cluster_stds": (0.2, 0.8)}),
    ("make_procedural_textures", {"mode_weights": [1.0]}),
    ("make_regression", {"n_informative": 7}),
    ("make_regression", {"correlation": 1.0}),
    ("make_shapes_detection", {"min_objects": -1}),
    ("make_shapes_segmentation", {"background": "stripes"}),
    ("make_copy_task", {"min_len": 6}),
    ("make_copy_task", {"vocab_size": 3}),
    ("make_addition_seq2seq", {"max_digits": 0}),
    ("make_attribute_binding", {"shapes": ("circle", "star")}),
    ("make_bouncing_shapes", {"shapes": ("star",)}),
    ("make_moving_mnist", {"compose": "min"}),
    ("make_low_rank_subspace", {"rank": 7}),
    ("make_low_rank_subspace", {"n_samples": 0}),
    ("make_synthetic_ratings", {"sparsity": 1.0}),
    ("make_checkerboard", {"high": 0.0}),
]
NOT_CHECKED = [
    ("make_varying_density_blobs", {"weights": [1.5, -0.5, 1.0]}),
    ("make_varying_density_blobs", {"cluster_stds": (0.2, 0.8, -1.6)}),
    # The deviation of the outliers is used only with far_gaussian.
    ("make_outliers", {"outlier_mode": "far_gaussian", "outlier_std": -0.5}),
    ("make_procedural_textures", {"mode_weights": [1.0, 1.0, 1.0, -1.0]}),
    ("make_regression", {"heteroscedastic": -1.0}),
    ("make_shapes_segmentation", {"min_objects": -1}),
    ("make_shapes_caption", {"n_objects_range": (0, 0)}),
    ("make_shapes_caption", {"n_objects_range": (3, 3)}),  # a caption describes one or two
    ("make_voronoi_segmentation", {"background": "stripes"}),
    ("make_dyck_next_token", {"max_len": 1}),  # no place for BOS and EOS
    ("make_dyck_next_token", {"max_depth": 0}),
    ("make_sort_task", {"key_mod": 0}),
]
# These use a negative count only in range() or in a multiplication. In the others NumPy raises
# ValueError for a negative dimension.
NEGATIVE_COUNT_ACCEPTED = {
    "make_attribute_binding", "make_classification", "make_gaussian_blobs_segmentation",
    "make_regression", "make_shapes_caption", "make_shapes_detection",
    "make_shapes_detection_occluded", "make_shapes_segmentation", "make_synthetic_qa",
    "make_varying_density_blobs", "make_voronoi_segmentation",
}


def _wrong():
    cases = [(name, wrong, False) for name, wrong in CHECKED]
    cases += [(name, wrong, True) for name, wrong in NOT_CHECKED]
    for name in FIRST:
        for key in inspect.signature(getattr(synthetic, name)).parameters:
            if key in COUNTS:
                if name != "make_low_rank_subspace":
                    cases.append((name, {key: 0}, True))
                cases.append((name, {key: -2}, name in NEGATIVE_COUNT_ACCEPTED))
            if key in DEVIATIONS and key != "outlier_std":
                cases.append((name, {key: -0.5}, True))
    for name, wrong, accepted in cases:
        # K-227 stops make_regression first. Drawing a triangle (K-228) may stop the images.
        marks = [known("K-227" if name == "make_regression" else "K-854")] if accepted else []
        label = "-".join(f"{key}={value}" for key, value in wrong.items())
        yield pytest.param(name, wrong, marks=marks, id=f"{name}-{label}")


@pytest.mark.parametrize(("name", "wrong"), _wrong())
def test_wrong_arguments(lunar, name, wrong):
    with pytest.raises(ValueError):
        _generate(name, {**FIRST[name], **wrong})
