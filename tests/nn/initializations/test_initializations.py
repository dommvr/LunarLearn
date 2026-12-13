"""Initialization distributions and the (out, in, *kernel) weight layout."""

from math import sqrt

import numpy as np
import pytest
import torch

from lunarlearn.nn.activations import ACTIVATIONS
from lunarlearn.nn.initializations import (
    He,
    LeCun,
    Orthogonal,
    Xavier,
    get_initialization,
    initialize_weights,
)
from lunarlearn.nn.initializations.initializations import ALIASES, calculate_fan_in_and_fan_out
from tests.core.ops_checks import ops_backend as ops_backend


_DENSE_SHAPE = (400, 100)
_CONV_SHAPE = (48, 16, 5, 7)
_FAMILIES = {"he": He, "xavier": Xavier, "lecun": LeCun}
_ALIASES = [f"{family}_{kind}" for family in _FAMILIES for kind in ("normal", "uniform")]
_GPU_SHAPE = pytest.mark.xfail(strict=True, reason="K-201", raises=AttributeError)
_WIDE_QR = pytest.mark.xfail(strict=True, reason="K-202", raises=ValueError)
_FAN_LAYOUT = pytest.mark.xfail(strict=True, reason="K-265", raises=AssertionError)
_ALIAS_OPTIONS = pytest.mark.xfail(strict=True, reason="K-266")
_ALIAS_UNIFORM_ARGUMENT = pytest.mark.xfail(strict=True, reason="K-266", raises=TypeError)
_ALIASES_WITHOUT_UNIFORM_PARAMETER = {"he_uniform", "xavier_normal", "lecun_uniform"}
_AUTO_FAMILY = {
    "None": "xavier",
    None: "xavier",
    "linear": "xavier",
    "sigmoid": "xavier",
    "relu": "he",
    "leaky_relu": "he",
    "relu6": "he",
    "tanh": "xavier",
    "softmax": "xavier",
    "log_softmax": "xavier",
    "swish": "he",
    "mish": "he",
    "gelu": "he",
    "softplus": "xavier",
    "elu": "he",
    "selu": "lecun",
}
_AUTO_CASES = [
    pytest.param(activation, family, id="python-none" if activation is None else activation)
    for activation, family in _AUTO_FAMILY.items()
]
_DISTRIBUTION_CASES = [
    pytest.param("cpu", _DENSE_SHAPE, "xavier", id="xavier-dense-cpu"),
    *[
        pytest.param("cpu", _DENSE_SHAPE, family, marks=_FAN_LAYOUT, id=f"{family}-dense-cpu")
        for family in ("he", "lecun")
    ],
    *[
        pytest.param("cpu", _CONV_SHAPE, family, marks=_FAN_LAYOUT, id=f"{family}-conv-cpu")
        for family in _FAMILIES
    ],
    *[
        pytest.param("gpu", _CONV_SHAPE, family, marks=(pytest.mark.gpu, _GPU_SHAPE),
                     id=f"{family}-conv-gpu")
        for family in _FAMILIES
    ],
]
_ORTHOGONAL_SHAPES = {"tall": (9, 4), "wide": (4, 9), "kernel": (5, 3, 2, 4)}


def _torch_fans(shape):
    return torch.nn.init._calculate_fan_in_and_fan_out(torch.empty(shape, dtype=torch.float64))


def _assert_distribution(backend, weights, shape, family, uniform, gain=1.0):
    xp = backend.xp
    assert isinstance(weights, xp.ndarray)
    assert weights.shape == shape
    assert weights.dtype == backend.DTYPE
    assert xp.isfinite(weights).all()
    fan_in, fan_out = _torch_fans(shape)
    variance = {"he": 2 / fan_in, "xavier": 2 / (fan_in + fan_out), "lecun": 1 / fan_in}
    sigma = gain * sqrt(variance[family])
    n = weights.size
    assert n >= 20_000

    # Six standard errors for the mean and standard deviation. By the delta
    # method, SE(std)/sigma ≈ sqrt((kurtosis - 1)/(4*n)): 1/5 for uniform and
    # 1/2 for normal under the square root, before dividing by n.
    std_error_factor = 1 / 5 if uniform else 1 / 2
    assert abs(float(weights.mean())) <= 6 * sigma / sqrt(n)
    assert float(weights.std()) == pytest.approx(sigma, abs=6 * sigma * sqrt(std_error_factor / n))

    limit = sqrt(3) * sigma
    low, high = float(weights.min()), float(weights.max())
    if uniform:
        # A uniform sample misses either outer interval of this width with probability 1e-6.
        edge_gap = 2 * limit * (1 - 1e-6 ** (1 / n))
        assert -limit <= low <= -limit + edge_gap
        assert limit - edge_gap <= high <= limit
    else:
        # A normal distribution has no finite support and should reach beyond
        # both ends of a uniform distribution with the same variance.
        assert low < -limit
        assert high > limit


@pytest.mark.parametrize("shape", [_DENSE_SHAPE, (12, 3, 5), (8, 3, 5, 7), (9, 4, 2, 3, 5)])
@_FAN_LAYOUT
def test_fan_in_and_fan_out(lunar, shape):
    assert calculate_fan_in_and_fan_out(shape) == _torch_fans(shape)


@pytest.mark.parametrize("ops_backend,shape,family", _DISTRIBUTION_CASES, indirect=["ops_backend"])
@pytest.mark.parametrize("uniform", [False, True], ids=["normal", "uniform"])
def test_initializer_distribution(ops_backend, shape, family, uniform):
    weights = _FAMILIES[family](shape, uniform=uniform)
    _assert_distribution(ops_backend, weights, shape, family, uniform)


@pytest.mark.parametrize("ops_backend,shape", [
    pytest.param("cpu", _ORTHOGONAL_SHAPES["tall"], id="tall-cpu"),
    pytest.param("cpu", _ORTHOGONAL_SHAPES["wide"], marks=_WIDE_QR, id="wide-cpu"),
    pytest.param("cpu", _ORTHOGONAL_SHAPES["kernel"], marks=_WIDE_QR, id="kernel-cpu"),
    *[
        pytest.param("gpu", shape, marks=(pytest.mark.gpu, _GPU_SHAPE), id=f"{name}-gpu")
        for name, shape in _ORTHOGONAL_SHAPES.items()
    ],
], indirect=["ops_backend"])
@pytest.mark.parametrize("gain", [1.0, 1.75])
def test_orthogonal(ops_backend, shape, gain):
    xp = ops_backend.xp
    weights = Orthogonal(shape, gain=gain)
    assert isinstance(weights, xp.ndarray)
    assert weights.shape == shape
    assert weights.dtype == ops_backend.DTYPE
    matrix = weights.reshape(shape[0], -1)
    rows, cols = matrix.shape
    gram = matrix.T @ matrix if rows >= cols else matrix @ matrix.T
    expected = gain ** 2 * xp.eye(min(rows, cols), dtype=weights.dtype)
    xp.testing.assert_allclose(gram, expected, rtol=1e-6, atol=1e-8)


def test_orthogonal_requires_matrix_or_kernel(lunar):
    with pytest.raises(ValueError):
        Orthogonal((8,))


def test_initialization_tables_cover_registries():
    assert set(_ALIASES) == set(ALIASES)
    assert set(_AUTO_FAMILY) == {*ACTIVATIONS, None}


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("alias", [
    pytest.param(alias, marks=() if alias.startswith("xavier_") else _FAN_LAYOUT)
    for alias in _ALIASES
])
def test_get_initialization_alias(ops_backend, alias):
    family, kind = alias.split("_")
    weights = get_initialization(alias.upper())(_DENSE_SHAPE)
    _assert_distribution(ops_backend, weights, _DENSE_SHAPE, family, uniform=(kind == "uniform"))


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("alias,uniform", [
    pytest.param("he_normal", False, marks=_FAN_LAYOUT),
    pytest.param("he_normal", True, marks=_ALIAS_OPTIONS),
    pytest.param("xavier_uniform", False, marks=_ALIAS_OPTIONS),
    pytest.param("xavier_uniform", True),
    pytest.param("lecun_normal", False, marks=_FAN_LAYOUT),
    pytest.param("lecun_normal", True, marks=_ALIAS_OPTIONS),
    *[
        pytest.param(alias, uniform, marks=_ALIAS_UNIFORM_ARGUMENT)
        for alias in _ALIASES if alias in _ALIASES_WITHOUT_UNIFORM_PARAMETER
        for uniform in (False, True)
    ],
])
def test_initialize_weights_alias_selects_named_distribution(ops_backend, alias, uniform):
    family, kind = alias.split("_")
    weights, _ = initialize_weights(_DENSE_SHAPE, (400,), alias, "linear", uniform=uniform)
    _assert_distribution(ops_backend, weights, _DENSE_SHAPE, family, uniform=(kind == "uniform"))


@pytest.mark.parametrize("activation,family", [
    pytest.param(*case.values, id=case.id, marks=_ALIAS_OPTIONS)
    if case.values[0] in {None, "None", "relu6"} else case
    for case in _AUTO_CASES
])
def test_get_initialization_auto(activation, family):
    assert get_initialization("auto", activation) is _FAMILIES[family]


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("activation,family", _AUTO_CASES)
@pytest.mark.xfail(strict=True, reason="K-060", raises=ValueError)
def test_initialize_weights_auto(ops_backend, activation, family):
    gain = 1.5
    weights, _ = initialize_weights(_DENSE_SHAPE, (400,), "AuTo", activation, gain=gain)
    _assert_distribution(ops_backend, weights, _DENSE_SHAPE, family, uniform=False, gain=gain)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("method", [
    pytest.param("orthogonal"),
    *[
        pytest.param(
            method,
            marks=_ALIAS_UNIFORM_ARGUMENT if method in _ALIASES_WITHOUT_UNIFORM_PARAMETER else _ALIAS_OPTIONS,
        )
        for method in (*_FAMILIES, *_ALIASES)
    ],
])
def test_initialize_weights_gain(ops_backend, method):
    shape = (12, 5)
    gain = 1.75
    ops_backend.set_seed(17)
    unit, unit_bias = initialize_weights(shape, (12,), method, "relu")
    ops_backend.set_seed(17)
    scaled, scaled_bias = initialize_weights(shape, (12,), method, "relu", gain=gain)
    np.testing.assert_allclose(scaled, gain * unit, rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(scaled_bias, unit_bias)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("method", [
    *_FAMILIES,
    pytest.param("orthogonal", marks=pytest.mark.xfail(strict=True, reason="K-312", raises=TypeError)),
])
def test_initializer_name_is_case_insensitive(ops_backend, method):
    shape = (12, 5)
    ops_backend.set_seed(17)
    expected, _ = initialize_weights(shape, (12,), method, "linear")
    ops_backend.set_seed(17)
    actual, _ = initialize_weights(shape, (12,), method.upper(), "linear")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.xfail(strict=True, reason="K-311", raises=TypeError)
def test_initialize_weights_custom_callable(ops_backend):
    def initializer(shape):
        return ops_backend.xp.arange(1, 7, dtype=ops_backend.DTYPE).reshape(shape)

    assert get_initialization(initializer) is initializer
    weights, _ = initialize_weights((2, 3), (2,), initializer, "linear", gain=2)
    np.testing.assert_array_equal(weights, [[2, 4, 6], [8, 10, 12]])


@pytest.mark.parametrize("name,activation,error", [
    ("missing_initializer", None, ValueError), (42, None, TypeError),
    ("auto", "missing_activation", ValueError),
])
def test_get_initialization_rejects_invalid_input(name, activation, error):
    with pytest.raises(error):
        get_initialization(name, activation)


@pytest.mark.parametrize("ops_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("activation,kwargs,bias_expected", [
    pytest.param("relu", {"bias": False, "bias_value": 0.3}, None, id="no-bias"),
    pytest.param("relu", {}, 0.01, id="relu-bias"),
    pytest.param("linear", {}, 0.0, id="linear-bias"),
    pytest.param("relu", {"zero_bias": True}, 0.0, id="zero-bias"),
    pytest.param("relu", {"zero_bias": True, "bias_value": -0.25}, -0.25, id="explicit-bias"),
])
def test_initialize_weights_repeats_seed_and_uses_backend_dtype(
    ops_backend, dtype, activation, kwargs, bias_expected,
):
    ops_backend.set_dtype(dtype)
    shape, bias_shape = (7, 3), (7, 1)
    ops_backend.set_seed(17)
    weights, bias = initialize_weights(shape, bias_shape, "xavier", activation, **kwargs)
    ops_backend.set_seed(17)
    repeated, _ = initialize_weights(shape, bias_shape, "xavier", activation, **kwargs)
    assert weights.shape == shape
    assert weights.dtype == ops_backend.DTYPE
    np.testing.assert_array_equal(weights, repeated)
    if bias_expected is None:
        assert bias is None
    else:
        assert bias.dtype == ops_backend.DTYPE
        np.testing.assert_array_equal(bias, np.full(bias_shape, bias_expected, dtype=dtype))
