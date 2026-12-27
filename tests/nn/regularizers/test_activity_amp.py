"""Activity penalties under autocast at the largest loss scale (K-955, D-236).

Backward multiplies every gradient by the loss scale S = 65536, the default
maximum. That factor is infinite in float16, so a penalty may use half
precision only below its own mean. The oracle is the same step without AMP,
which test_activity_regularizers.py compares with PyTorch.
"""

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.amp.loss_scaler import DynamicLossScaler
from lunarlearn.core import Tensor, ops
from lunarlearn.core.backend import backend
from lunarlearn.nn import regularizers as reg
from lunarlearn.nn.layers import Dense

pytestmark = pytest.mark.gpu

_SCALE = 65536
_LAM = 1e-4
_NOISE_SEED = 11


@pytest.fixture
def mixed(lunar, gpu, monkeypatch):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    monkeypatch.setattr(amp.STATE, "_scaler", DynamicLossScaler(init_scale=_SCALE))
    return gpu


def _dense(xp, activation="linear", factor=1.0):
    """Dense(3) on two features with fixed weights, multiplied by factor."""
    layer = Dense(3, activation=activation)
    layer.initialize((2,))
    layer.W.data[...] = factor * xp.asarray([[0.5, -0.75], [1.25, 0.25], [-0.5, 1.0]])
    layer.b.data[...] = xp.asarray([0.25, -0.5, 0.125]).reshape(layer.b.shape)
    return layer


def _docstring_hook():
    """The function from the ActivationHook docstring."""
    return reg.ActivationHook(lambda A: 1e-4 * ops.mean(A ** 2))


# =====================================================================
# Gradients at the largest loss scale
# =====================================================================

def _gradients(xp, activation, penalty, enable_amp):
    """Weight gradients of main loss + penalty after division by the loss scale."""
    layer = _dense(xp, activation)
    layer.activity_regularizer = penalty
    x = Tensor(xp.asarray([[0.5, -1.0], [1.5, 0.75], [-0.25, 2.0], [1.0, 1.0]], dtype="float32"))
    xp.random.seed(_NOISE_SEED)
    with amp.autocast(enabled=enable_amp):
        out = layer(x)
    # The main loss has the size of the penalty, so neither hides in the tolerance of the other.
    loss = _LAM * ops.mean(out.astype("float32") ** 2)
    for value in layer.pop_activity_penalties():
        loss = loss + value
    amp.scale_loss(loss).backward()
    amp.update_scale()  # Scaling must not continue in the next run without AMP.
    scale = _SCALE if enable_amp else 1
    return xp.concatenate([(p.grad / scale).ravel() for p in layer.parameters()])


@pytest.mark.parametrize("activation, penalty", [
    ("tanh", lambda: reg.Activity(_LAM, "l1")),
    ("tanh", lambda: reg.Activity(_LAM, "l2")),
    ("tanh", lambda: reg.Noise(_LAM, sigma=0.5, mode="additive")),
    ("tanh", lambda: reg.Noise(_LAM, sigma=0.5, mode="consistency")),
    ("softmax", lambda: reg.FisherLogit(_LAM, "mean")),
    ("softmax", lambda: reg.FisherLogit(_LAM, "sum")),
    ("tanh", _docstring_hook),
], ids=["l1", "l2", "additive", "consistency", "fisher-mean", "fisher-sum", "hook"])
@pytest.mark.xfail(strict=True, reason="K-955")
def test_gradients_at_largest_scale(mixed, activation, penalty):
    plain = _gradients(mixed, activation, None, True)
    # Without a penalty this scale is safe, so an overflow comes from the penalty.
    assert mixed.isfinite(plain).all()

    expected = _gradients(mixed, activation, penalty(), False)
    assert abs(expected - plain).max() > 0.05 * abs(expected).max()
    actual = _gradients(mixed, activation, penalty(), True)
    assert mixed.isfinite(actual).all()
    mixed.testing.assert_allclose(actual, expected, rtol=0, atol=5e-3 * float(abs(expected).max()))


# =====================================================================
# Large half precision outputs
# =====================================================================

@pytest.mark.parametrize("penalty", [
    lambda: reg.Activity(_LAM, "l2"),
    _docstring_hook,
    lambda: reg.Noise(_LAM, sigma=1.0, mode="consistency"),
], ids=["l2", "hook", "consistency"])
@pytest.mark.parametrize("factor, large_mean", [
    (140.0, False),
    # The mean itself exceeds the float16 range before lam makes it small.
    pytest.param(1000.0, True, marks=pytest.mark.xfail(strict=True, reason="K-955")),
], ids=["large-square", "large-mean"])
def test_square_of_large_half_output(mixed, penalty, factor, large_mean):
    layer = _dense(mixed, factor=factor)
    layer.activity_regularizer = penalty()
    outputs = []
    forward = layer.forward

    def observe(x):
        outputs.append(forward(x))
        return outputs[-1]

    layer.forward = observe
    mixed.random.seed(_NOISE_SEED)
    with amp.autocast():
        layer(Tensor(mixed.asarray([[1.0, -1.0], [2.0, 0.5]], dtype="float32")))
    assert all(out.dtype == np.float16 for out in outputs)

    values = [out.data.get().astype(np.float64) for out in outputs]
    # Noise compares two passes, the other penalties use the output itself.
    base = values[1] - values[0] if len(values) == 2 else values[0]
    assert np.abs(base).max() > 256  # 256**2 = 65536 is above the float16 maximum 65504.
    assert (np.mean(base ** 2) > 65504) == large_mean
    (value,) = layer.pop_activity_penalties()
    # The tolerance leaves room for rounding the mean and lam to float16.
    np.testing.assert_allclose(float(value.data), _LAM * np.mean(base ** 2), rtol=2e-3)


# =====================================================================
# Precision seen by the layer and by a user function
# =====================================================================

@pytest.mark.parametrize("enabled", [False, True])
def test_second_noise_pass_keeps_precision(mixed, monkeypatch, enabled):
    layer = _dense(mixed, "tanh")
    layer.activity_regularizer = reg.Noise(_LAM, mode="consistency")
    forward, dtypes = layer.forward, []

    def observe(x):
        out = forward(x)
        dtypes.append((layer.W.compute.dtype, out.dtype))
        return out

    monkeypatch.setattr(layer, "forward", observe)
    with amp.autocast(enabled=enabled):
        layer(Tensor(mixed.ones((2, 2), dtype="float32")))
    expected = np.float16 if enabled else np.float32
    assert dtypes == [(expected, expected)] * 2


@pytest.mark.xfail(strict=True, reason="K-955")
def test_hook_function_gets_master_precision(mixed):
    layer = _dense(mixed, "tanh")
    dtypes = []

    def penalty(A):
        dtypes.extend([A.dtype, (_LAM * A).dtype])
        return _LAM * ops.mean(A)

    layer.activity_regularizer = reg.ActivationHook(penalty)
    with amp.autocast():
        out = layer(Tensor(mixed.ones((2, 2), dtype="float32")))
    # Only the penalty changes precision, the output for the next layer does not.
    assert out.dtype == np.float16
    assert dtypes == [np.float32, np.float32]
