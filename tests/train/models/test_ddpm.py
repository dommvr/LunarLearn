"""DDPM equations from Ho et al. (2020) and end-to-end sampling."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense, Embedding
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.callbacks import ModelEMA
from lunarlearn.train.models.diffusion.ddpm import DDPM, DiffusionSchedule, TimeChannel, UNetEpsPredictor
from tests.core.ops_checks import ops_backend as ops_backend
from tests.train.models.zoo_checks import check_devices, check_restore, check_training, image


@pytest.fixture
def xp(ops_backend):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    return ops_backend.xp


def _host(array):
    return backend.to_device(array, "cpu")


def test_diffusion_exports():
    from lunarlearn.train.models import diffusion
    from lunarlearn.train.models.diffusion import DDPM, DiffusionSchedule, UNetEpsPredictor

    for cls in (DDPM, DiffusionSchedule, UNetEpsPredictor):
        assert cls.__name__ in diffusion.__all__


def _schedule_call(method, t):
    schedule = DiffusionSchedule(8)
    x = Tensor([[1., 0.], [0., 1.]])
    if method == "q_sample":
        return schedule.q_sample(x, t, x).data
    if method == "p_sample":
        backend.set_seed(17)
        return schedule.p_sample(lambda x, t: x, x, t).data
    mean, _ = schedule.p_mean_variance(lambda x, t: x, x, t)
    return mean.data


@pytest.mark.parametrize("method", ["q_sample", "p_mean_variance", "p_sample"])
@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("bad", [-1, 8, 2.5])
def test_invalid_steps(xp, method, tensor, bad):
    t = xp.array([0, bad])
    with pytest.raises(ValueError) as error:
        _schedule_call(method, Tensor(t) if tensor else t)
    assert "[0, 8)" in str(error.value)
    assert str(bad) in str(error.value).replace("[0, 8)", "")


@pytest.mark.parametrize("method", ["q_sample", "p_mean_variance", "p_sample"])
def test_integral_float_steps(xp, method):
    expected = _host(_schedule_call(method, xp.array([0, 7])))
    for t in (xp.array([0., 7.]), Tensor([0, 7])):
        np.testing.assert_array_equal(_host(_schedule_call(method, t)), expected)


def _reference(n, start=1e-4, end=0.02):
    beta = np.linspace(start, end, n, dtype=np.float64)
    bar = np.cumprod(1 - beta)
    prev = np.r_[1., bar[:-1]]
    return beta, bar, prev, beta * (1 - prev) / (1 - bar)


@pytest.mark.parametrize("n", [1, 50, 1000])
def test_schedule(xp, n):
    schedule = DiffusionSchedule(n)
    beta, bar, prev, variance = _reference(n)
    for actual, expected in [(schedule.betas, beta), (schedule.alphas_cumprod, bar),
                             (schedule.alphas_cumprod_prev, prev), (schedule.posterior_variance, variance)]:
        assert actual.dtype == backend.DTYPE and isinstance(actual, xp.ndarray)
        # Subtraction from one loses up to four significant digits at the first steps.
        np.testing.assert_allclose(_host(actual), expected, rtol=4e-4 if xp is not np else 1e-12)


@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 4, 5)])
@pytest.mark.parametrize("tensor", [False, True])
def test_forward_diffusion(xp, shape, tensor):
    x, noise = image(*shape), image(*shape)
    t = xp.array([49, 0, 7])
    actual = DiffusionSchedule(50).q_sample(x, Tensor(t) if tensor else t, noise)
    bar = _reference(50)[1][[49, 0, 7]].reshape(3, *([1] * (len(shape) - 1)))
    expected = np.sqrt(bar) * _host(x.data) + np.sqrt(1 - bar) * _host(noise.data)
    assert actual.shape == shape and actual.dtype == backend.DTYPE
    np.testing.assert_allclose(_host(actual.data), expected, atol=6e-6 if xp is not np else 1e-13)


@pytest.mark.parametrize("shape", [(3, 2), (3, 1, 4, 5)])
@pytest.mark.parametrize("tensor", [False, True])
# K-902 masks the incorrect reverse mean (K-903).
def test_reverse_posterior(xp, shape, tensor):
    x, eps = image(*shape), image(*shape)
    indices = [7, 49, 0]
    t = xp.array(indices)
    mean, var = DiffusionSchedule(50).p_mean_variance(lambda x, t: eps, x, Tensor(t) if tensor else t)
    beta, bar, prev, variance = [a[indices].reshape(3, *([1] * (len(shape) - 1))) for a in _reference(50)]
    xt, e = _host(x.data), _host(eps.data)
    eq11 = (xt - beta * e / np.sqrt(1 - bar)) / np.sqrt(1 - beta)
    x0 = (xt - np.sqrt(1 - bar) * e) / np.sqrt(bar)
    eq7 = (np.sqrt(prev) * beta * x0 + np.sqrt(1 - beta) * (1 - prev) * xt) / (1 - bar)
    np.testing.assert_allclose(eq11, eq7, rtol=1e-12, atol=1e-13)
    assert var.shape == variance.shape and mean.shape == shape
    np.testing.assert_allclose(_host(mean.data), eq7, atol=6e-6 if xp is not np else 1e-12)
    np.testing.assert_allclose(_host(var), variance, rtol=4e-4 if xp is not np else 1e-12)


def test_reverse_coefficients(lunar):
    # A singleton batch broadcasts even with the original gather implementation.
    x = Tensor([[1., 0.]])
    eps = Tensor([[0., 1.]])
    mean, _ = DiffusionSchedule(50).p_mean_variance(lambda x, t: eps, x, np.array([7]))
    beta, bar, _, _ = _reference(50)
    expected = np.array([[1., -beta[7] / np.sqrt(1 - bar[7])]]) / np.sqrt(1 - beta[7])
    np.testing.assert_allclose(mean.data, expected, rtol=1e-12)


@pytest.mark.parametrize("steps", [[0, 0, 0], [0, 7, 0]])
def test_reverse_noise(lunar, steps, monkeypatch):
    schedule = DiffusionSchedule(50)
    # Isolate the last-step mask from the schedule's own zero posterior variance.
    x = Tensor(np.zeros((3, 2)))
    monkeypatch.setattr(schedule, "p_mean_variance", lambda *args: (x, np.full((3, 1), 0.25)))
    monkeypatch.setattr(np.random, "randn", lambda *shape: np.ones(shape))
    sample = schedule.p_sample(None, x, Tensor(steps))
    np.testing.assert_array_equal(sample.data, np.repeat(np.sign(steps)[:, None] * 0.5, 2, axis=1))


class _Probe(Module):
    def __init__(self):
        super().__init__()
        self.linear = Dense(2)
        self.calls = []

    def forward(self, x, t):
        self.calls.append((self.training, self.linear.training, backend.is_grad_enabled(), x, t))
        return self.linear(x)


def test_noise_loss(xp):
    model = _Probe()
    ddpm = DDPM(model, DiffusionSchedule(5, 0.1, 0.2))
    x = image(2048, 2)
    loss = ddpm(x)
    _, _, _, xt, t = model.calls[0]
    steps = _host(t.data)
    np.testing.assert_array_equal(np.unique(steps), np.arange(5))
    bar = _reference(5, 0.1, 0.2)[1][steps.astype(int), None]
    noise = (_host(xt.data) - np.sqrt(bar) * _host(x.data)) / np.sqrt(1 - bar)
    diff = _host(model.linear(xt).data) - noise
    assert loss.shape == ()
    tol = 2e-5 if xp is not np else 1e-12
    np.testing.assert_allclose(_host(loss.data), np.mean(diff**2), rtol=tol)
    loss.backward()
    np.testing.assert_allclose(_host(model.linear.W.grad), diff.T @ _host(xt.data) * (2 / diff.size),
                               atol=tol)


@pytest.mark.parametrize("training", [True, False])
def test_sample_modes_and_seed(xp, training):
    model = _Probe()
    ddpm = DDPM(model, DiffusionSchedule(4))
    if not training:
        ddpm.eval()
    # Lazy initialization consumes random draws only on the first call.
    model.linear(image(3, 2))
    model.linear.eval()
    for repeat in range(2):
        backend.set_seed(41)
        sample = ddpm.sample((3, 2))
        assert not sample.requires_grad and sample.shape == (3, 2)
        assert ddpm.training == model.training == training and not model.linear.training
        assert backend.is_grad_enabled()
        assert len(model.calls) == 4
        for i, (train, layer, grad, x, t) in enumerate(model.calls):
            assert not (train or layer or grad or x.requires_grad)
            np.testing.assert_array_equal(_host(t.data), np.full(3, 3 - i))
        model.calls.clear()
        if repeat == 0:
            first = sample.data.copy()
        else:
            np.testing.assert_array_equal(_host(sample.data), _host(first))


@pytest.mark.gpu
def test_sample_on_weight_device(lunar, gpu):
    schedule = DiffusionSchedule(3)
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    model = _Probe()
    model.linear(image(3, 2))
    backend.use_cpu()
    y = DDPM(model, schedule).sample((3, 2))
    assert y.device == "gpu" and y.dtype == np.float32
    assert all(x.device == t.device == "gpu" for _, _, _, x, t in model.calls)


def test_gaussian_sampler(lunar):
    # For X0 ~ N(mu, I), E[noise | Xt] = sqrt(1-bar) * (Xt - sqrt(bar)*mu).
    # At T=1000 the initial mean error at output is bar_T*mu < 0.0001.
    # Fixed-small variance loses sum(prev*(beta-beta_tilde)) < 0.01.
    n, mu = 4096, 1.5
    beta, bar, prev, var = _reference(1000)
    assert np.sum(prev * (beta - var)) < 0.01

    class Gaussian(Module):
        def forward(self, x, t):
            a = bar[t.data.astype(int), None]
            return Tensor(np.sqrt(1 - a) * (x.data - np.sqrt(a) * mu))

    samples = DDPM(Gaussian(), DiffusionSchedule()).sample((n, 1)).data
    assert abs(samples.mean() - mu) < 5 / np.sqrt(n) + 0.0001
    assert abs(samples.var() - 1) < 5 * np.sqrt(2 / (n - 1)) + 0.01


@pytest.mark.parametrize("n", [1, 8])
def test_time_channel(xp, n):
    x = image(3, 2, 4, 5)
    times = [0, n // 2, n - 1]
    layer = TimeChannel(n)
    y = layer(x, Tensor(times))
    np.testing.assert_array_equal(_host(y.data[:, :2]), _host(x.data))
    expected = np.broadcast_to(np.array(times)[:, None, None] / max(n - 1, 1), (3, 4, 5))
    np.testing.assert_allclose(_host(y.data[:, 2]), expected)
    other = layer(x, Tensor([0, n // 2, 0]))
    np.testing.assert_array_equal(_host(y.data[1]), _host(other.data[1]))


class _TimedUNet(UNetEpsPredictor):
    def __init__(self):
        super().__init__(in_channels=2, filters=4, depth=2, T=8)

    def forward(self, x):
        return super().forward(x, Tensor([0, 3, 7]))


def test_unet_training(xp):
    shape = (3, 2, 8, 12)
    check_training(_TimedUNet, shape, shape[1:])
    check_restore(_TimedUNet, shape)


@pytest.mark.gpu
def test_unet_devices(lunar, gpu):
    check_devices(_TimedUNet, (3, 2, 8, 12))


@pytest.mark.slow
def test_default_unet(lunar):
    backend.set_dtype("float32")
    model = UNetEpsPredictor()
    model.eval()
    with backend.no_grad():
        assert model(image(1, 3, 16, 16), Tensor([999])).shape == (1, 3, 16, 16)


@pytest.mark.parametrize("build", [lambda: TimeChannel(0), lambda: UNetEpsPredictor(T=-1),
                                   lambda: DiffusionSchedule(1.5), lambda: DiffusionSchedule(beta_end=1),
                                   lambda: DiffusionSchedule(beta_start=0)])
def test_invalid_arguments(lunar, build):
    with pytest.raises(ValueError):
        build()


def _draw(ddpm, n):
    backend.set_seed(123)
    return ddpm.sample((n, 2)).data


def test_sampling_with_ema(lunar):
    model = _Probe()
    ddpm = DDPM(model, DiffusionSchedule(3))
    model.linear(image(3, 2))
    ema = ModelEMA(decay=0.5)
    ema.update(model)
    model.linear.W.data[...] += 1
    expected = _draw(ddpm, 8)
    model.linear.W.data[...] += 1
    ema.update(model)
    current = _draw(ddpm, 8)
    assert not np.array_equal(expected, current)
    with ema.average_weights(model):
        np.testing.assert_allclose(_draw(ddpm, 8), expected, atol=1e-14)
    np.testing.assert_array_equal(_draw(ddpm, 8), current)


class _TimeMLP(Module):
    def __init__(self, steps):
        super().__init__()
        self.time = Embedding(steps, 64)
        self.project = Dense(64)
        self.hidden = Dense(64, activation="relu")
        self.hidden2 = Dense(64, activation="relu")
        self.hidden3 = Dense(64, activation="relu")
        self.out = Dense(2)

    def forward(self, x, t):
        time = self.time(t)
        h = self.project(x)
        for layer in (self.hidden, self.hidden2, self.hidden3):
            h = layer(h + time)
        return self.out(h)


def _energy(x, y):
    def distance(a, b):
        delta = a[:, None] - b[None, :]
        return np.sqrt(np.sum(delta**2, axis=-1)).mean()

    return np.sqrt(2 * distance(x, y) - distance(x, x) - distance(y, y))


def _centers():
    angles = np.arange(8) * np.pi / 4
    return 1.4 * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _cluster_fractions(samples):
    distances = np.linalg.norm(samples[:, None] - _centers(), axis=-1)
    # Fold each sector onto [0, pi/4). The middle half is closer to the gap.
    phase = np.arctan2(samples[:, 1], samples[:, 0]) % (np.pi / 4)
    return np.mean(distances.min(axis=1) <= 0.36), np.mean(abs(phase - np.pi / 8) < np.pi / 16)


# Seeds 42, 7, 123: (within 3 sigma, closer to gap) on 2000 EMA draws:
# (83.00%, 22.75%), (82.95%, 23.40%), (84.40%, 21.50%).
_MIN_NEAR = 0.75
_MAX_GAP = 0.35


def test_cluster_fractions():
    rng = np.random.default_rng(13)
    angles = rng.uniform(0, 2 * np.pi, 2000)
    ring = 1.4 * np.column_stack((np.cos(angles), np.sin(angles)))
    near, gap = _cluster_fractions(ring + rng.normal(0, 0.12, ring.shape))
    assert near < _MIN_NEAR and gap > _MAX_GAP
    real = _centers()[rng.integers(8, size=2000)] + rng.normal(0, 0.12, ring.shape)
    near, gap = _cluster_fractions(real)
    assert near >= _MIN_NEAR and gap <= _MAX_GAP


def _energy_baseline(data):
    # Across seeds 2026?2030, 42, 7 and 123, five pairs gave a noisy
    # estimate. Keep the sample size per pair equal to the EMA draw.
    return np.mean([_energy(data(512), data(512)) for _ in range(128)])


def test_energy_baseline():
    # For singletons the energy is sqrt(2 * distance). The first three
    # pairs give 0, 2, 1 and every further pair gives 1.
    from itertools import chain, cycle

    offsets = chain([0., 0., 0., 2.], cycle([0., 0.5]))

    def data(n):
        assert n == 512
        return np.array([[next(offsets), 0.]])

    assert _energy_baseline(data) == 1


@pytest.mark.slow
def test_eight_gaussians(lunar):
    backend.set_seed(42)
    rng = np.random.default_rng(42)
    centers = _centers()

    def data(n):
        return centers[rng.integers(8, size=n)] + rng.normal(0, 0.12, (n, 2))

    model = _TimeMLP(64)
    ddpm = DDPM(model, DiffusionSchedule(64, 0.001, 0.16))
    optimizer = Adam(learning_rate=0.003)
    ema = ModelEMA(decay=0.99)
    for _ in range(2000):
        model.zero_grad()
        loss = ddpm(Tensor(data(128)))
        loss.backward()
        optimizer.step(model.parameters(with_layer=True))
        ema.update(model)

    real = data(512)
    baseline = _energy_baseline(data)
    live = _draw(ddpm, 512)
    current = _energy(real, live)
    with ema.average_weights(model):
        samples = _draw(ddpm, 512)
        assert not np.array_equal(samples, live)
        averaged = _energy(real, samples)
        near, gap = _cluster_fractions(_draw(ddpm, 2000))
    assert near >= _MIN_NEAR
    assert gap <= _MAX_GAP
    assert averaged <= 2 * baseline
    assert averaged <= current


@pytest.mark.parametrize("shape", [(3, 2), (2, 1, 4, 5)])
def test_sampling_trajectory(lunar, shape, monkeypatch):
    draws, states = [], []
    randn = np.random.randn

    def record(*size):
        draws.append(randn(*size))
        return draws[-1].copy()

    def noise(x, t):
        return 0.8 * np.sin(1.3 * x + 0.1 * t)

    class Predictor(Module):
        def forward(self, x, t):
            states.append(x.data.copy())
            return Tensor(noise(x.data, t.data.reshape(-1, *([1] * (x.ndim - 1)))))

    n = 50
    ddpm = DDPM(Predictor(), DiffusionSchedule(n))
    monkeypatch.setattr(np.random, "randn", record)
    states.append(ddpm.sample(shape).data)

    # The sampler starts from the first draw and uses one new full-shape draw per step.
    beta, bar, prev, variance = _reference(n)
    assert len(states) == n + 1 and all(z.shape == shape for z in draws)
    x = draws[0]
    for i, t in enumerate(reversed(range(n))):
        np.testing.assert_allclose(states[i], x, rtol=1e-11, atol=1e-12)
        # The posterior mean from the reconstructed x0 (Eq. 7), not the library's Eq. 11.
        x0 = (x - np.sqrt(1 - bar[t]) * noise(x, t)) / np.sqrt(bar[t])
        x = (np.sqrt(prev[t]) * beta[t] * x0 + np.sqrt(1 - beta[t]) * (1 - prev[t]) * x) / (1 - bar[t])
        if t > 0:
            x = x + np.sqrt(variance[t]) * draws[i + 1]
    np.testing.assert_allclose(states[-1], x, rtol=1e-11, atol=1e-12)


def test_modes_after_failed_sampling(lunar):
    class Broken(_Probe):
        def forward(self, x, t):
            raise RuntimeError("broken predictor")

    model = Broken()
    ddpm = DDPM(model, DiffusionSchedule(3))
    model.linear.eval()
    with pytest.raises(RuntimeError, match="broken predictor"):
        ddpm.sample((3, 2))
    assert ddpm.training and model.training and not model.linear.training
    assert backend.is_grad_enabled()


def test_loss_noise_distribution(xp):
    # With x0 = 0 the predictor receives sqrt(1 - bar) * noise.
    n = 4096
    model = _Probe()
    DDPM(model, DiffusionSchedule(5, 0.1, 0.2))(Tensor(xp.zeros((n, 2)), dtype=backend.DTYPE))
    _, _, _, xt, t = model.calls[0]
    noise = _host(xt.data) / np.sqrt(1 - _reference(5, 0.1, 0.2)[1][_host(t.data), None])
    # Five standard errors: 1 / sqrt(n) for means and correlations, sqrt(2 / n) for variances.
    assert np.abs(noise.mean(axis=0)).max() < 5 / np.sqrt(n)
    assert np.abs(noise.var(axis=0) - 1).max() < 5 * np.sqrt(2 / n)
    assert abs(np.mean(noise[:, 0] * noise[:, 1])) < 5 / np.sqrt(n)
    assert abs(np.mean(noise[1:] * noise[:-1])) < 5 / np.sqrt(n)


def test_host_steps(xp):
    # Plain NumPy steps work for a batch on any device.
    schedule, steps = DiffusionSchedule(50), np.array([49, 0, 7])
    x, noise = image(3, 2), image(3, 2)
    results = []
    for t in (xp.asarray(steps), steps):
        backend.set_seed(5)
        results.append([schedule.q_sample(x, t, noise), schedule.p_sample(lambda x, t: noise, x, t)])
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_array_equal(_host(actual.data), _host(expected.data))


def test_sample_follows_weight_dtype(lunar):
    backend.set_dtype("float32")
    model = _Probe()
    model.linear(image(3, 2))
    ddpm = DDPM(model, DiffusionSchedule(3))
    backend.set_dtype("float64")
    assert ddpm.sample((3, 2)).dtype == np.float32
    assert all(x.dtype == np.float32 for _, _, _, x, _ in model.calls)


def test_sample_without_weights(xp):
    class Zero(Module):
        def forward(self, x, t):
            return x * 0

    sample = DDPM(Zero(), DiffusionSchedule(3)).sample((3, 2))
    assert isinstance(sample.data, xp.ndarray) and sample.dtype == backend.DTYPE


def test_boolean_step_count(lunar):
    with pytest.raises(ValueError, match="positive integer"):
        DiffusionSchedule(True)
