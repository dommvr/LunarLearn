"""Direct, zero-based scheduler sequences against PyTorch CPU and scalar formulas."""

from math import cos, exp, expm1, pi, sqrt, tanh
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.optim import lr_scheduler as ref

from lunarlearn.nn.optim import schedulers as s
from lunarlearn.nn.optim.optimizers import Adam, Muon, SGDMomentum

pytestmark = pytest.mark.usefixtures("lunar")

BASE = 0.2
LOW = 0.02
METRICS = (1, 1.01, 1.02, 1, 1, 1, 1, 1, 1, 1, 1, 1)
LOSSES = (5, 6, 4, 3, 5, 5, 5, 5, 5, 5)
CYCLE = dict(max_value=0.4, total_steps=10, pct_start=0.4, div_factor=4,
             final_div_factor=10, min_momentum=0.7, max_momentum=0.96)


def _torch(cls, *, initial=BASE, last=None, offset=0, field="lr", **kwargs):
    def sequence(n):
        optimizer = torch.optim.SGD([torch.zeros(1, dtype=torch.float64)], lr=initial)
        scheduler = cls(optimizer, **kwargs)
        values = []
        for i in range(n):
            # PyTorch initializes step zero in the constructor except for metric schedules.
            if cls is ref.ReduceLROnPlateau:
                scheduler.step(METRICS[i])
            elif i and (last is None or i <= last):
                optimizer.step()
                scheduler.step()
            values.append(optimizer.param_groups[0][field] + offset)
        return values
    return sequence


def _one_cycle(field):
    return _torch(ref.OneCycleLR, max_lr=0.4, total_steps=10, pct_start=0.4, div_factor=4,
                  final_div_factor=10, base_momentum=0.7, max_momentum=0.96, last=9, field=field)


def _formula(fn):
    return lambda n: [fn(i) for i in range(n)]


def _cosine(peak, progress):
    return LOW + (peak - LOW) * cos(pi * min(progress, 1) / 2) ** 2


def _noam_cosine(i):
    # Vaswani et al., section 5.3. The peak is fixed once t reaches warmup_steps.
    peak = 1.5 / sqrt(16 * 4)
    t = i + 1
    return peak * t / 4 if t <= 4 else _cosine(peak, (t - 4) / 12)


def _tanh(i, reverse):
    # Normalize a centered tanh to reach both specified endpoints exactly.
    x = 2 * min(i / 8, 1) - 1
    fraction = (1 + (1 if reverse else -1) * tanh(2 * x) / tanh(2)) / 2
    return LOW + (BASE - LOW) * fraction


def _plateau(mode, cooldown):
    return _torch(ref.ReduceLROnPlateau, mode=mode, factor=0.5, patience=1, min_lr=0.03,
                  threshold=0.015, threshold_mode="abs", cooldown=cooldown)


# Each row specifies the public class, constructor arguments, oracle and sequence length.
CASES = [
    pytest.param(s.CosineAnnealing, dict(max_epochs=8, min_value=LOW),
                 _torch(ref.CosineAnnealingLR, T_max=8, eta_min=LOW, last=8), 12),
    pytest.param(s.CosinePowerAnnealing, dict(max_epochs=8, min_value=LOW, power=1.5),
                 _formula(lambda i: LOW + 0.18 * cos(pi * min(i, 8) / 16) ** 3), 12),
    pytest.param(s.ExponentialDecay, dict(decay_rate=0.8), _torch(ref.ExponentialLR, gamma=0.8), 10),
    pytest.param(s.ExponentialDecay, dict(decay_constant=0.3), _torch(ref.ExponentialLR, gamma=exp(-0.3)), 10),
    pytest.param(s.StepBased, dict(milestone=3, decay_rate=0.6), _torch(ref.StepLR, step_size=3, gamma=0.6), 11),
    pytest.param(s.MultiStep, dict(milestones=[6, 2, 2], decay_rate=0.7),
                 _torch(ref.MultiStepLR, milestones=[2, 2, 6], gamma=0.7), 10),
    pytest.param(s.PolynomialDecay, dict(max_epochs=8, power=2.5, end_value=LOW),
                 _torch(ref.PolynomialLR, initial=BASE - LOW, offset=LOW, total_iters=8, power=2.5), 12),
    pytest.param(s.TimeBased, dict(decay_rate=0.3), _formula(lambda i: BASE / (1 + 0.3 * i)), 10),
    pytest.param(s.FixedStep, dict(milestone=3, decay_rate=0.4),
                 _formula(lambda i: BASE / (1 + 0.4 * (i // 3))), 11),
    *[pytest.param(s.CyclicLR, dict(base_value=LOW, max_value=0.5, step_size=3, mode=mode, gamma=0.9),
                   _torch(ref.CyclicLR, base_lr=LOW, max_lr=0.5, step_size_up=3, mode=mode,
                          gamma=0.9, cycle_momentum=False), 17, id=mode)
      for mode in ("triangular", "triangular2", "exp_range")],
    # K-547: after construction the amplitude is zero.
    *[pytest.param(s.WarmRestartsCosineAnnealing, dict(min_value=LOW, max_value=0.5, milestone=3, multiplier=m),
                   _torch(ref.CosineAnnealingWarmRestarts, initial=0.5, T_0=3, T_mult=m, eta_min=LOW),
                   24, id=f"restarts-{m}")
      for m in (1, 2)],
    pytest.param(s.FlatAnnealing, dict(max_epochs=8, flat_fraction=0.25, min_value=LOW),
                 _formula(lambda i: _cosine(BASE, max(i - 2, 0) / 6)), 12),
    # ULMFiT, eq. 3. The nonzero lower bound is the peak divided by ratio.
    pytest.param(s.SlantedTriangularLR, dict(max_epochs=8, cut_frac=0.25, ratio=10),
                 _formula(lambda i: LOW + 0.18 * max(0, min(i / 2, (8 - i) / 6))), 12),
    pytest.param(s.LinearWarmup, dict(warmup_epochs=3, total_epochs=8, min_value=LOW),
                 _formula(lambda i: LOW + 0.18 * ((i + 1) / 3 if i < 3 else max(0, (8 - i) / 5))), 12),
    pytest.param(s.ExponentialWarmup, dict(warmup_epochs=3),
                 _formula(lambda i: BASE * expm1(min(i + 1, 3) / 3) / expm1(1)), 8),
    # K-387 also affects both tails.
    pytest.param(s.ExponentialWarmup, dict(warmup_epochs=3, max_epochs=8, min_value=LOW),
                 _formula(lambda i: BASE * expm1((i + 1) / 3) / expm1(1) if i < 3
                          else LOW + 0.18 * max(0, (8 - i) / 5)), 12),
    pytest.param(s.WarmCosineAnnealing, dict(warmup_epochs=3, max_epochs=8, min_value=LOW),
                 _formula(lambda i: BASE * (i + 1) / 3 if i < 3 else _cosine(BASE, (i - 3) / 5)), 12),
    pytest.param(s.Noam, dict(model_dim=16, warmup_steps=4, factor=1.5),
                 _formula(lambda i: 1.5 / 4 * min((i + 1) / 8, 1 / sqrt(i + 1))), 12),
    # K-389 also affects the cosine phase.
    pytest.param(s.NoamWarmCosine, dict(model_dim=16, warmup_steps=4, max_steps=16, min_value=LOW, factor=1.5),
                 _formula(_noam_cosine), 20),
    pytest.param(s.GradualWarmup, dict(warmup_epochs=4), _formula(lambda i: BASE * min(i + 1, 4) / 4), 9),
    pytest.param(s.GradualWarmup, dict(warmup_epochs=4, multiplier=3),
                 _formula(lambda i: BASE * (1 + 2 * min(i + 1, 4) / 4)), 9),
    *[pytest.param(s.TanhDecay, dict(max_epochs=8, min_value=LOW, alpha=2, reverse=reverse),
                   _formula(lambda i, r=reverse: _tanh(i, r)), 12, id=f"tanh-reverse-{reverse}") for reverse in (False, True)],
    # K-387 also affects the tail after total_steps.
    pytest.param(s.OneCycleLR, CYCLE, _one_cycle("lr"), 14),
    pytest.param(s.ReduceLROnPlateau, dict(mode="max", patience=1, factor=0.5, min_value=0.03, threshold=0.015),
                 _plateau("max", 0), 12),
    pytest.param(s.ReduceLROnPlateau, dict(mode="min", patience=1, factor=0.5, min_value=0.03,
                                         threshold=0.015, cooldown=2), _plateau("min", 2), 12),
    # Improvements compound up to 0.6. Each pair of bad losses halves the current value.
    pytest.param(s.AdaS, dict(patience=2, factor_up=1.5, factor_down=0.5, min_value=0.1, max_value=0.6),
                 lambda n: [0.3, 0.3, 0.45, 0.6, 0.6, 0.3, 0.3, 0.15, 0.15, 0.1][:n], 10),
]


def _run(schedule, steps):
    values = []
    for i in steps:
        if isinstance(schedule, s.ReduceLROnPlateau):
            schedule.step(METRICS[i])
        elif isinstance(schedule, s.AdaS):
            schedule.step(LOSSES[i], step=i)
        else:
            schedule.step(i)
        values.append(float(getattr(schedule.target, schedule.attr_name)))
    return values


@pytest.mark.parametrize("cls,kwargs,oracle,n", CASES)
def test_sequence(cls, kwargs, oracle, n):
    expected = oracle(n)
    target = SimpleNamespace(learning_rate=BASE)
    actual = _run(cls(target, "learning_rate", **kwargs), range(n))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("cls,kwargs,oracle,n", CASES)
def test_resume_other_attribute(cls, kwargs, oracle, n):
    # Restore the target's current value separately, as with an optimizer checkpoint.
    target = SimpleNamespace(learning_rate=7, temperature=BASE)
    schedule = cls(target, "temperature", **kwargs)
    mid = n // 2
    prefix = _run(schedule, range(mid))
    restored = SimpleNamespace(learning_rate=7, temperature=target.temperature)
    resumed = cls(restored, "temperature", **kwargs)
    resumed.load_state_dict(schedule.state_dict())
    suffix = _run(resumed, range(mid, n))
    assert target.learning_rate == restored.learning_rate == 7
    assert resumed.target is restored
    np.testing.assert_allclose(prefix + suffix, oracle(n), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("optimizer,field", [(Muon, "momentum"), (SGDMomentum, "beta"), (Adam, "beta1")])
def test_one_cycle_momentum(optimizer, field):
    target = optimizer()
    schedule = s.OneCycleLR(target, "learning_rate", **CYCLE)
    actual = []
    for i in range(14):
        schedule.step(i)
        actual.append(float(getattr(target, field)))
    np.testing.assert_allclose(actual, _one_cycle("momentum")(14), rtol=1e-12)


@pytest.mark.parametrize("cls,kwargs,mode", [
    (s.CyclicLR, dict(base_value=LOW, max_value=BASE, step_size=2, mode="exp_range"), "step"),
    (s.ReduceLROnPlateau, dict(mode="max"), "epoch"),
])
def test_scheduler_mode(cls, kwargs, mode):
    schedule = cls(SimpleNamespace(rate=BASE), "rate", **kwargs)
    assert schedule.mode == mode


@pytest.mark.parametrize("cls", [s.ExponentialWarmup, s.WarmCosineAnnealing])
def test_warmup_tail(cls):
    schedule = cls(SimpleNamespace(rate=BASE), "rate", warmup_epochs=3, max_epochs=8, min_value=LOW)
    assert _run(schedule, range(8, 12)) == pytest.approx([LOW] * 4)


def test_noam_cosine_never_exceeds_peak():
    schedule = s.NoamWarmCosine(SimpleNamespace(rate=BASE), "rate", model_dim=16,
                                warmup_steps=4, max_steps=16, factor=1.5, min_value=LOW)
    tail = _run(schedule, range(4, 20))
    assert max(tail) <= 1.5 / sqrt(16 * 4)
    assert all(delta <= 0 for delta in np.diff(tail))


@pytest.mark.parametrize("multiplier", [1, 3])
def test_gradual_handoff(multiplier):
    target = SimpleNamespace(rate=BASE)
    after = s.StepBased(SimpleNamespace(rate=BASE * multiplier), "rate", milestone=2, decay_rate=0.5)
    schedule = s.GradualWarmup(target, "rate", warmup_epochs=3, multiplier=multiplier, after_scheduler=after)
    values = _run(schedule, range(10))
    assert values[3:] == pytest.approx([multiplier * BASE * 0.5 ** (i // 2) for i in range(7)])


def test_one_cycle_tail():
    schedule = s.OneCycleLR(SimpleNamespace(rate=BASE), "rate", **CYCLE)
    assert _run(schedule, range(10, 14)) == pytest.approx([0.01] * 4)


def test_adas_compounds_without_waiting():
    target = SimpleNamespace(rate=BASE)
    schedule = s.AdaS(target, "rate", max_value=1, patience=1, factor_up=1.5, factor_down=0.4, mode="step")
    assert _run(schedule, range(4)) == pytest.approx([0.3, 0.12, 0.18, 0.27])
    assert schedule.last_step == 3


def test_adas_missing_loss_preserves_value():
    target = SimpleNamespace(rate=BASE)
    schedule = s.AdaS(target, "rate", max_value=1, factor_up=1.5)
    schedule.step(5, step=0)
    schedule.step(step=1)
    assert float(target.rate) == pytest.approx(0.3)


def test_plateau_resume_during_cooldown():
    kwargs = dict(patience=1, factor=0.5, min_value=0.03, threshold=0.015, cooldown=2)
    first = s.ReduceLROnPlateau(SimpleNamespace(rate=BASE), "rate", **kwargs)
    _run(first, range(3))
    second = s.ReduceLROnPlateau(SimpleNamespace(rate=first.get_value()), "rate", **kwargs)
    second.load_state_dict(first.state_dict())
    assert second.cooldown_counter == 2
    assert _run(second, range(3, 5)) == pytest.approx(_plateau("min", 2)(5)[3:])
    assert second.cooldown_counter == 0


@pytest.mark.parametrize("total,pct", [(17, 0.3), (11, 0.55)])
def test_one_cycle_fractional_peak(total, pct):
    # PyTorch keeps the peak index pct_start * total_steps - 1 as a float, so it can fall between two steps.
    reference = dict(max_lr=0.4, total_steps=total, pct_start=pct, div_factor=4, final_div_factor=10,
                     base_momentum=0.7, max_momentum=0.96, last=total - 1)
    target = SGDMomentum()
    schedule = s.OneCycleLR(target, "learning_rate", max_value=0.4, total_steps=total, pct_start=pct,
                            div_factor=4, final_div_factor=10, min_momentum=0.7, max_momentum=0.96)
    rates, momenta = [], []
    for i in range(total + 2):
        schedule.step(i)
        rates.append(float(target.learning_rate))
        momenta.append(float(target.beta))
    np.testing.assert_allclose(rates, _torch(ref.OneCycleLR, **reference)(total + 2), rtol=1e-12)
    np.testing.assert_allclose(momenta, _torch(ref.OneCycleLR, field="momentum", **reference)(total + 2), rtol=1e-12)


def test_plateau_max_threshold():
    # In max mode a rise smaller than the absolute threshold is not an improvement.
    metrics = (1, 1.01, 1.012, 1.03, 1.04, 1.05, 1.07, 1.08)
    optimizer = torch.optim.SGD([torch.zeros(1, dtype=torch.float64)], lr=BASE)
    reference = ref.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1, min_lr=0.03,
                                      threshold=0.015, threshold_mode="abs")
    schedule = s.ReduceLROnPlateau(SimpleNamespace(rate=BASE), "rate", mode="max", factor=0.5, patience=1,
                                   min_value=0.03, threshold=0.015)
    expected, actual = [], []
    for metric in metrics:
        reference.step(metric)
        expected.append(optimizer.param_groups[0]["lr"])
        schedule.step(metric)
        actual.append(float(schedule.get_value()))
    assert min(expected) < BASE
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
