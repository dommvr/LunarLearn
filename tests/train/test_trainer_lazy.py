"""Random streams of lazy layers that Trainer initializes on a preview batch (D-134, D-140).

Trainer creates the weights from a derived seed and then restores the random
state, so the batch order matches a model with ready weights. The numbers that
created the weights must not come back later in auxiliary heads, Dropout masks
or shuffles (K-656).
"""

from itertools import combinations

import numpy as np
import pytest

from lunarlearn.amp import amp
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader.dataloader import DataLoader
from lunarlearn.data.dataloader.datasets import ArrayDataset
from lunarlearn.nn.container import Sequential
from lunarlearn.nn.deepsupervision import AuxiliaryClassifier, DeepSupervision
from lunarlearn.nn.layers import Dense, Dropout
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.trainer import Trainer
from tests.core.ops_checks import ops_backend as ops_backend

_DRAWS = ("rand", "randn", "normal", "standard_normal", "uniform", "permutation", "shuffle")


@pytest.fixture(autouse=True)
def _fresh_amp(ops_backend, monkeypatch):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())


def _loader(shuffle=True):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 6))
    return DataLoader(ArrayDataset(x, np.arange(12) % 3), batch_size=4, shuffle=shuffle)


def _trainer(*, dropout=False, heads=True):
    """Lazy layers, optionally with Dropout and two lazy auxiliary heads, and a zero learning rate."""
    middle = [Dropout(keep_prob=0.5)] if dropout else []
    model = Sequential(Dense(8, activation="tanh"), *middle, Dense(5, activation="tanh"), Dense(3))
    trainer = Trainer(model, SGD(0.0), CrossEntropy())
    if heads:
        trainer.deep_supervision = DeepSupervision()
        trainer.deep_supervision.add([
            AuxiliaryClassifier(0, Dense(3), CrossEntropy(), weight=0.5),
            AuxiliaryClassifier(-2, Dense(4), CrossEntropy(), weight=0.5),
        ])
    return trainer


def _weights(trainer, *, heads=True):
    scope = trainer._training_scope() if heads else trainer.model
    layers = [m for m in scope.modules() if isinstance(m, Dense)]
    return [backend.to_device(layer.W.data, "cpu") for layer in layers]


def _standardized(weights):
    return (weights - weights.mean()) / weights.std()


@pytest.mark.xfail(strict=True, reason="K-656")
def test_no_two_layers_share_their_random_numbers():
    trainer = _trainer()
    created = []
    trainer.register_hook("on_train_start", lambda trainer: created.extend(_weights(trainer, heads=False)))
    backend.set_seed(11)
    trainer.train(_loader(), train_amp=False)
    weights = _weights(trainer)
    assert [w.shape for w in weights] == [(8, 6), (5, 8), (3, 5), (3, 8), (4, 5)]
    for actual, expected in zip(weights[:3], created, strict=True):
        np.testing.assert_array_equal(actual, expected)  # The zero rate keeps the weights.
    for a, b in combinations(weights, 2):
        size = min(a.size, b.size)
        # Initializers only scale the numbers, so a repeated stream differs by one factor.
        difference = _standardized(a.ravel()[:size]) - _standardized(b.ravel()[:size])
        assert np.abs(difference).max() > 1e-3


class _Streams:
    """Record which part of the random stream every draw uses.

    NumPy exposes its state, so a draw is the set of 32-bit words it consumes.
    CuPy does not, so a draw is its position since the last cupy.random.seed().
    Two draws with a common element repeat random numbers.
    """

    def __init__(self, monkeypatch):
        self.weights, self.others = [], []
        self.target = self.others
        self.position = [None, 0]
        random = backend.xp.random
        on_gpu = backend.is_gpu()
        for name in _DRAWS:
            draw = getattr(random, name)
            monkeypatch.setattr(random, name, self._recorded(draw, self._gpu if on_gpu else self._cpu))
        if on_gpu:
            seed = random.seed

            def reseed(value):
                self.position = [value, 0]
                seed(value)

            monkeypatch.setattr(random, "seed", reseed)
        initialize = Dense.initialize

        def create(layer, shape):
            self.target = self.weights
            try:
                initialize(layer, shape)
            finally:
                self.target = self.others

        monkeypatch.setattr(Dense, "initialize", create)

    def _recorded(self, draw, consumed):
        def wrapper(*args, **kwargs):
            result, used = consumed(lambda: draw(*args, **kwargs))
            assert used
            self.target.append(used)
            return result
        return wrapper

    def _gpu(self, draw):
        used = {tuple(self.position)}
        self.position[1] += 1
        return draw(), used

    @staticmethod
    def _cpu(draw):
        source = np.random.RandomState()
        source.set_state(np.random.get_state())
        result = draw()
        _, keys, end, *_ = np.random.get_state()
        words = set()
        while source.get_state()[2] != end or not np.array_equal(source.get_state()[1], keys):
            words.add(int(source.randint(2**32, dtype=np.uint32)))
            assert len(words) < 10_000
        return result, words


@pytest.mark.parametrize("consumer", ["heads", "dropout", "shuffle"])
@pytest.mark.xfail(strict=True, reason="K-656")
def test_numbers_of_the_weights_are_used_once(monkeypatch, consumer):
    trainer = _trainer(dropout=consumer == "dropout", heads=consumer == "heads")
    backend.set_seed(11)
    streams = _Streams(monkeypatch)
    # Without heads and Dropout, the second shuffle follows the preview state.
    trainer.train(_loader(), epochs=2, train_amp=False)
    assert len(streams.weights) == (5 if consumer == "heads" else 3)
    # One shuffle for the preview, one per epoch, and one mask for each of the 6 batches.
    assert len(streams.others) == (9 if consumer == "dropout" else 3)
    for i, numbers in enumerate(streams.weights):
        for later in streams.weights[i + 1:] + streams.others:
            assert numbers.isdisjoint(later)


@pytest.mark.parametrize("dropout", [False, True])
def test_seed_determines_the_weights(dropout):
    def run(seed):
        backend.set_seed(seed)
        trainer = _trainer(dropout=dropout)
        trainer.train(_loader(), train_amp=False)
        return _weights(trainer)

    first, second, other = run(11), run(11), run(12)
    for a, b, c in zip(first, second, other, strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.any(a == c)


def test_next_model_gets_new_weights():
    backend.set_seed(11)
    first, second = _trainer(), _trainer()
    for trainer in (first, second):
        trainer.train(_loader(), train_amp=False)
    for a, b in zip(_weights(first), _weights(second), strict=True):
        assert not np.any(a == b)


def test_preview_uses_the_first_training_batch():
    trainer = _trainer(heads=False)
    batches = []
    forward = trainer.model.forward

    def record(x, **kwargs):
        batches.append(backend.to_device(x.data, "cpu").copy())
        return forward(x, **kwargs)

    trainer.model.forward = record
    backend.set_seed(11)
    trainer.train(_loader(), train_amp=False)
    assert len(batches) == 4  # The preview and three training batches.
    np.testing.assert_array_equal(batches[0], batches[1])
    assert not np.array_equal(batches[1], _loader(False).dataset.X[:4])
