"""MatrixFactorization and BiasedMF against a loop over single ratings in NumPy float64.

A fit with n_epochs=0 returns the random start: the factors are drawn before the first epoch, so
the same seed gives the same start for any number of epochs. The loop continues from this start.
"""

from itertools import permutations

import numpy as np
import pytest

from tests.helpers import _as_numpy
from tests.ml.contract_checks import assert_rejects
from tests.ml.tree.tree_checks import tensor

NAMES = ("MatrixFactorization", "BiasedMF")
DEVICES = ("cpu", pytest.param("gpu", marks=pytest.mark.gpu))
_CONTAINERS = {"tensor": tensor, "numpy": np.array, "list": np.ndarray.tolist}


# ======================================================
# Models
# ======================================================
def _use(lunar, device):
    """Select the device in float32. Tests of float64 values run without this call."""
    lunar.set_dtype("float32")
    if device == "gpu":
        lunar.use_gpu(warmup=False)


def _build(name, reg=0.0, reg_bias=0.0, **kwargs):
    from lunarlearn.ml import recommender

    if name == "BiasedMF":
        kwargs.update(reg_factors=reg, reg_bias=reg_bias)
    else:
        kwargs.update(reg=reg)
    return getattr(recommender, name)(**kwargs)


def _fit(name, X, y, seed=0, **kwargs):
    import lunarlearn.core as core

    core.set_seed(seed)
    return _build(name, **kwargs).fit(tensor(X), tensor(y))


def _state(model):
    """Copy the parameters to NumPy in float64."""
    names = ["user_factors", "item_factors"]
    if type(model).__name__ == "BiasedMF":
        names += ["user_bias", "item_bias"]
    return {name: np.array(_as_numpy(getattr(model, name)), np.float64) for name in names}


def _assert_state(model, expected, **tolerance):
    actual = _state(model)
    assert actual.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_allclose(actual[name], values, err_msg=name, **tolerance)


# ======================================================
# Reference
# ======================================================
def _sgd(state, X, y, orders, batch_size, lr, reg=0.0, reg_bias=0.0):
    """Train a copy of the state. orders holds one order of the ratings for every epoch.

    The loss of one rating r with the error e = r - prediction is

        e^2 / 2 + reg / 2 (|p_u|^2 + |q_i|^2) + reg_bias / 2 (b_u^2 + b_i^2).

    A step moves the parameters by -lr times the sum of its gradients over the batch, all taken at
    the parameters from before the step.
    """
    state = {name: values.copy() for name, values in state.items()}
    biased = "user_bias" in state
    mean = y.mean() if biased else 0.0
    for order in orders:
        for start in range(0, len(order), batch_size):
            old = {name: values.copy() for name, values in state.items()}
            for t in order[start : start + batch_size]:
                user, item = X[t]
                p, q = old["user_factors"][user], old["item_factors"][item]
                error = y[t] - mean - p @ q
                if biased:
                    b_user, b_item = old["user_bias"][user], old["item_bias"][item]
                    error -= b_user + b_item
                    state["user_bias"][user] += lr * (error - reg_bias * b_user)
                    state["item_bias"][item] += lr * (error - reg_bias * b_item)
                state["user_factors"][user] += lr * (error * q - reg * p)
                state["item_factors"][item] += lr * (error * p - reg * q)
    return state


def _ratings(n=23, users=5, items=4):
    """Return X (n, 2) and y. There are more ratings than pairs, so some pairs repeat."""
    rng = np.random.default_rng(2)
    X = np.stack([rng.integers(users, size=n), rng.integers(items, size=n)], axis=1)
    X[0] = users - 1, items - 1
    return X, np.round(rng.uniform(1, 5, size=n), 2)


_SMALL = {"n_factors": 3, "init_std": 0.5, "lr": 0.05}


# ======================================================
# Steps of SGD
# ======================================================
def _check_steps(name, n, epochs, penalty, batch_size, options, n_factors=3, **tolerance):
    X, y = _ratings(n)
    kwargs = {**_SMALL, **penalty, "n_factors": n_factors, "shuffle": False, **options}
    start = _state(_fit(name, X, y, n_epochs=0, **kwargs))
    model = _fit(name, X, y, n_epochs=epochs, **kwargs)
    expected = _sgd(start, X, y, [range(n)] * epochs, batch_size, kwargs["lr"], **penalty)
    _assert_state(model, expected, **tolerance)
    if name == "BiasedMF":
        assert model.global_mean == pytest.approx(y.mean(), rel=1e-6)


_PENALTIES = [
    pytest.param({}, id="no-penalty"),
    pytest.param({"reg": 0.3, "reg_bias": 0.2}, id="penalty"),
]


@pytest.mark.parametrize("penalty", _PENALTIES)
@pytest.mark.parametrize("epochs", [1, 3])
@pytest.mark.parametrize("batch_size", [1, 7, 23, 50])  # 7 leaves 2 ratings, 50 is more than all
@pytest.mark.parametrize("name", NAMES)
def test_steps_match_the_loop(lunar, name, batch_size, epochs, penalty):
    options = {"batch_size": batch_size}
    _check_steps(name, 23, epochs, penalty, batch_size, options, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("name", NAMES)
def test_default_batch_has_64_ratings(lunar, name):
    _check_steps(name, 150, 2, {}, 64, {}, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("name", NAMES)
def test_steps_with_many_factors_match_the_loop(lunar, name):
    # 2560 numbers per batch, because a sum over repeated rows may use another method for large
    # batches. More factors make larger predictions, so the learning rate must be smaller.
    options = {"batch_size": 64, "lr": 0.01}
    _check_steps(name, 150, 2, {}, 64, options, n_factors=40, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("penalty", _PENALTIES)
@pytest.mark.parametrize("batch_size", [1, 7, 23])
@pytest.mark.parametrize("name", NAMES)
def test_steps_on_the_gpu_match_the_loop(lunar, gpu, name, batch_size, penalty):
    # The start is drawn on the GPU, so it differs from the start on the CPU for the same seed.
    _use(lunar, "gpu")
    options = {"batch_size": batch_size}
    _check_steps(name, 23, 3, penalty, batch_size, options, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("name", NAMES)
def test_start_is_random_with_zero_biases(lunar, name):
    X, y = _ratings()
    model = _fit(name, X, y, n_users=300, n_items=200, n_factors=20, init_std=0.3, n_epochs=0)
    state = _state(model)
    assert state["user_factors"].shape == (300, 20)
    assert state["item_factors"].shape == (200, 20)
    for factors in (state["user_factors"], state["item_factors"]):
        # Of 4000 normal numbers, the mean has the error 0.005 and the deviation 0.0034.
        assert abs(factors.mean()) < 0.03
        assert abs(factors.std() - 0.3) < 0.02
    if name == "BiasedMF":
        assert not state["user_bias"].any() and not state["item_bias"].any()


# ======================================================
# Order of the ratings
# ======================================================
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_every_epoch_draws_a_new_order(lunar, name, device):
    if device == "gpu":
        _use(lunar, device)
    # All ratings share the user, so with single ratings every order gives another result.
    X = np.array([[0, 0], [0, 1], [0, 1], [0, 2]])
    y = np.array([1.0, 5.0, 2.0, 4.0])
    kwargs = {**_SMALL, "lr": 0.2, "batch_size": 1}
    drawn = []
    for seed in range(5):
        start = _state(_fit(name, X, y, seed=seed, n_epochs=0, **kwargs))
        model = _fit(name, X, y, seed=seed, n_epochs=2, **kwargs)
        repeated = _fit(name, X, y, seed=seed, n_epochs=2, **kwargs)
        _assert_state(repeated, _state(model), rtol=0)

        actual = _state(model)["user_factors"]
        errors = {}
        for first in permutations(range(4)):
            middle = _sgd(start, X, y, [first], 1, kwargs["lr"])
            for second in permutations(range(4)):
                expected = _sgd(middle, X, y, [second], 1, kwargs["lr"])["user_factors"]
                errors[first, second] = np.abs(actual - expected).max()
        best, other = sorted(errors, key=errors.get)[:2]
        tolerance = 2e-6 if device == "gpu" else 1e-12
        assert errors[best] < tolerance
        assert errors[other] > 5 * tolerance  # only one pair of orders gives this result
        drawn.append(best)

    assert len({first for first, _ in drawn}) > 1
    assert any(first != second for first, second in drawn)


@pytest.mark.parametrize("name", NAMES)
def test_shuffled_epoch_uses_every_rating_once(lunar, name):
    # Every rating has its own user and item, so the order and the batches do not matter.
    y = _ratings()[1]
    X = np.stack([np.arange(23), np.arange(23)[::-1]], axis=1)
    start = _state(_fit(name, X, y, n_epochs=0, **_SMALL))
    model = _fit(name, X, y, n_epochs=3, batch_size=7, **_SMALL)
    expected = _sgd(start, X, y, [range(23)] * 3, 23, _SMALL["lr"])
    _assert_state(model, expected, rtol=1e-11, atol=1e-13)


# ======================================================
# Convergence
# ======================================================
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_low_rank_ratings_are_predicted(lunar, name, device):
    _use(lunar, device)
    # 5000 of 6000 ratings of rank 3 with noise 0.1. A user has about 250 ratings, so one step with
    # all of them has lr * 250 > 2 and diverges already for the bias.
    rng = np.random.default_rng(2)
    ratings = 3 + rng.normal(size=(20, 3)) @ rng.normal(size=(300, 3)).T
    ratings += 0.1 * rng.normal(size=ratings.shape)
    X = np.stack(np.divmod(rng.permutation(6000), 300), axis=1)
    y = ratings[X[:, 0], X[:, 1]]

    model = _fit(name, X[:5000], y[:5000], n_epochs=20)
    for values in _state(model).values():
        assert np.isfinite(values).all()
    predictions = _as_numpy(model.predict(tensor(X[5000:])))
    rmse = np.sqrt(np.mean((predictions - y[5000:]) ** 2))
    baseline = np.sqrt(np.mean((y[:5000].mean() - y[5000:]) ** 2))
    # For eight seeds the loop of the reference reaches 0.08-0.10. The noise alone is 0.06.
    assert rmse < 0.15 * baseline


@pytest.mark.parametrize("name", NAMES)
def test_default_arguments_are_enough_for_1000_ratings(lunar, name):
    # The first factors are close to 0 and so are their gradients, so training starts slowly.
    # For 20 seeds the error relative to the mean is 0.94-1.14 after 10 epochs, no better than the
    # mean itself, and 0.10-0.38 after the default 30.
    _use(lunar, "cpu")
    rng = np.random.default_rng(2)
    ratings = 3 + rng.normal(size=(20, 3)) @ rng.normal(size=(60, 3)).T
    ratings += 0.1 * rng.normal(size=ratings.shape)
    X = np.stack(np.divmod(rng.permutation(1200), 60), axis=1)
    y = ratings[X[:, 0], X[:, 1]]

    model = _fit(name, X[:1000], y[:1000])
    predictions = _as_numpy(model.predict(tensor(X[1000:])))
    rmse = np.sqrt(np.mean((predictions - y[1000:]) ** 2))
    baseline = np.sqrt(np.mean((y[:1000].mean() - y[1000:]) ** 2))
    assert rmse < 0.6 * baseline


# ======================================================
# Arguments and attributes
# ======================================================
@pytest.mark.parametrize("batch_size", [0, -1, 2.5, np.nan])
@pytest.mark.parametrize("name", NAMES)
def test_wrong_batch_size(lunar, name, batch_size):
    X, y = _ratings()
    with pytest.raises(ValueError, match="batch_size"):
        _build(name, batch_size=batch_size).fit(X, y)


@pytest.mark.parametrize("name", NAMES)
def test_inferred_counts_do_not_replace_arguments(lunar, name):
    X, y = _ratings()
    model = _build(name, **_SMALL)
    assert model.n_users_ is None and model.n_items_ is None
    model.fit(X, y)
    assert model.n_users is None and model.n_items is None
    assert (model.n_users_, model.n_items_) == (5, 4)
    assert model.user_factors.shape == (5, 3) and model.item_factors.shape == (4, 3)


@pytest.mark.parametrize("name", NAMES)
def test_users_and_items_without_ratings_keep_their_start(lunar, name):
    X, y = _ratings()
    kwargs = {**_SMALL, "n_users": 8, "n_items": 6, "reg": 0.3, "reg_bias": 0.2}
    start = _state(_fit(name, X, y, n_epochs=0, **kwargs))
    model = _fit(name, X, y, n_epochs=2, **kwargs)
    assert (model.n_users, model.n_items) == (model.n_users_, model.n_items_) == (8, 6)
    for key, values in _state(model).items():
        seen = 5 if key.startswith("user") else 4
        np.testing.assert_array_equal(values[seen:], start[key][seen:])
    assert np.isfinite(_as_numpy(model.predict([[7, 5]]))).all()


@pytest.mark.parametrize(
    "sizes",
    [((5, 4), (9, 7)), ((9, 7), (5, 4)), ((5, 4), (5, 4))],
    ids=["more", "fewer", "equal"],
)
@pytest.mark.parametrize("name", NAMES)
def test_second_fit_starts_again(lunar, name, sizes):
    import lunarlearn.core as core

    first, second = (_ratings(users=users, items=items) for users, items in sizes)
    expected = _fit(name, *second, **_SMALL)
    model = _fit(name, first[0], first[1] + 1, seed=1, **_SMALL)
    core.set_seed(0)
    model.fit(*second)
    _assert_state(model, _state(expected), rtol=0)
    assert (model.n_users_, model.n_items_) == sizes[1]
    if name == "BiasedMF":
        assert model.global_mean == expected.global_mean


@pytest.mark.parametrize(("low", "high"), [(2.5, None), (None, 3.0), (2.5, 3.0)])
@pytest.mark.parametrize("name", NAMES)
def test_predictions_are_clipped(lunar, name, low, high):
    X, y = _ratings()
    kwargs = {**_SMALL, "init_std": 1.5, "lr": 0.01, "n_epochs": 3}  # predictions on both sides of the limits
    free = _as_numpy(_fit(name, X, y, **kwargs).predict(X))
    assert free.min() < 2.5 and free.max() > 3
    clipped = _fit(name, X, y, min_rating=low, max_rating=high, **kwargs)
    np.testing.assert_array_equal(_as_numpy(clipped.predict(X)), np.clip(free, low, high))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_predict_is_the_formula_of_the_model(lunar, name, device):
    _use(lunar, device)
    X, y = _ratings()
    model = _fit(name, X, y, n_epochs=5, **_SMALL)
    state = _state(model)
    expected = state["user_factors"] @ state["item_factors"].T  # (5, 4)
    if name == "BiasedMF":
        expected += model.global_mean + state["user_bias"][:, None] + state["item_bias"]
    users, items = np.divmod(np.arange(20), 4)  # also pairs without a rating
    predictions = model.predict(tensor(np.stack([users, items], axis=1)))
    assert predictions.shape == (20,)
    np.testing.assert_allclose(_as_numpy(predictions), expected.reshape(-1), rtol=1e-5, atol=1e-5)


# ======================================================
# Identifiers
# ======================================================
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("column", [0, 1], ids=["user", "item"])
@pytest.mark.parametrize("wrong", [-1, 1.5, -0.25, 1e19], ids=str)
@pytest.mark.parametrize("name", NAMES)
def test_identifiers_are_not_negative_whole_numbers(lunar, name, wrong, column, device):
    _use(lunar, device)
    X, y = _ratings()
    model = _fit(name, X, y, **_SMALL)
    expected = _as_numpy(model.predict(X))
    X_wrong = X.astype(np.float64 if isinstance(wrong, float) else np.int64)
    X_wrong[3, column] = wrong
    for make in _CONTAINERS.values():
        assert_rejects(_build(name).fit, make(X_wrong), y)
        assert_rejects(_build(name, n_users=5, n_items=4).fit, make(X_wrong), y)
        assert_rejects(model.predict, make(X_wrong))
        assert_rejects(model.score, make(X_wrong), y)
        # A rejected fit does not damage the model.
        assert_rejects(model.fit, make(X_wrong), y)
        np.testing.assert_array_equal(_as_numpy(model.predict(X)), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("column", "count"), [(0, 5), (1, 4)], ids=["user", "item"])
@pytest.mark.parametrize("name", NAMES)
def test_identifiers_are_below_the_counts(lunar, name, column, count, device):
    _use(lunar, device)
    X, y = _ratings()
    model = _build(name, n_users=5, n_items=4, **_SMALL)
    model.fit(X, y)  # the largest identifiers are 4 and 3
    X[3, column] = count
    for call, args in ((model.fit, (X, y)), (model.predict, (X,)), (model.score, (X, y))):
        with pytest.raises(ValueError, match=rf"\b{count}\b"):
            call(*args)


@pytest.mark.parametrize("identifier", [2**24 + 1, 2**53 + 1])
@pytest.mark.parametrize("column", [0, 1], ids=["user", "item"])
@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize("name", NAMES)
def test_large_identifiers_are_not_rounded(lunar, name, container, column, identifier):
    # float32 has no 2**24 + 1 and reads it as 2**24, another user. The message shows which number
    # was compared. A model with so many users would take gigabytes. float64 has no 2**53 + 1.
    lunar.set_dtype("float32")
    X, y = _ratings()
    model = _build(name, n_users=5, n_items=4, **_SMALL).fit(X, y)
    pair = np.zeros((1, 2), dtype=np.int64)
    pair[0, column] = identifier
    pair = _CONTAINERS[container](pair)
    for call, args in ((model.predict, (pair,)), (model.score, (pair, [1.0]))):
        with pytest.raises(ValueError, match=rf"\b{identifier}\b"):
            call(*args)
    with pytest.raises(ValueError, match=rf"\b{identifier}\b"):
        model.fit(pair, [1.0])


@pytest.mark.parametrize("name", NAMES)
def test_vector_of_pairs_is_rejected(lunar, name):
    # The contract has no check for it: in other estimators a vector (n,) is one feature.
    X, y = _ratings()
    assert_rejects(_build(name).fit, tensor(X.reshape(-1)), tensor(y))
    assert_rejects(_build(name).fit, tensor(X[:, 0]), tensor(y))
    model = _fit(name, X, y, **_SMALL)
    for vector in (X.reshape(-1), X[0]):
        assert_rejects(model.predict, tensor(vector))
