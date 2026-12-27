"""DCGAN spatial pyramid and the shared zoo contract."""

from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.nn.gans import Discriminator, Generator
from lunarlearn.nn.layers import BatchNorm, Conv2D, Conv2DTranspose
from tests.helpers import assert_close_torch, to_torch
from tests.train.models import zoo_checks as zoo


@pytest.mark.parametrize("default", [False, True])
def test_generator_pyramid(lunar, default):
    model = Generator() if default else Generator(channels=1, base=2)
    base, channels = (64, 3) if default else (2, 1)
    y = zoo.predict(model, zoo.image(2, 100))
    assert y.shape == (2, channels, 64, 64)
    assert np.all(np.abs(y.data) < 1)
    convs = [m for m in model.modules() if isinstance(m, Conv2DTranspose)]
    assert [m.output_shape for m in convs] == [
        (4 * base, 8, 8),
        (2 * base, 16, 16),
        (base, 32, 32),
        (channels, 64, 64),
    ]
    assert all(m.b is None for m in convs[:-1])


@pytest.mark.parametrize("default", [False, True])
def test_discriminator_pyramid(lunar, default):
    model = Discriminator() if default else Discriminator(base=2)
    base = 64 if default else 2
    assert zoo.predict(model, zoo.image(2, 3, 64, 64)).shape == (2, 1)
    layers = list(model.net)
    assert [m.output_shape for m in layers if isinstance(m, Conv2D)] == [
        (base * 2**i, 32 >> i, 32 >> i) for i in range(4)
    ]
    for i, layer in enumerate(layers):
        if isinstance(layer, Conv2D) and isinstance(layers[i + 1], BatchNorm):
            assert layer.b is None


_MODELS = [
    pytest.param(
        partial(Generator, channels=1, base=2),
        (6, 8),
        (1, 64, 64),
        id="generator",
    ),
    pytest.param(
        partial(Discriminator, base=2), (16, 1, 64, 64), 1, id="discriminator"
    ),
]


@pytest.mark.parametrize("build,shape,output", _MODELS)
def test_training_and_restore(lunar, build, shape, output):
    zoo.check_training(build, shape, output)
    zoo.check_restore(build, shape)


@pytest.mark.gpu
@pytest.mark.parametrize("build,shape,output", _MODELS)
def test_devices(lunar, gpu, build, shape, output):
    zoo.check_devices(build, shape)


@pytest.mark.parametrize(
    "build",
    [
        partial(Generator, channels=0),
        partial(Generator, base=0),
        partial(Discriminator, base=0),
    ],
)
def test_bad_width(lunar, build):
    with pytest.raises(ValueError):
        build()


def _torch_generator(base, channels):
    def up(inputs, outputs):
        conv = nn.ConvTranspose2d(inputs, outputs, 4, 2, 1, bias=False)
        return conv, nn.BatchNorm2d(outputs), nn.ReLU()

    return nn.Sequential(
        nn.Linear(5, 8 * base * 16, bias=False),
        nn.BatchNorm1d(8 * base * 16),
        nn.ReLU(),
        nn.Unflatten(1, (8 * base, 4, 4)),
        *up(8 * base, 4 * base),
        *up(4 * base, 2 * base),
        *up(2 * base, base),
        nn.ConvTranspose2d(base, channels, 4, 2, 1),
        nn.Tanh(),
    )


def _torch_discriminator(base, channels):
    def down(inputs, outputs):
        conv = nn.Conv2d(inputs, outputs, 4, 2, 1, bias=False)
        return conv, nn.BatchNorm2d(outputs), nn.LeakyReLU(0.2)

    return nn.Sequential(
        nn.Conv2d(channels, base, 4, 2, 1),
        nn.LeakyReLU(0.2),
        *down(base, 2 * base),
        *down(2 * base, 4 * base),
        *down(4 * base, 8 * base),
        nn.Flatten(),
        nn.Linear(8 * base * 16, 1),
    )


@pytest.mark.parametrize(
    "build,reference,shape",
    [
        (partial(Generator, base=2), _torch_generator, (4, 5)),
        (partial(Discriminator, base=2), _torch_discriminator, (4, 3, 64, 64)),
    ],
    ids=["generator", "discriminator"],
)
def test_layers_against_torch(lunar, build, reference, shape):
    model, ref, x = build(), reference(2, 3).double(), zoo.image(*shape)
    zoo.predict(model, x)
    pairs = list(zip(model.parameters(), ref.parameters(), strict=True))
    with torch.no_grad():
        for p, q in pairs:
            q.copy_(to_torch(p).reshape(q.shape))
    y, z = zoo.backward(model, x), ref(to_torch(x))
    # The same upstream gradient as in zoo.backward.
    z.backward(torch.from_numpy(np.random.default_rng(0).standard_normal(y.shape)))
    assert_close_torch(y, z, rtol=1e-10, atol=1e-10)
    for p, q in pairs:
        assert_close_torch(p.grad, q.grad.reshape(p.shape), rtol=1e-9, atol=1e-10)
    # Evaluation uses the running statistics of this one training batch.
    assert_close_torch(
        zoo.predict(model, x), ref.eval()(to_torch(x)), rtol=1e-10, atol=1e-10
    )
