"""DCGAN spatial pyramid and the shared zoo contract."""

from functools import partial

import numpy as np
import pytest

from lunarlearn.nn.gans import Discriminator, Generator
from lunarlearn.nn.layers import BatchNorm, Conv2D, Conv2DTranspose
from tests.train.models import zoo_checks as zoo


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.xfail(strict=True, reason="K-896")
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
@pytest.mark.xfail(strict=True, reason="K-896")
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
        marks=pytest.mark.xfail(strict=True, reason="K-896"),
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
        pytest.param(
            partial(Generator, channels=0),
            marks=pytest.mark.xfail(strict=True, reason="K-896"),
        ),
        partial(Generator, base=0),
        partial(Discriminator, base=0),
    ],
)
def test_bad_width(lunar, build):
    with pytest.raises(ValueError):
        build()
