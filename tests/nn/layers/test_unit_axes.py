"""Output units follow the layer's stored weight layout (D-110)."""

import numpy as np
import pytest

from lunarlearn.nn.layers.conv_nd import Conv1D, Conv2D, Conv3D
from lunarlearn.nn.layers.conv_transpose_nd import Conv1DTranspose, Conv2DTranspose, Conv3DTranspose
from lunarlearn.nn.layers.dense import Dense
from lunarlearn.nn.layers.grucell import GRUCell
from lunarlearn.nn.layers.lstmcell import LSTMCell
from lunarlearn.nn.layers.rnncell import RNNCell
from lunarlearn.nn.transformer.multihead_attention import MultiHeadAttention


_LAYOUTS = [
    pytest.param(Dense, (3,), {}, (4,), (0,), id="dense"),
    pytest.param(Dense, (3,), {"transpose_weight": True}, (4,), (1,), id="dense-transposed"),
    pytest.param(MultiHeadAttention, (4, 2), {"n_kv_heads": 1}, (3, 4), (1,), id="attention"),
    *(pytest.param(cell, (3,), {}, (4,), (1,), id=cell.__name__) for cell in (RNNCell, GRUCell, LSTMCell)),
    *(
        pytest.param(conv, (6, 2), {"groups": groups}, (4,) + (5,) * dim, axes,
                     id=f"{conv.__name__}-groups{groups}")
        for family, axes in (
            ((Conv1D, Conv2D, Conv3D), (0, 1)),
            ((Conv1DTranspose, Conv2DTranspose, Conv3DTranspose), (0, 2)),
        )
        for dim, conv in enumerate(family, start=1)
        for groups in (1, 2)
    ),
]


def _check_layout(layer, axes):
    params = dict(layer.named_parameters())
    assert params
    for name, param in params.items():
        # Recurrent biases can be row vectors, even though they are not matrices of weights.
        assert param.unit_axes == (axes if name.startswith(("W", "U")) else None), name


@pytest.mark.parametrize("factory,args,kwargs,shape,axes", _LAYOUTS)
@pytest.mark.xfail(strict=True, reason="K-539")
def test_unit_axes_lazy_restore(lunar, factory, args, kwargs, shape, axes):
    layer = factory(*args, **kwargs)
    layer.initialize(shape)
    _check_layout(layer, axes)
    restored = factory(*args, **kwargs)
    restored.load_state_dict(layer.state_dict())
    restored.initialize(shape)
    _check_layout(restored, axes)
    for original, loaded in zip(layer.parameters(), restored.parameters(), strict=True):
        np.testing.assert_array_equal(original.data, loaded.data)


@pytest.mark.gpu
@pytest.mark.parametrize("factory,args,kwargs,shape,axes", _LAYOUTS)
@pytest.mark.xfail(strict=True, reason="K-539")
def test_unit_axes_device_round_trip(lunar, gpu, factory, args, kwargs, shape, axes):
    layer = factory(*args, **kwargs)
    layer.initialize(shape)
    for device, array_type in (("gpu", gpu.ndarray), ("cpu", np.ndarray)):
        layer.to(device)
        _check_layout(layer, axes)
        assert all(isinstance(p.data, array_type) for p in layer.parameters())


@pytest.mark.xfail(strict=True, reason="K-539")
def test_unit_axes_vector(lunar):
    assert lunar.Parameter([1., 2.]).unit_axes is None
