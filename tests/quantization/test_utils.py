import numpy as np
import pytest
import torch

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.quantization import dequantize_4bit, quantize_4bit, utils

from .helpers import _VALUES, nf4_reference


@pytest.mark.parametrize("scale,zero_point", [(0.25, 13.75), (2.0, 128.25)])
@pytest.mark.xfail(strict=True, reason="K-1042")
def test_affine_8bit_values_and_ste(device, scale, zero_point):
    # Round before adding the integer offset. Include both sides of each STE boundary.
    z = round(zero_point)
    units = np.array([[-z - 0.75, -z - 0.25, -z, -1.5, 0.5],
                      [1.5, 2.5, 255 - z, 255.25 - z, 255.75 - z]])
    values = units * scale
    upstream = np.arange(1, 11).reshape(values.shape) * (-0.5)
    codes = np.rint(units) + z
    expected = (np.clip(codes, 0, 255) - z) * scale
    ref = torch.tensor(values, requires_grad=True)
    result = torch.fake_quantize_per_tensor_affine(ref, scale, z, 0, 255)
    result.backward(torch.tensor(upstream))
    np.testing.assert_array_equal(result.detach().numpy(), expected)
    np.testing.assert_array_equal(ref.grad.numpy(), upstream * ((codes >= 0) & (codes <= 255)))

    x = Tensor(values, requires_grad=True)
    y = utils.fake_quantize_8bit(x, scale=scale, zero_point=zero_point)
    assert y.device == device
    np.testing.assert_array_equal(y.numpy(), expected)
    y.backward(backend.xp.asarray(upstream))
    np.testing.assert_array_equal(backend.to_device(x.grad, "cpu"), ref.grad.numpy())


@pytest.mark.parametrize("indices,packed", [
    ([0, 15, 10, 3], [15, 163]),
    pytest.param([15, 2, 7], [242, 112], marks=pytest.mark.xfail(strict=True, reason="K-1043")),
])
def test_pack_nibbles(device, indices, packed):
    data = utils.pack_4bit(backend.xp.asarray(indices, dtype=np.int8))
    np.testing.assert_array_equal(backend.to_device(data, "cpu"), packed)
    assert data.dtype == np.uint8


def test_unpack_truncates_padding(device):
    data = utils.unpack_4bit(backend.xp.array([0xF2, 0x70], dtype=np.uint8), 3)
    assert data.dtype == np.int8
    np.testing.assert_array_equal(backend.to_device(data, "cpu"), [15, 2, 7])


_fp8_devices = pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.xfail(strict=True, reason="K-1046")]),
], indirect=True)


@_fp8_devices
def test_fp8_encoding(device):
    x = Tensor([0., 0.5, -1., 1.0625, 1.1875, 1.99, 448., -512., np.inf, np.nan])
    q = utils.quantize_fp8(x)
    np.testing.assert_array_equal(q.numpy(), [0, 48, 184, 56, 58, 64, 126, 254, 127, 127])


@pytest.mark.xfail(strict=True, reason="K-1044")
def test_fp8_storage(lunar):
    assert utils.quantize_fp8(Tensor([1.])).dtype == np.uint8


@pytest.mark.xfail(strict=True, reason="K-1045")
def test_fp8_subnormal_rounding(lunar):
    # E4M3FN subnormals are multiples of 2**-9, with ties to even.
    q = utils.quantize_fp8(Tensor(np.array([0.75, 1.5, 3., 6.]) * 2**-9))
    np.testing.assert_array_equal(q.numpy(), [1, 2, 3, 6])


@_fp8_devices
def test_fp8_decoding(device):
    q = Tensor([0, 1, 7, 8, 56, 184, 126, 127, 255], dtype=np.uint8)
    expected = [0, 2**-9, 7 * 2**-9, 2**-6, 1, -1, 448, np.nan, np.nan]
    np.testing.assert_array_equal(utils.dequantize_fp8(q).numpy(), expected)


@pytest.mark.xfail(strict=True, reason="K-198")
def test_quantize_4bit(device):
    packed, scales, shape = quantize_4bit(Tensor(_VALUES, requires_grad=True), block_size=2)
    assert shape == _VALUES.shape
    assert packed.device == scales.device == device
    np.testing.assert_array_equal(packed.numpy(), nf4_reference(_VALUES, 2)[0])
    np.testing.assert_array_equal(scales.numpy(), [64, 56, 42, 0, 48])
    assert packed.dtype == scales.dtype == np.uint8


@_fp8_devices
def test_dequantize_4bit(device):
    packed = Tensor([0x0F, 0x98], dtype=np.uint8)
    scales = Tensor([64, 48], dtype=np.uint8)
    y = dequantize_4bit(packed, scales, block_size=2, original_shape=(2, 2))
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), [[-2, 2], [.127341 / 2, .042095 / 2]], rtol=1e-6)


def test_shape_required(lunar):
    with pytest.raises(ValueError, match="original_shape"):
        dequantize_4bit(Tensor([0]), Tensor([0]))


@pytest.mark.xfail(strict=True, reason="K-198")
def test_fake_quantize_4bit(device):
    x = Tensor(_VALUES, requires_grad=True)
    y = utils.fake_quantize_4bit(x, block_size=2)
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), nf4_reference(_VALUES, 2)[1], rtol=1e-6)


@pytest.mark.xfail(strict=True, reason="K-475")
def test_4bit_ste_accumulates(device):
    x = Tensor(_VALUES, requires_grad=True)
    upstream = np.arange(-4., 5.).reshape(x.shape)
    y = utils.fake_quantize_4bit(x)
    (y * Tensor(upstream) + x * 2).sum().backward()
    np.testing.assert_array_equal(backend.to_device(x.grad, "cpu"), upstream + 2)


def test_fake_quantize_4bit_bypass(device):
    frozen = Tensor(_VALUES)
    assert utils.fake_quantize_4bit(frozen) is frozen
    x = Tensor(_VALUES, requires_grad=True)
    with backend.no_grad():
        assert utils.fake_quantize_4bit(x) is x
