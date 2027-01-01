import numpy as np
import pytest
import torch

from lunarlearn.core import Tensor, autograd
from lunarlearn.core.backend import backend
from lunarlearn.quantization import dequantize_4bit, quantize_4bit, utils

from .helpers import _VALUES, nf4_reference


@pytest.mark.parametrize("scale,zero_point", [(0.25, 13.75), (2.0, 128.25)])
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
    pytest.param([15, 2, 7], [242, 112]),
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
    pytest.param("gpu", marks=[pytest.mark.gpu]),
], indirect=True)


@_fp8_devices
def test_fp8_encoding(device):
    x = Tensor([0., 0.5, -1., 1.0625, 1.1875, 1.99, 448., -512., np.inf, np.nan])
    q = utils.quantize_fp8(x)
    np.testing.assert_array_equal(q.numpy(), [0, 48, 184, 56, 58, 64, 126, 254, 127, 127])


def test_fp8_storage(lunar):
    assert utils.quantize_fp8(Tensor([1.])).dtype == np.uint8


def test_fp8_subnormal_rounding(lunar):
    # E4M3FN subnormals are multiples of 2**-9, with ties to even.
    q = utils.quantize_fp8(Tensor(np.array([0.75, 1.5, 3., 6.]) * 2**-9))
    np.testing.assert_array_equal(q.numpy(), [1, 2, 3, 6])


@_fp8_devices
def test_fp8_decoding(device):
    q = Tensor([0, 1, 7, 8, 56, 184, 126, 127, 255], dtype=np.uint8)
    expected = [0, 2**-9, 7 * 2**-9, 2**-6, 1, -1, 448, np.nan, np.nan]
    np.testing.assert_array_equal(utils.dequantize_fp8(q).numpy(), expected)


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


def test_fake_quantize_4bit(device):
    x = Tensor(_VALUES, requires_grad=True)
    y = utils.fake_quantize_4bit(x, block_size=2)
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), nf4_reference(_VALUES, 2)[1], rtol=1e-6)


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


def test_affine_random_float32(device):
    # Stay away from ties, where torch multiplies by a rounded 1/scale.
    rng = np.random.default_rng(3)
    for scale, z in [(0.013, 0), (0.4, 91), (7.3, 255)]:
        units = rng.integers(-z - 40, 296 - z, size=(4, 16)) + rng.uniform(-0.3, 0.3, size=(4, 16))
        values = (units * scale).astype(np.float32)
        upstream = rng.standard_normal(values.shape).astype(np.float32)
        ref = torch.tensor(values, requires_grad=True)
        result = torch.fake_quantize_per_tensor_affine(ref, scale, z, 0, 255)
        result.backward(torch.tensor(upstream))

        x = Tensor(values, dtype="float32", requires_grad=True)
        y = utils.fake_quantize_8bit(x, scale, z)
        y.backward(backend.xp.asarray(upstream))
        assert y.device == device and y.dtype == np.float32
        np.testing.assert_allclose(y.numpy(), result.detach().numpy(), rtol=1e-6)
        np.testing.assert_array_equal(backend.to_device(x.grad, "cpu"), ref.grad.numpy())


@pytest.mark.parametrize("bits", [4, 8])
def test_second_order_ste(device, bits):
    x = Tensor(_VALUES, requires_grad=True)
    if bits == 4:
        y = utils.fake_quantize_4bit(x, block_size=2)
        q, mask = nf4_reference(_VALUES, 2)[1], np.ones_like(_VALUES)
    else:
        # Codes are round(x/0.01) + 100, so -2 and 1.6 or more would be clipped.
        y = utils.fake_quantize_8bit(x, scale=0.01, zero_point=100)
        codes = np.rint(_VALUES / 0.01) + 100
        q, mask = (np.clip(codes, 0, 255) - 100) * 0.01, (codes >= 0) & (codes <= 255)
        assert not mask.all()
    # L = sum(y**3) gives g = 3 y**2 m, and d sum(g**2)/dx = 2 g * 6 y m = 36 y**3 m.
    first, = autograd.grad((y * y * y).sum(), [x], create_graph=True)
    second, = autograd.grad((first * first).sum(), [x])
    np.testing.assert_allclose(first.numpy(), 3 * q**2 * mask, rtol=1e-6)
    np.testing.assert_allclose(second.numpy(), 36 * q**3 * mask, rtol=1e-6)


@pytest.mark.parametrize("scale,zero_point,message", [
    (0., 0, "scale"), (-1., 0, "scale"), (np.inf, 0, "scale"), (np.nan, 0, "scale"),
    (1., -1, "zero_point"), (1., 256, "zero_point"), (1., np.nan, "zero_point"),
])
def test_affine_rejects_invalid_arguments(lunar, scale, zero_point, message):
    with pytest.raises(ValueError, match=message):
        utils.fake_quantize_8bit(Tensor([1.]), scale, zero_point)


@pytest.mark.parametrize("block_size", [0, -2, 2.5])
def test_rejects_invalid_block_size(lunar, block_size):
    with pytest.raises(ValueError, match="block_size"):
        quantize_4bit(Tensor([1.]), block_size)
    with pytest.raises(ValueError, match="block_size"):
        dequantize_4bit(Tensor([0], dtype=np.uint8), Tensor([0], dtype=np.uint8), block_size, (1,))
