"""Segmentation logits, skip connections and gradients against independent torch graphs."""

from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.synthetic import make_shapes_segmentation
from lunarlearn.nn.layers import BatchNorm2D, Conv2D
from lunarlearn.nn.loss import BinaryCrossEntropyWithLogits, CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam, SGD
from lunarlearn.train import Trainer
from lunarlearn.train.metrics import IoU, Metric
from lunarlearn.train.models.segmentation import DeepLabV3, DeepLabV3Plus, UNet
from tests.core.ops_checks import ops_backend as ops_backend
from tests.helpers import assert_close_torch, to_torch
from tests.train.models.zoo_checks import check_devices, check_restore, check_training, image, predict

pytestmark = pytest.mark.xfail(strict=True, reason="K-901")
MODES = ("bilinear", "transpose")
SMALL = [
    pytest.param(partial(UNet, filters=4, depth=2, mode=mode), (3, 1, 8, 12), id=mode)
    for mode in MODES
] + [
    pytest.param(partial(DeepLabV3Plus, filters=4, depth=3, atrous_rates=(1, 2)), (4, 3, 29, 39), id="plus"),
]


@pytest.mark.parametrize("build,shape", SMALL)
def test_training_and_restore(ops_backend, build, shape):
    if ops_backend.get_device() == "gpu":
        ops_backend.set_dtype("float32")
    factory = partial(build, num_classes=3)
    check_training(factory, shape, (3, *shape[2:]))
    check_restore(factory, shape)


@pytest.mark.gpu
@pytest.mark.parametrize("build,shape", SMALL)
def test_cpu_and_gpu(lunar, gpu, build, shape):
    check_devices(partial(build, num_classes=3), shape)


@pytest.mark.slow
@pytest.mark.parametrize("build,classes", [(UNet, 2), (partial(UNet, mode="bilinear"), 2), (DeepLabV3Plus, 21)])
def test_default_arguments(lunar, build, classes):
    backend.set_dtype("float32")
    model = build()
    assert predict(model, image(1, 3, 16, 16)).shape == (1, classes, 16, 16)
    assert [block.doubleconv.conv1.filters for block in model.encoder] == [64, 128, 256, 512]
    if isinstance(model, DeepLabV3Plus):
        assert [branch.conv.dilation for branch in model.aspp.branches] == [(1, 1), (6, 6), (12, 12), (18, 18)]
        assert model.low_level_conv.filters == 48
        assert model.aspp.project_conv.filters == model.decoder_conv1.filters == model.decoder_conv2.filters == 256
    else:
        assert (model.decoder[0].convtrans is not None) == (build is UNet)


@pytest.mark.parametrize("cls,kwargs,match", [
    (UNet, dict(num_classes=0), "num_classes"),
    (UNet, dict(filters=True), "filters"),
    (UNet, dict(depth=0), "depth"),
    (UNet, dict(depth=1.5), "depth"),
    (UNet, dict(mode="nearest"), "mode"),
    (UNet, dict(final_activation="missing"), "activation"),
    (DeepLabV3Plus, dict(num_classes=-1), "num_classes"),
    (DeepLabV3Plus, dict(filters=0), "filters"),
    (DeepLabV3Plus, dict(depth=1), "depth"),
    (DeepLabV3Plus, dict(atrous_rates=()), "atrous_rates"),
    (DeepLabV3Plus, dict(atrous_rates=(2, 0)), "atrous_rates"),
    (DeepLabV3Plus, dict(atrous_rates=2), "atrous_rates"),
    (DeepLabV3Plus, dict(low_level_filters=False), "low_level_filters"),
])
def test_invalid_arguments(lunar, cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)


@pytest.mark.parametrize("build,shape", SMALL)
@pytest.mark.parametrize("classes,activation", [(1, "sigmoid"), (3, "softmax")])
def test_final_activation(lunar, build, shape, classes, activation):
    x = image(*shape)
    model = build(num_classes=classes)
    logits = predict(model, x)
    assert logits.shape == (shape[0], classes, *shape[2:])
    # Set known offsets to distinguish raw binary logits even with a dead ReLU.
    model.final_conv.b.data[0] = -2
    logits = predict(model, x)
    assert (logits.data[:, 0] < 0).any()
    activated = build(num_classes=classes, final_activation=activation)
    # A full checkpoint would also restore the original activation.
    predict(activated, x)
    for (name, p), (other, q) in zip(model.named_parameters(), activated.named_parameters(), strict=True):
        assert name == other
        q.data[...] = p.data
    ref = to_torch(logits)
    if classes == 1:
        target = Tensor((x.data[:, :1] > 0).astype(np.float64))
        assert_close_torch(BinaryCrossEntropyWithLogits()(logits, target),
                           F.binary_cross_entropy_with_logits(ref, to_torch(target)))
        expected = ref.sigmoid()
    else:
        expected = ref.softmax(dim=1)
    assert_close_torch(predict(activated, x), expected)


# ------------------------------------------------------------------
# U-Net (Ronneberger et al., 2015) with same padding and normalization
# ------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_unet_levels_and_count(lunar, mode):
    model = UNet(num_classes=5, filters=3, depth=3, mode=mode)
    x = image(2, 1, 16, 24)
    assert predict(model, x).shape == (2, 5, 16, 24)
    skips = []
    levels = [(3, 16, 24), (6, 8, 12), (12, 4, 6)]
    for block, (c, h, w) in zip(model.encoder, levels, strict=True):
        x, skip = block(x)
        assert skip.shape == (2, c, h, w)
        assert x.shape == (2, c, h // 2, w // 2)
        skips.append(skip)
    x = model.bottleneck(x)
    assert x.shape == (2, 24, 2, 3)
    for block, skip in zip(model.decoder, reversed(skips), strict=True):
        x = block(x, skip)
        assert x.shape == skip.shape

    # Two bias-free kernels and two scale/shift pairs. The classifier has a bias.
    def double(a, b):
        return 9 * (a + b) * b + 4 * b

    count = double(1, 3) + double(3, 6) + double(6, 12) + double(12, 24)
    for c in (12, 6, 3):
        count += (9 * 2 * c * c + 2 * c if mode == "bilinear" else 4 * 2 * c * c + c)
        count += double(2 * c, c)
    assert model.count_parameters() == count + (3 + 1) * 5


@pytest.mark.parametrize("height,width,neighbors", [(13, 23, (8, 16, 24)), (16, 17, (16, 24)), (3, 8, (8,))])
def test_unet_nearest_sizes(lunar, height, width, neighbors):
    model = UNet(filters=2, depth=3)
    with pytest.raises(ValueError) as error:
        model(image(1, 1, height, width))
    for value in (height, width, *neighbors):
        assert str(value) in str(error.value)


# ------------------------------------------------------------------
# Functional torch references. Keep the group axis in the leaf weights
# to compare every gradient directly, including transposed kernels.
# ------------------------------------------------------------------

class _Reference:
    def __init__(self, model):
        self.params = {id(p): to_torch(p, requires_grad=True) for _, p in model.named_parameters()}

    def conv(self, x, layer, padding=0, dilation=1):
        bias = None if layer.b is None else self.params[id(layer.b)].flatten()
        return F.conv2d(x, self.params[id(layer.W)][0], bias, padding=padding, dilation=dilation)

    def norm_relu(self, x, norm):
        scale, bias = (self.params[id(p)].flatten() for p in (norm.W, norm.b))
        return F.batch_norm(x, None, None, scale, bias, training=True).relu()

    def double(self, x, block):
        x = self.norm_relu(self.conv(x, block.conv1, 1), block.norm1)
        return self.norm_relu(self.conv(x, block.conv2, 1), block.norm2)

    def encoder(self, x, model):
        skips = []
        for block in model.encoder:
            skip = self.double(x, block.doubleconv)
            skips.append(skip)
            x = F.max_pool2d(skip, 2)
        return self.double(x, model.bottleneck), skips

    def check(self, model, x, y, tx, ty):
        assert_close_torch(y, ty)
        upstream = np.random.default_rng(42).standard_normal(y.shape)
        y.backward(upstream)
        ty.backward(torch.from_numpy(upstream))
        assert_close_torch(x.grad, tx.grad)
        for name, p in model.named_parameters():
            q = self.params[id(p)]
            assert p.grad is not None and q.grad is not None, name
            assert_close_torch(p.grad, q.grad)


@pytest.mark.parametrize("mode", MODES)
def test_unet_against_torch(lunar, mode):
    model = UNet(3, filters=4, depth=2, mode=mode)
    x = Tensor(np.random.randn(2, 3, 8, 12), requires_grad=True)
    y = model(x)
    ref = _Reference(model)
    tx = to_torch(x, requires_grad=True)
    z, skips = ref.encoder(tx, model)
    for block, skip in zip(model.decoder, reversed(skips), strict=True):
        if mode == "bilinear":
            z = F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=True)
            z = ref.norm_relu(ref.conv(z, block.bilinear[0], 1), block.bilinear[1])
        else:
            layer = block.convtrans
            z = F.conv_transpose2d(z, ref.params[id(layer.W)][0], ref.params[id(layer.b)].flatten(), stride=2)
        z = ref.double(torch.cat([z, skip], dim=1), block.doubleconv)
    ref.check(model, x, y, tx, ref.conv(z, model.final_conv))


# ------------------------------------------------------------------
# DeepLabV3+ (Chen et al., 2018)
# ------------------------------------------------------------------

def test_deeplab_against_torch(lunar):
    model = DeepLabV3Plus(3, filters=4, depth=3, atrous_rates=(1, 2))
    x = Tensor(np.random.randn(3, 3, 29, 39), requires_grad=True)
    y = model(x)
    assert y.shape == (3, 3, 29, 39)
    assert model.low_level_conv.output_shape == (3, 7, 9)
    assert model.decoder_conv1.output_shape == model.decoder_conv2.output_shape == (16, 7, 9)
    for m in model.modules():
        if isinstance(m, Conv2D):
            assert (m.b is not None) == (m is model.final_conv)

    ref = _Reference(model)
    tx = to_torch(x, requires_grad=True)
    z, skips = ref.encoder(tx, model)
    assert z.shape[2:] == (3, 4)
    aspp = model.aspp
    branches = []
    for branch, (pad, rate) in zip(aspp.branches, [(0, 1), (1, 1), (2, 2)], strict=True):
        branches.append(ref.norm_relu(ref.conv(z, branch.conv, pad, rate), branch.norm))
    pooled = F.adaptive_avg_pool2d(z, 1)
    pooled = ref.norm_relu(ref.conv(pooled, aspp.image_pool.conv), aspp.image_pool.norm)
    branches.append(pooled.expand_as(branches[0]))
    z = ref.norm_relu(ref.conv(torch.cat(branches, 1), aspp.project_conv), aspp.project_norm)
    z = F.interpolate(z, size=(7, 9), mode="bilinear", align_corners=True)
    low = ref.norm_relu(ref.conv(skips[2], model.low_level_conv), model.low_level_norm)
    z = ref.norm_relu(ref.conv(torch.cat([z, low], 1), model.decoder_conv1, 1), model.decoder_norm1)
    z = ref.norm_relu(ref.conv(z, model.decoder_conv2, 1), model.decoder_norm2)
    logits = ref.conv(z, model.final_conv)
    ref.check(model, x, y, tx, F.interpolate(logits, size=(29, 39), mode="bilinear", align_corners=True))


@pytest.mark.parametrize("cls", [DeepLabV3, DeepLabV3Plus])
def test_deeplab_custom_layers_and_sizes(lunar, cls):
    class CustomNorm(BatchNorm2D):
        pass

    kwargs = dict(low_level_filters=5) if cls is DeepLabV3Plus else {}
    model = cls(3, filters=4, depth=2, atrous_rates=(2,), norm_layer=CustomNorm, activation="tanh", **kwargs)
    for h, w in [(8, 12), (11, 14), (4, 7)]:
        assert predict(model, image(1, 1, h, w)).shape == (1, 3, h, w)
        if cls is DeepLabV3Plus:
            assert model.low_level_conv.output_shape == (5, h // 4, w // 4)
    assert all(isinstance(m, CustomNorm) for m in model.modules() if isinstance(m, BatchNorm2D))
    branch = model.aspp.branches[0]
    x = image(2, 16, 3, 4)
    assert_close_torch(branch(x), to_torch(branch.norm(branch.conv(x))).tanh())


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

def _samples(count, seed):
    samples = make_shapes_segmentation(count, image_size=16, max_objects=1, shape_scale=(0.45, 0.55),
                                       rotation=False, background="none", random_state=seed)
    return np.stack([s["image"] for s in samples]), np.stack([s["mask"] for s in samples])


def _mean_iou(pred, target):
    return np.mean([((pred == i) & (target == i)).sum() / ((pred == i) | (target == i)).sum()
                    for i in range(4)])


@pytest.mark.slow
def test_unet_learns_shapes(lunar):
    # 300 steps on CPU with seeds 997, 42 and 61 gave mean IoU 0.952, 1.000 and 1.000.
    backend.set_dtype("float32")
    seed = 997
    np.random.seed(seed)
    x, y = _samples(512, seed)
    val, target = _samples(96, seed + 100)
    model = UNet(4, filters=8, depth=2, mode="bilinear")
    optim = Adam(learning_rate=0.005)
    criterion = CrossEntropy(axis=1)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(300):
        idx = rng.integers(len(x), size=8)
        model.zero_grad()
        loss = criterion(model(Tensor(x[idx])), Tensor(y[idx], dtype=np.int64))
        loss.backward()
        optim.step(model.parameters(with_layer=True))
    pred = predict(model, Tensor(val)).data.argmax(1)
    assert _mean_iou(pred, target) >= 0.80


def test_trainer_ignores_void_pixels(lunar):
    x, y = _samples(16, 34)
    y[::2, :6, :] = 255
    batches = [(Tensor(x[i:i+4]), Tensor(y[i:i+4], dtype=np.uint8)) for i in range(0, 16, 4)]
    model = UNet(4, filters=4, depth=1)
    before = predict(model, Tensor(x)).data
    trainer = Trainer(model, SGD(0.05), CrossEntropy(axis=1, ignore_index=255, eps=0),
                      metrics={"iou": Metric(IoU(), average="macro")})
    trainer.train(batches, batches, train_amp=False, eval_amp=False)
    logits = predict(model, Tensor(x)).data
    assert not np.array_equal(before, logits)
    record = trainer.history.records[0]
    assert np.isfinite(record["loss"]) and 0 <= record["iou"] <= 1
    valid = y != 255
    expected = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y), ignore_index=255)
    assert record["val_loss"] == pytest.approx(expected.item())
    assert record["val_iou"] == pytest.approx(_mean_iou(logits.argmax(1)[valid], y[valid]))
