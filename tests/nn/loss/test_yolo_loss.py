"""The YOLO loss sums per-scale means, with objectness on every cell."""
import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from lunarlearn.amp import amp
from lunarlearn.amp.loss_scaler import DynamicLossScaler
from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.data.dataloader import DataLoader
from lunarlearn.nn.layers import Conv2D
from lunarlearn.nn.loss import YOLOLoss
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.models.detection.utils import build_targets_per_scale
from tests.helpers import assert_close_torch, check_grad


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("empty", [False, True])
def test_multiscale_components(lunar, device, empty):
    if device == "gpu":
        backend.use_gpu(warmup=False)
    loss = YOLOLoss([[(2, 2), (4, 2)], [(4, 4)]], [4, 8], 2, (8, 8),
                    lambda_box=2, lambda_obj=.4, lambda_cls=3)
    targets = [np.zeros((1, 2, 2, 2, 7)), np.zeros((1, 1, 1, 1, 7))]
    if not empty:
        targets[0][0, 0, 0, 0] = [1, 1, 1, 2, 2, 1, 0]
        targets[0][0, 1, 1, 0] = [1, 0, 5, 3, 7, 0, 1]
        targets[1][0, 0, 0, 0] = [1, 2, 2, 6, 4, 1, 0]
    # At zero offsets the predicted areas are 4, 8 and 16. Each contains its target.
    box = 0 if empty else (1 - (1/(4+1e-7) + 6/(8+1e-7))/2) + 1 - 8/(16+1e-7)
    obj = cls = 0.
    preds = []
    rng = np.random.default_rng(77)
    for t in targets:
        p = np.zeros_like(t)
        p[..., 4:] = rng.normal(size=t.shape[:-1] + (3,))
        pred, truth = torch.from_numpy(p), torch.from_numpy(t)
        obj = obj + bce(pred[..., 4], truth[..., 0])
        mask = truth[..., 0].bool()
        if not empty:
            cls = cls + bce(pred[..., 5:][mask], truth[..., 5:][mask])
        preds.append(Tensor(p.transpose(0, 1, 4, 2, 3).reshape(1, -1, *p.shape[2:4])))
    parts = loss(preds, [Tensor(t) for t in targets])
    for actual, expected in zip(parts, [2*box + .4*obj + 3*cls, box, obj, cls], strict=True):
        assert actual.shape == () and actual.device == device
        assert_close_torch(actual, torch.as_tensor(expected, dtype=torch.float64))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_wrong_saturated_logits(lunar, device):
    if device == "gpu":
        backend.use_gpu(warmup=False)
        backend.set_dtype("float32")
    loss = YOLOLoss([[(2, 2)]], [4], 2, (4, 8))
    t = np.zeros((1, 1, 1, 2, 7))
    t[0, 0, 0, 0] = [1, 1, 1, 3, 3, 0, 1]
    raw = np.zeros((1, 7, 1, 2))
    raw[0, 4:, 0] = [[-200, 200], [200, 200], [-200, -200]]
    x = Tensor(raw, requires_grad=True)
    total, _, obj, cls = loss([x], [Tensor(t)])
    total.backward()
    grad = backend.to_device(x.grad, "cpu")
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(grad[0, 4:, 0], [[-.5, .5], [.5, 0], [-.5, 0]])
    assert obj.item() == cls.item() == 200


def test_loss_gradient(lunar):
    loss = YOLOLoss([[(2, 2)]], [4], 2, (4, 8))
    targets = Tensor(np.array([1, .7, 1.4, 2.8, 3.5, 1, 0, 1, 5.3, .7, 7.2, 2.6, 0, 1]).reshape(1, 1, 1, 2, 7))
    check_grad(lambda x: loss([x], [targets])[0], [np.linspace(-.15, .16, 14).reshape(1, 7, 1, 2)])


def test_scale_without_objects_adds_only_objectness(lunar):
    settings = [[(2, 2)], [(4, 4)]], [4, 8], 2, (8, 8)
    fine, coarse = np.zeros((1, 1, 2, 2, 7)), np.zeros((1, 1, 1, 1, 7))
    fine[0, 0, 0, 0] = [1, 1, 1, 2, 2, 1, 0]
    maps = [Tensor(np.zeros((1, 7, n, n))) for n in (2, 1)]
    _, box, obj, cls = YOLOLoss(*settings)(maps, [Tensor(fine), Tensor(coarse)])
    # A zero logit costs log 2 per cell. The predicted box has area 4, its target 1.
    np.testing.assert_allclose([box.item(), obj.item(), cls.item()], [1 - 1/(4+1e-7), 2*np.log(2), np.log(2)])


@pytest.mark.parametrize("preds,targets,strides", [(0, 0, 0), (1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_inconsistent_scales(lunar, preds, targets, strides):
    # Zip in the loss would raise its own ValueError, so check the message as well.
    loss = YOLOLoss([[(2, 2)]] * 2 if preds else [], [4] * strides, 2, (4, 4))
    with pytest.raises(ValueError, match="per scale"):
        loss([Tensor(np.zeros((1, 7, 1, 1)))] * preds, [Tensor(np.zeros((1, 1, 1, 1, 7)))] * targets)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1024, 65536])
@pytest.mark.xfail(strict=True, reason="K-961")
def test_amp_maps(lunar, gpu, monkeypatch, scale):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    monkeypatch.setattr(amp.STATE, "_scaler", DynamicLossScaler(init_scale=scale))
    settings = [[(10, 12)], [(52, 48)], [(240, 260)]], [8, 16, 32], 2, (416, 416)
    loss = YOLOLoss(*settings)
    rows = [[i % 2, c, 208, w, h] for i, c in enumerate((128, 192, 256))
            for w, h in [(9, 11), (50, 45), (235, 250)]]
    targets = build_targets_per_scale([gpu.asarray(rows)], *settings)
    rng = np.random.default_rng(42)
    raw = [rng.normal(0, .2, (1, 7, n, n)).astype("float16") for n in (52, 26, 13)]
    full = [Tensor(x, dtype="float32", requires_grad=True) for x in raw]
    half = [Tensor(x, dtype="float16", requires_grad=True) for x in raw]
    reference = loss(full, targets)
    reference[0].backward()
    with amp.autocast():
        parts = loss(half, targets)
    scaled = amp.scale_loss(parts[0])
    assert scaled.item() == parts[0].item() * scale
    scaled.backward()
    for actual, expected in zip(parts, reference, strict=True):
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual.item(), expected.item(), rtol=1e-6)
    for x, ref in zip(half, full, strict=True):
        assert gpu.isfinite(x.grad).all()
        # One rounding to half at the leaf costs at most 2**-11 relative error.
        gpu.testing.assert_allclose(x.grad.astype("float32") / scale, ref.grad, rtol=5e-4, atol=3e-8/scale)


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-961")
def test_amp_large_total(lunar, gpu, monkeypatch):
    backend.use_gpu(warmup=False)
    backend.set_dtype("float32")
    backend.set_mixed_precision(True)
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    loss = YOLOLoss([[(2, 2)]], [8], 1, (8, 8), lambda_obj=2)
    raw = np.zeros((1, 6, 1, 1))
    raw[:, 4] = 40000
    with amp.autocast():
        total, *_ = loss([Tensor(raw, dtype="float16")], [Tensor(np.zeros((1, 1, 1, 1, 6)))])
    assert total.item() == 80000


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype,logit", [("float32", 90), ("float64", 720)])
@pytest.mark.parametrize("cell", [0, 1], ids=["positive", "background"])
@pytest.mark.xfail(strict=True, reason="K-962")
def test_extreme_sizes(lunar, device, dtype, logit, cell):
    if device == "gpu":
        backend.use_gpu(warmup=False)
    backend.set_dtype(dtype)
    raw = np.zeros((1, 6, 1, 2))
    raw[:, 2:4, :, cell] = logit
    x = Tensor(raw, requires_grad=True)
    truth = np.zeros((1, 1, 1, 2, 6))
    truth[0, 0, 0, 0] = [1, 2, 2, 6, 6, 1]
    total, *_ = YOLOLoss([[(4, 4)]], [8], 1, (8, 16))([x], [Tensor(truth)])
    total.backward()
    assert np.isfinite(total.item())
    assert backend.xp.isfinite(x.grad).all()
    assert (x.grad[:, 2:4, :, cell] == 0).all()


@pytest.mark.parametrize("offset", [
    pytest.param((0, 0), id="all", marks=pytest.mark.xfail(strict=True, reason="K-964")),
    pytest.param((-2, 0), id="left", marks=pytest.mark.xfail(strict=True, reason="K-964")),
    pytest.param((2, 0), id="right", marks=pytest.mark.xfail(strict=True, reason="K-964")),
    pytest.param((0, -2), id="top", marks=pytest.mark.xfail(strict=True, reason="K-964")),
    pytest.param((0, 2), id="bottom", marks=pytest.mark.xfail(strict=True, reason="K-964")),
    pytest.param(None, id="inside"),
])
def test_unclipped_iou(lunar, offset):
    raw = [0, 0, 2, 2] if offset == (0, 0) else [*(offset or (0, 0)), .2, .3]
    logits = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    center = 8 * logits[:2].sigmoid()
    size = 4 * logits[2:].exp()
    overlap = (torch.clamp_max(center + size/2, 6) - torch.clamp_min(center - size/2, 2)).relu()
    intersection = overlap.prod()
    expected = 1 - intersection / (16 + size.prod() - intersection + 1e-7)
    expected.backward()

    loss = YOLOLoss([[(4, 4)]], [8], 1, (8, 8))
    target = Tensor(np.array([1., 2, 2, 6, 6, 1]).reshape(1, 1, 1, 1, 6))
    x = Tensor(np.array([*raw, 0., 0.]).reshape(1, 6, 1, 1), requires_grad=True)
    _, box, *_ = loss([x], [target])
    box.backward()
    assert_close_torch(box, expected)
    np.testing.assert_allclose(x.grad.ravel()[:4], logits.grad.numpy(), atol=1e-12)
    if offset == (0, 0):
        assert (x.grad[:, 2:4] > 0).all()  # Descent shrinks both sides.


def test_partial_box_gradient(lunar):
    loss = YOLOLoss([[(4, 4)]], [8], 1, (8, 8))
    target = Tensor(np.array([1., 2, 2, 6, 6, 1]).reshape(1, 1, 1, 1, 6))
    raw = np.array([-2, .1, .2, .3, .4, .5]).reshape(1, 6, 1, 1)
    check_grad(lambda x: loss([x], [target])[0], [raw])


def test_custom_detection_loop(lunar):
    settings = [[(4, 4)]], [8], 1, (8, 8)
    dataset = [(np.zeros((1, 8, 8)), boxes) for boxes in
               (np.array([[0., 4, 4, 3, 3]]), np.empty((0, 5)))]

    def collate_fn(batch):
        images, boxes = zip(*batch, strict=True)
        return np.stack(images), build_targets_per_scale(boxes, *settings)

    model = Conv2D(6, kernel_size=1, strides=8, bias=True)
    optimizer = Adam(learning_rate=.01)
    loss = YOLOLoss(*settings)
    for images, targets in DataLoader(dataset, batch_size=2, collate_fn=collate_fn):
        model.zero_grad()
        total, *_ = loss([model(images)], targets)
        total.backward()
        optimizer.step(model.parameters(with_layer=True))
        assert loss([model(images)], targets)[0].item() < total.item()
