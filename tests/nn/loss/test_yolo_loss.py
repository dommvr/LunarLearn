"""The YOLO loss sums per-scale means, with objectness on every cell."""
import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from lunarlearn.core import Tensor
from lunarlearn.core.backend import backend
from lunarlearn.nn.loss import YOLOLoss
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
