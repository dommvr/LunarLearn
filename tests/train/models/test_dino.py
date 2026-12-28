"""Student and teacher of DINO (Caron et al., 2021)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn.optim.optimizers import SGD
from lunarlearn.train.callbacks import ModelEMA
from lunarlearn.train.models.vision import dino
from tests.helpers import assert_close_torch, to_torch
from tests.train.models import zoo_checks as zoo


def tiny(**kwargs):
    return dino.DINO(8, 2, 1, out_dim=7, hidden_dim=12, bottleneck_dim=5,
                     img_size=8, patch_size=4, **kwargs)


def views():
    return [zoo.image(3, 3, 8, 8) for _ in range(2)]


@pytest.mark.parametrize("build", [dino.DINO_VIT_Tiny, dino.DINO_VIT_Small, dino.DINO_VIT_Base])
def test_variants(lunar, build):
    with pytest.raises(NotImplementedError):
        build(pretrained=True)
    model = build()
    assert model.student_head.dense.nodes == 65536
    assert not model.backbone.parameters()


@pytest.mark.parametrize("kwargs", [
    {"temperature": 0}, {"teacher_temperature": -.1}, {"momentum": 1.1},
    {"center_momentum": -.01}, {"patch_size": 0}, {"img_size": 15, "patch_size": 4},
])
@pytest.mark.xfail(strict=True, reason="K-992")
def test_invalid_settings(lunar, kwargs):
    with pytest.raises(ValueError):
        dino.DINO(8, 2, 1, **kwargs)


@pytest.mark.xfail(strict=True, reason="K-905")
def test_update_before_forward(lunar):
    with pytest.raises(RuntimeError, match="forward"):
        dino.DINO(8, 2, 1).update_teacher()


def branches(model):
    return [(model.backbone, model.teacher_backbone), (model.student_head, model.teacher_head)]


@pytest.mark.xfail(strict=True, reason="K-905")
def test_lazy_teacher(lunar):
    model = tiny()
    assert model.teacher_backbone is model.teacher_head is None
    crops = views()
    model(crops)
    features = model.backbone(crops[0])
    assert isinstance(features, Tensor) and features.shape == (3, 8)
    model.train()
    for student, teacher in branches(model):
        assert student.training and not teacher.training
        assert student.parameters()
        for p, q in zip(student.parameters(), teacher.parameters(), strict=True):
            np.testing.assert_array_equal(p.data, q.data)
            assert not np.shares_memory(p.data, q.data)
            assert not p.frozen and q.frozen and q.requires_grad


@pytest.mark.xfail(strict=True, reason="K-905")
def test_teacher_ema(lunar):
    model = tiny(momentum=.73)
    model(views())
    averages = [ModelEMA(.73), ModelEMA(.73)]
    for ema, (student, _) in zip(averages, branches(model), strict=True):
        ema.update(student)
    for _ in range(2):
        for ema, (student, _) in zip(averages, branches(model), strict=True):
            for p in student.parameters():
                p.data[...] += np.random.randn(*p.shape)
            ema.update(student)
        model.update_teacher()
        for ema, (student, teacher) in zip(averages, branches(model), strict=True):
            with ema.average_weights(student):
                for p, q in zip(student.parameters(), teacher.parameters(), strict=True):
                    assert_close_torch(q, p)


def unit(x):
    return x / (x.norm(dim=1, keepdim=True) + 1e-8)


@pytest.mark.parametrize("norm_last", [False, True])
@pytest.mark.xfail(strict=True, reason="K-990")
def test_projection_head(lunar, norm_last):
    head = dino.DINOHead(11, 5, 7, norm_last=norm_last)
    x = zoo.image(3, 8).requires_grad_()
    actual = head(x)
    ref = to_torch(x, requires_grad=True)
    z = ref
    for i, layer in enumerate(head.head):
        z = F.linear(z, to_torch(layer.W), to_torch(layer.b).flatten())
        if i < 2:
            z = F.gelu(z, approximate="tanh")
    weight = to_torch(head.dense.W, requires_grad=True)
    expected = F.linear(unit(z), unit(weight))
    assert_close_torch(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close_torch(x.grad, ref.grad)
    assert_close_torch(head.dense.W.grad, weight.grad)
    if not norm_last:
        assert_close_torch(head.scale.grad, expected.sum(dim=0, keepdim=True))


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.xfail(strict=True, reason="K-905")
def test_cross_view_loss(lunar, multi):
    # K-990 and K-991 are hidden by the constructor.
    options = dict(temperature=.18, teacher_temperature=.06) if multi else {}
    model = tiny(use_multi_crop=multi, center_momentum=.61, **options)
    crops = views()
    if multi:
        crops += [zoo.image(3, 3, 4, 4), zoo.image(3, 3, 4, 8)]
    center = zoo.image(1, 7) * .03
    model.center.data[...] = center.data
    students, teachers = model(crops)
    assert len(students) == len(crops) and len(teachers) == 2
    assert all(s.requires_grad for s in students)
    assert all(not t.requires_grad for t in teachers)
    raw = [to_torch(model.student_head(model.backbone(x))) for x in crops]
    s_ref = [(s / (.18 if multi else .1)).requires_grad_() for s in raw]
    t_ref = [(t - to_torch(center)) / (.06 if multi else .04) for t in raw[:2]]
    for s, ref in zip(students, s_ref, strict=True):
        assert_close_torch(s, ref)
        s.retain_grad()
    for t, ref in zip(teachers, t_ref, strict=True):
        assert_close_torch(t, ref)
    assert_close_torch(model.center, .61 * to_torch(center) + .39 * torch.cat(raw[:2]).mean(0, keepdim=True))
    assert not model.center.requires_grad

    expected = torch.stack([F.cross_entropy(s, t.softmax(-1))
                            for i, s in enumerate(s_ref) for j, t in enumerate(t_ref) if i != j]).mean()
    loss = dino.dino_loss(students, teachers)
    assert_close_torch(loss, expected)
    loss.backward()
    expected.backward()
    for s, ref in zip(students, s_ref, strict=True):
        assert_close_torch(s.grad, ref.grad)
    for student, teacher in branches(model):
        assert all(p.grad is None for p in teacher.parameters())
        assert all(p.grad is not None and np.isfinite(p.grad).all() and p.grad.any() for p in student.parameters())


@pytest.mark.xfail(strict=True, reason="K-991")
def test_stop_gradient(lunar):
    students = [zoo.image(2, 5).requires_grad_() for _ in range(2)]
    teachers = [zoo.image(2, 5).requires_grad_() for _ in range(2)]
    dino.dino_loss(students, teachers).backward()
    assert all(s.grad.any() for s in students)
    assert all(t.grad is None for t in teachers)


def trained():
    model, crops = tiny(), views()
    optimizer = SGD(.001)
    for _ in range(2):
        model.zero_grad()
        dino.dino_loss(*model(crops)).backward()
        optimizer.step(model.parameters(with_layer=True))
        model.update_teacher()
    return model, crops


@pytest.mark.xfail(strict=True, reason="K-905")
def test_restore(lunar):
    model, crops = trained()
    for student, teacher in branches(model):
        assert any(not np.array_equal(p.data, q.data)
                   for p, q in zip(student.parameters(), teacher.parameters(), strict=True))
    center = model.center.data.copy()
    expected = zoo.predict(model, crops)
    for crop, output in zip(crops, expected[1], strict=True):
        raw = model.teacher_head(model.teacher_backbone(crop))
        assert_close_torch(output, (to_torch(raw) - torch.from_numpy(center)) / .04)
    np.testing.assert_array_equal(model.center.data, center)
    clone = tiny()
    assert clone.load_state_dict(model.state_dict()) == ([], [])
    actual = zoo.predict(clone, crops)
    for outputs, refs in zip(actual, expected, strict=True):
        for out, ref in zip(outputs, refs, strict=True):
            np.testing.assert_array_equal(out.data, ref.data)
    zoo.assert_same_state(clone.state_dict(), model.state_dict())


@pytest.mark.gpu
@pytest.mark.xfail(strict=True, reason="K-905")
def test_devices(lunar, gpu):
    model, crops = trained()
    expected = zoo.predict(model, crops)
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    clone = tiny()
    clone.load_state_dict(model.state_dict())
    actual = zoo.predict(clone, [Tensor(x.data.astype(np.float32)).to("gpu") for x in crops])
    for outputs, refs in zip(actual, expected, strict=True):
        for out, ref in zip(outputs, refs, strict=True):
            assert out.device == "gpu" and out.dtype == np.float32
            assert_close_torch(out, ref, rtol=1e-4, atol=1e-5)
