"""Check the public loss classes against PyTorch and the clipping formula."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.amp import amp
from lunarlearn.core.backend.backend import no_grad
from lunarlearn.nn.loss import (
    BinaryCrossEntropy,
    BinaryCrossEntropyDice,
    BinaryCrossEntropyWithLogits,
    CosineSimilarity,
    CrossEntropy,
    Dice,
    Focal,
    Huber,
    KLDivergence,
    MeanAbsoluteError,
    MeanSquaredError,
    Triplet,
)
from lunarlearn.nn.loss.loss import IoU
from tests.helpers import assert_close_torch, check_grad, to_torch


def _assert_loss_and_backward(actual, expected, *inputs):
    assert actual.shape == ()
    assert actual.requires_grad
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    expected.backward()
    for ours, reference in inputs:
        assert ours.grad is not None
        assert_close_torch(ours.grad, reference.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ignored", [np.array(1), np.int64(1)])
@pytest.mark.xfail(strict=True, reason="K-917")
def test_cross_entropy_integer_ignore_index(ignored):
    loss = CrossEntropy(ignore_index=ignored)
    assert type(loss.ignore_index) is int
    assert loss.ignore_index == 1


@pytest.mark.parametrize("ignored", [1.5, True, np.array([1])])
@pytest.mark.xfail(strict=True, reason="K-917")
def test_cross_entropy_invalid_ignore_index(ignored):
    with pytest.raises(TypeError):
        CrossEntropy(ignore_index=ignored)


@pytest.mark.parametrize("tensor_labels", [False, True], ids=["array", "tensor"])
def test_cross_entropy_defaults_match_last_axis_reference(lunar, tensor_labels):
    values = np.array([[[[0.0, -0.5, 2.0], [1.0, -1.0, 0.5]]]])
    labels = np.array([[[2, 0]]], dtype=np.int64)
    logits = lunar.Tensor(values, requires_grad=True)
    targets = lunar.Tensor(labels, dtype=labels.dtype) if tensor_labels else labels
    ref_logits = to_torch(values, requires_grad=True)

    actual = CrossEntropy()(logits, targets)

    # Each shifted exponential gets eps, so Z becomes Z + C * eps.
    # The difference in the loss is log1p(C * eps / Z) at each position.
    shifted = ref_logits - ref_logits.amax(dim=-1, keepdim=True)
    normalizer = shifted.exp().sum(dim=-1)
    correction = (values.shape[-1] * 1e-8 / normalizer).log1p().mean()
    expected = F.cross_entropy(ref_logits.movedim(-1, 1), to_torch(labels)) + correction
    _assert_loss_and_backward(actual, expected, (logits, ref_logits))


def test_cross_entropy_channel_axis_and_extreme_logits_match_torch(lunar):
    values = np.array([
        [[[1000.0, -1000.0]], [[999.0, 1000.0]], [[-1000.0, 999.0]]],
        [[[999.0, -1000.0]], [[-1000.0, 999.0]], [[1000.0, 1000.0]]],
    ])
    labels = np.array([[[0, 0]], [[2, 1]]], dtype=np.int64)
    logits = lunar.Tensor(values, requires_grad=True)
    ref_logits = to_torch(values, requires_grad=True)

    actual = CrossEntropy(axis=1, eps=0)(logits, labels)
    expected = F.cross_entropy(ref_logits, to_torch(labels))

    _assert_loss_and_backward(actual, expected, (logits, ref_logits))


@pytest.mark.parametrize("label", [-1, 3], ids=["negative", "class-count"])
def test_cross_entropy_rejects_out_of_range_indices(lunar, label):
    logits = lunar.Tensor([[0.5, -0.5, 2.0], [-1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match=rf"\[0, 3\).*{label}$"):
        CrossEntropy()(logits, np.array([1, label], dtype=np.int64))


def test_cross_entropy_requires_target_shape_without_class_axis(lunar):
    logits = lunar.Tensor([[0.5, -0.5, 2.0], [-1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match=r"target must have shape \(2,\)"):
        CrossEntropy()(logits, np.array([[1], [0]], dtype=np.int64))


@pytest.mark.parametrize(
    ("values", "labels"),
    [
        pytest.param([[1.0, -2.0], [0.5, 3.0]], [[2.0, 1.0], [0.0, -1.0]], id="matrix"),
        pytest.param([[1.0], [-2.0]], [2.0, 0.5, -1.0], id="broadcast"),
        pytest.param([1.5], [-2.0], id="singleton"),
    ],
)
def test_mean_squared_error_matches_torch_on_both_arguments(lunar, values, labels):
    predictions = lunar.Tensor(values, requires_grad=True)
    targets = lunar.Tensor(labels, requires_grad=True)
    ref_predictions = to_torch(predictions, requires_grad=True)
    ref_targets = to_torch(targets, requires_grad=True)

    actual = MeanSquaredError()(predictions, targets)
    if ref_predictions.shape == ref_targets.shape:
        expected = F.mse_loss(ref_predictions, ref_targets)
    else:
        with pytest.warns(UserWarning, match="broadcasting"):
            expected = F.mse_loss(ref_predictions, ref_targets)

    _assert_loss_and_backward(
        actual, expected, (predictions, ref_predictions), (targets, ref_targets)
    )


_BCE = (BinaryCrossEntropy, F.binary_cross_entropy, [0.15, 0.7, 0.4])
_BCE_LOGITS = (BinaryCrossEntropyWithLogits, F.binary_cross_entropy_with_logits, [-2.0, 1.5, -0.4])


@pytest.mark.parametrize(
    ("loss_cls", "reference", "values"),
    [pytest.param(*_BCE, id="bce"), pytest.param(*_BCE_LOGITS, id="logits")],
)
@pytest.mark.parametrize(
    "label_dtype", [np.float64, np.int64, np.bool_], ids=["float", "int", "bool"]
)
def test_binary_loss_values_and_gradients_match_torch(
    lunar, loss_cls, reference, values, label_dtype
):
    predictions = lunar.Tensor(values, requires_grad=True)
    labels = np.array([0, 1, 1], dtype=label_dtype)
    targets = lunar.Tensor(labels, dtype=label_dtype)
    ref_predictions = to_torch(predictions, requires_grad=True)

    actual = loss_cls()(predictions, targets)
    expected = reference(ref_predictions, to_torch(labels.astype(np.float64)))

    _assert_loss_and_backward(actual, expected, (predictions, ref_predictions))


@pytest.mark.parametrize(
    ("kwargs", "eps"),
    [pytest.param({}, 1e-8, id="default"), pytest.param({"eps": 0.05}, 0.05, id="custom")],
)
def test_binary_cross_entropy_clips_endpoint_probabilities(lunar, kwargs, eps):
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0.0, 1.0, 0.0, 1.0])
    predictions = lunar.Tensor(probabilities, requires_grad=True)

    actual = BinaryCrossEntropy(**kwargs)(predictions, lunar.Tensor(labels))

    log_p = np.log(np.clip(probabilities, eps, 1 - eps))
    log_q = np.log(np.clip(1 - probabilities, eps, 1 - eps))
    expected = -(labels * log_p + (1 - labels) * log_q).mean()
    assert actual.shape == ()
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    # Both clipped log arguments are constant near p = 0 and p = 1.
    assert_close_torch(predictions.grad, np.zeros_like(probabilities))


@pytest.mark.parametrize(
    ("loss_cls", "reference", "values", "target_shape"),
    [
        pytest.param(*_BCE, (3, 1), id="bce-column"),
        pytest.param(*_BCE, (3,), id="bce-vector"),
        pytest.param(*_BCE_LOGITS, (3, 1), id="logits-column"),
        pytest.param(
            *_BCE_LOGITS, (3,), id="logits-vector",
        ),
    ],
)
def test_binary_loss_pairs_one_target_with_each_prediction(
    lunar, loss_cls, reference, values, target_shape
):
    labels = np.array([[0.0], [1.0], [1.0]])
    predictions = lunar.Tensor(np.array(values).reshape(3, 1), requires_grad=True)
    ref_predictions = to_torch(predictions, requires_grad=True)

    actual = loss_cls()(predictions, lunar.Tensor(labels.reshape(target_shape)))
    expected = reference(ref_predictions, to_torch(labels))

    _assert_loss_and_backward(actual, expected, (predictions, ref_predictions))


@pytest.mark.parametrize(
    ("loss_cls", "values", "targets"),
    [
        pytest.param(CrossEntropy, [[0.5, 1.0]], np.array([1]), id="cross-entropy"),
        pytest.param(MeanSquaredError, [0.5, -1.0], [0.0, 1.0], id="mse"),
        pytest.param(BinaryCrossEntropy, [0.2, 0.75], [0.0, 1.0], id="bce"),
        pytest.param(BinaryCrossEntropyWithLogits, [-1.0, 1.0], [0.0, 1.0], id="logits"),
    ],
)
def test_loss_no_grad_leaves_no_graph(lunar, loss_cls, values, targets):
    predictions = lunar.Tensor(values, requires_grad=True)
    labels = lunar.Tensor(targets, dtype=np.asarray(targets).dtype)

    with no_grad():
        actual = loss_cls()(predictions, labels)

    assert actual.shape == ()
    assert not actual.requires_grad
    assert not actual._prev
    actual.backward()
    assert predictions.grad is None


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("delta", [None, 0.5])
def test_huber_threshold(lunar, batch, delta):
    threshold = 1.0 if delta is None else delta
    loss = Huber() if delta is None else Huber(delta=delta)
    y = lunar.Tensor([[0.5], [-1.0]][:batch])
    errors = threshold * np.array([[-2, -1, -0.75, 0, 0.75, 1, 2]])
    x = lunar.Tensor(y.data + errors, requires_grad=True)
    ref = to_torch(x, requires_grad=True)
    expected = F.huber_loss(ref, to_torch(y).expand_as(ref), delta=threshold)
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


@pytest.mark.parametrize("batch", [1, 2])
def test_mae(lunar, batch):
    x = lunar.Tensor([[0.5, 2, -1], [1, 0, -2]][:batch], requires_grad=True)
    y = lunar.Tensor([[0.5], [-0.5]][:batch])
    ref = to_torch(x, requires_grad=True)
    expected = F.l1_loss(ref, to_torch(y).expand_as(ref))
    _assert_loss_and_backward(MeanAbsoluteError()(x, y), expected, (x, ref))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("custom", [False, True])
def test_kl(lunar, batch, custom):
    eps = 0.05 if custom else 1e-8
    loss = KLDivergence(eps=eps) if custom else KLDivergence()
    x = lunar.Tensor([[0.02, 0.3, 0.68], [1, 0, 0]][:batch], requires_grad=True)
    y = lunar.Tensor([[0.4, 0, 0.6], [0.2, 0.7, 0.1]][:batch])
    ref, target = to_torch(x, requires_grad=True), to_torch(y)
    kl = F.kl_div(ref.clamp(eps, 1 - eps).log(), target, reduction="batchmean")
    # Correct log(t) to log(t + eps) only where t contributes to the sum.
    t = target[target > 0]
    expected = kl + (t * torch.log1p(eps / t)).sum() / batch
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("custom", [False, True])
def test_cosine(lunar, batch, custom):
    eps = 0.1 if custom else 1e-8
    loss = CosineSimilarity(eps=eps) if custom else CosineSimilarity()
    x = lunar.Tensor([[0, 0], [1.5, -2]][:batch], requires_grad=True)
    y = lunar.Tensor([[3, 4], [-1, 0.5]][:batch])
    ref = to_torch(x, requires_grad=True)
    expected = (1 - F.cosine_similarity(ref, to_torch(y), eps=eps)).mean()
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


def test_cosine_gradient_below_norm_floor(lunar):
    # Below eps the divisor is the constant eps, so d(x / eps)/dx has no projection term.
    # torch clamps the norm without tracking it, so the finite difference is the oracle here.
    x = np.array([[0.03, -0.05], [1.0, 2.0], [0.02, 0.01]])
    y = np.array([[0.3, 0.1], [0.04, -0.06], [0.05, 0.02]])
    check_grad(lambda a, b: CosineSimilarity(eps=0.1)(a, b), (x, y))


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("custom", [False, True])
def test_triplet(lunar, batch, custom):
    margin, eps = (0.7, 0.03) if custom else (0.2, 1e-8)
    loss = Triplet(margin=margin, eps=eps) if custom else Triplet()
    # The first active hinge contains an identical pair. The last hinge is inactive.
    inputs = [
        lunar.Tensor(rows[:batch], requires_grad=True)
        for rows in (
            [[1, 2], [1, 0], [0, 2]],
            [[1, 2], [-1, 1], [0.1, 1]],
            [[1.2, 2], [1, 1], [1, -1]],
        )
    ]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    shifted = [x + eps for x in refs]
    normalized = [x / (x.norm(dim=1, keepdim=True) + 1e-8) for x in shifted]
    # The standard triplet_margin_loss uses unsquared distances.
    expected = F.triplet_margin_with_distance_loss(
        *normalized, distance_function=lambda a, b: (a - b).square().sum(1), margin=margin
    )
    _assert_loss_and_backward(loss(*inputs), expected, *zip(inputs, refs, strict=True))
    for x in inputs:
        assert np.isfinite(x.grad).all()


def test_triplet_identical_embeddings(lunar):
    # At zero distance both squared and unsquared norms have zero subgradient.
    inputs = [lunar.Tensor([[1., 2.]], requires_grad=True) for _ in range(3)]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    expected = F.triplet_margin_loss(*refs, margin=0.2, eps=0)
    _assert_loss_and_backward(Triplet()(*inputs), expected, *zip(inputs, refs, strict=True))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind", ["default", "smooth", "bce"])
def test_dice(lunar, batch, kind):
    values = np.array([[[0., 0.]], [[0.2, 0.7]]])[:batch]
    x = lunar.Tensor(values, requires_grad=True)
    y = lunar.Tensor([[[0, 0]], [[0, 1]]][:batch])
    ref, target = to_torch(x, requires_grad=True), to_torch(y)
    smooth = 0.25 if kind == "smooth" else 1.0
    loss = Dice(smooth=smooth) if kind == "smooth" else Dice()
    probs = ref
    if kind == "bce":
        loss = BinaryCrossEntropyDice()
        probs = ref.sigmoid()
    overlap = torch.dot(probs.flatten(), target.flatten())
    expected = 1 - (2 * overlap + smooth) / (probs.sum() + target.sum() + smooth)
    if kind == "bce":
        expected = expected + F.binary_cross_entropy_with_logits(ref, target)
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("custom", [False, True])
def test_focal(lunar, batch, custom):
    alpha, gamma = (0.3, 1.5) if custom else (1.0, 2.0)
    loss = Focal(alpha=alpha, gamma=gamma) if custom else Focal()
    x = lunar.Tensor([[-0.4, 0.8, 2, -1], [-1000, 1000, 1000, -1000]][:batch],
                     requires_grad=True)
    y = lunar.Tensor([[1, 0, 0.3, 0], [0, 1, 0, 1]][:batch])
    ref = to_torch(x, requires_grad=True)
    bce = F.binary_cross_entropy_with_logits(ref, to_torch(y), reduction="none")
    expected = (alpha * (1 - (-bce).exp()).pow(gamma) * bce).mean()
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


def test_iou_export():
    from lunarlearn.nn import loss
    from lunarlearn.nn.loss import IoU as exported

    assert exported is IoU
    assert "IoU" in loss.__all__


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("custom", [False, True])
def test_iou(lunar, batch, custom):
    eps = 0.2 if custom else 1e-8
    loss = IoU(eps=eps) if custom else IoU()
    x = lunar.Tensor([[0, 0, 3, 2], [5, 6, 8, 7]][:batch], requires_grad=True)
    y = lunar.Tensor([[1, -1, 4, 1]])
    ref, target = to_torch(x, requires_grad=True), to_torch(y)
    lo = torch.maximum(ref[:, :2], target[:, :2])
    hi = torch.minimum(ref[:, 2:], target[:, 2:])
    intersection = (hi - lo).relu().prod(1)
    areas = [(b[:, 2:] - b[:, :2]).prod(1) for b in (ref, target)]
    expected = 1 - intersection / (sum(areas) - intersection + eps)
    actual = loss(x, y)
    assert_close_torch(actual, expected, rtol=1e-12, atol=1e-12)
    _assert_loss_and_backward(actual.sum(), expected.sum(), (x, ref))


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [
    Huber, KLDivergence, MeanAbsoluteError, CosineSimilarity, Triplet,
    Dice, BinaryCrossEntropyDice, Focal, IoU,
])
def test_loss_autocast(lunar, gpu, monkeypatch, cls):
    monkeypatch.setattr(amp, "STATE", amp._AmpState())
    lunar.use_gpu(warmup=False)
    lunar.set_dtype("float32")
    lunar.set_mixed_precision(True)
    x = lunar.Tensor([[0.1, 0.2, 0.3, 0.4]], dtype=np.float16)
    y = lunar.Tensor([[0.15, 0.1, 0.4, 0.35]], dtype=np.float16)
    args = (x, y, x) if cls is Triplet else (x, y)
    with amp.autocast():
        result = cls()(*args)
    assert result.device == "gpu" and result.dtype == np.float32
    assert gpu.isfinite(result.data).all()


# Constructor domains from D-100. Keep zero separate from negative values and NaN.
_DOMAINS = [
    (Huber, "delta", 1.0, ">0"),
    (Focal, "alpha", 1.0, ">0"),
    (Focal, "gamma", 2.0, ">=0"),
    (Dice, "smooth", 1.0, ">=0"),
    (KLDivergence, "eps", 1e-8, "(0,0.5)"),
    (CosineSimilarity, "eps", 1e-8, ">0"),
    (IoU, "eps", 1e-8, ">0"),
    (Triplet, "margin", 0.2, ">0"),
    (Triplet, "eps", 1e-8, ">=0"),
]


@pytest.mark.parametrize("cls,name,default,domain", _DOMAINS)
def test_loss_defaults(cls, name, default, domain):
    assert getattr(cls(), name) == default


def _invalid_arguments():
    for cls, name, _, domain in _DOMAINS:
        values = [-0.25, float("nan")]
        if domain != ">=0":
            values.append(0.0)
        if cls is KLDivergence:
            values.extend([0.5, 0.75])
        for value in values:
            yield pytest.param(cls, name, value, domain, id=f"{cls.__name__}-{name}-{value}")


@pytest.mark.parametrize("cls,name,value,domain", list(_invalid_arguments()))
def test_loss_domain(cls, name, value, domain):
    import re

    with pytest.raises(ValueError) as error:
        cls(**{name: value})
    message = str(error.value).lower()
    assert re.search(rf"\b{name}\b", message)
    compact = "".join(message.split()).replace("≥", ">=")
    if domain == "(0,0.5)":
        pattern = r"0(?:\.0+)?<eps<0\.5|\(0(?:\.0+)?,0\.5\)|>0(?:\.0+)?and<0\.5"
    elif domain == ">0":
        pattern = r">0(?:\.0+)?(?![\d.])|\(0(?:\.0+)?,(?:inf|∞)\)|positive"
    else:
        pattern = r">=0(?:\.0+)?(?![\d.])|\[0(?:\.0+)?,(?:inf|∞)\)|non-?negative"
    # A bound such as 0.5 in the KL domain is not the reported invalid value.
    remainder, count = re.subn(pattern, "", compact)
    assert count
    assert re.search(rf"(?<![\d.]){re.escape(str(value))}(?![\d.])", remainder)


@pytest.mark.parametrize("cls", [Focal, Dice])
def test_zero_gamma_or_smooth(lunar, cls):
    x = lunar.Tensor([[0.2, 0.7]], requires_grad=True)
    y = lunar.Tensor([[0., 1.]])
    ref = to_torch(x, requires_grad=True)
    if cls is Focal:
        expected = F.binary_cross_entropy_with_logits(ref, to_torch(y))
        loss = Focal(gamma=0)
    else:
        expected = 1 - 2 * ref[0, 1] / (ref.sum() + 1)
        loss = Dice(smooth=0)
    _assert_loss_and_backward(loss(x, y), expected, (x, ref))


def test_triplet_zero_eps(lunar):
    inputs = [lunar.Tensor([row], requires_grad=True) for row in ([1., 0.], [0., 1.], [1., 1.])]
    refs = [to_torch(x, requires_grad=True) for x in inputs]
    a, p, n = [x / (x.norm() + 1e-8) for x in refs]
    expected = ((a - p).square().sum() - (a - n).square().sum() + 0.2).relu()
    _assert_loss_and_backward(Triplet(eps=0)(*inputs), expected, *zip(inputs, refs, strict=True))


def test_empty_unsmoothed_dice(lunar):
    zeros = lunar.Tensor([[0., 0.]])
    with np.errstate(invalid="ignore", divide="ignore"):
        assert np.isnan(Dice(smooth=0)(zeros, zeros).data.item())


def test_dice_documents_empty_mask():
    docs = " ".join(obj.__doc__ or "" for obj in (Dice, Dice.__init__, Dice.forward)).lower()
    assert "nan" in docs and "empty" in docs and "smooth" in docs
