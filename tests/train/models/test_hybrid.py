"""CLIP retrieval and temporal classification on small batches."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lunarlearn.core import Tensor
from lunarlearn.nn import Module
from lunarlearn.nn.layers import Dense
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.train.models.hybrid import CLIP, CLIPImageEncoder, CLIPLoss, CLIPTextEncoder, ConvLSTMClassifier
from tests.helpers import assert_close_torch, to_torch
from tests.train.models import zoo_checks as zoo


class TextFeatures(Module):
    def forward(self, x, mask=None):
        return x if mask is None else x * mask


class PairedCLIP(CLIP):
    def forward(self, pairs):
        return super().forward(pairs[:, 0], pairs[:, 1])[2]


def clip(cls=CLIP, normalize=True, **kwargs):
    return cls(CLIPImageEncoder(Dense(9), 8, normalize),
               CLIPTextEncoder(TextFeatures(), 8, normalize), **kwargs)


def paired():
    return clip(PairedCLIP)


def video():
    return ConvLSTMClassifier([3, 4], 3, kernel_size=[(3, 3), 1], keep_prob=1)


MODELS = [(paired, (4, 2, 6), 4), (video, (3, 3, 1, 4, 4), 3)]


@pytest.mark.parametrize("build,shape,classes", MODELS)
def test_training(lunar, build, shape, classes):
    zoo.check_training(build, shape, classes)


@pytest.mark.parametrize("build,shape,classes", MODELS)
def test_restore(lunar, build, shape, classes):
    zoo.check_restore(build, shape)


@pytest.mark.gpu
@pytest.mark.parametrize("build,shape,classes", MODELS)
def test_devices(lunar, gpu, build, shape, classes):
    zoo.check_devices(build, shape)


@pytest.mark.parametrize("batch", [1, 4])
def test_embeddings_and_scale(lunar, batch):
    model = clip()
    image, text, scores, reverse = model(zoo.image(batch, 5), zoo.image(batch, 6))
    for embedding in (image, text):
        assert embedding.shape == (batch, 8)
        np.testing.assert_allclose(np.linalg.norm(embedding.data, axis=1), 1, atol=1e-7)
    assert model.logit_scale.data.item() == pytest.approx(np.log(1 / .07))
    assert_close_torch(scores, to_torch(image) @ to_torch(text).T / .07)
    np.testing.assert_array_equal(reverse.data, scores.data.T)
    scores.sum().backward()
    assert model.logit_scale.grad.item() == pytest.approx(scores.data.sum())


def test_no_normalization_and_mask(lunar):
    model = clip(normalize=False, temp=.5)
    x, y = zoo.image(3, 4), zoo.image(3, 5)
    mask = Tensor([[1., 0., 1., 1., 0.]])
    a, b, scores, _ = model(x, y, mask)
    assert_close_torch(a, model.image_encoder.proj(model.image_encoder.backbone(x)))
    assert_close_torch(b, model.text_encoder.proj(y * mask))
    assert_close_torch(scores, 2 * to_torch(a) @ to_torch(b).T)


@pytest.mark.xfail(strict=True, reason="K-985")
def test_scale_cap(lunar):
    model = clip()
    model.logit_scale.data[...] = 1000  # Cap before exp to avoid overflow in backward.
    a, b, scores, _ = model(zoo.image(3, 5), zoo.image(3, 4))
    assert_close_torch(scores, 100 * to_torch(a) @ to_torch(b).T)
    scores.sum().backward()
    assert model.logit_scale.grad.item() == 0


@pytest.mark.parametrize("temp", [0, -1, np.inf])
@pytest.mark.xfail(strict=True, reason="K-986")
def test_invalid_temperature(lunar, temp):
    with pytest.raises(ValueError, match="temp"):
        clip(temp=temp)


@pytest.mark.parametrize("batch", [1, 5])
@pytest.mark.xfail(strict=True, reason="K-904")
def test_symmetric_loss(lunar, batch):
    # K-987 also affects the singleton after construction succeeds.
    scores = zoo.image(batch, batch).requires_grad_()
    ref = to_torch(scores, requires_grad=True)
    labels = torch.arange(batch)
    expected = (F.cross_entropy(ref, labels) + F.cross_entropy(ref.T, labels)) / 2
    loss = CLIPLoss()(scores, scores.T)
    assert_close_torch(loss, expected, rtol=1e-12, atol=1e-12)
    loss.backward()
    expected.backward()
    assert_close_torch(scores.grad, ref.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-904")
def test_match_eight_pairs(lunar):
    # Both directions reached 8/8 for seeds 17, 18 and 19.
    x, y = zoo.image(8, 12), zoo.image(8, 10)
    model, loss, optimizer = clip(), CLIPLoss(), Adam(.03)
    for _ in range(60):
        model.zero_grad()
        loss(*model(x, y)[2:]).backward()
        optimizer.step(model.parameters(with_layer=True))
    for scores in model(x, y)[2:]:
        np.testing.assert_array_equal(scores.data.argmax(axis=1), np.arange(8))


@pytest.mark.xfail(strict=True, reason="K-988")
def test_sequence_logits(lunar):
    model = ConvLSTMClassifier([3], 2, return_sequences=True)
    x = zoo.image(2, 4, 1, 4, 5).requires_grad_()
    model.eval()
    logits = model(x)
    maps = model.convlstm_block(x)
    pooled = to_torch(maps).mean(dim=(-1, -2))
    expected = F.linear(pooled, to_torch(model.fc.W), to_torch(model.fc.b).flatten())
    assert_close_torch(logits, expected)
    logits[:, 0].sum().backward()
    assert x.grad[:, 0].any() and not x.grad[:, 1:].any()
    model.return_sequences = False
    assert_close_torch(model(x), expected[:, -1])


def test_single_step_activation(lunar):
    model = ConvLSTMClassifier([2], 3, kernel_size=(1, 1), padding=0, final_activation="sigmoid")
    x = zoo.image(2, 1, 1, 2, 2)
    y = zoo.predict(model, x)
    assert y.shape == (2, 3)
    assert ((0 < y.data) & (y.data < 1)).all()


@pytest.mark.parametrize("kernels", [[3], [3, 3, 3]])
@pytest.mark.xfail(strict=True, reason="K-989")
def test_kernel_count(lunar, kernels):
    with pytest.raises(ValueError, match="kernel_size"):
        ConvLSTMClassifier([3, 4], 2, kernel_size=kernels)


@pytest.mark.slow
def test_learn_frame_order(lunar):
    # Seeds 17, 18 and 19 reached 12/12.
    # Both classes end in the same blank frame. The first two reverse polarity.
    labels = np.arange(12) % 2
    frames = (2 * labels[:, None] - 1) * np.array([1., -1., 0.])
    x = Tensor(frames[:, :, None, None, None] + .1 * np.random.randn(12, 3, 1, 4, 4))
    model = ConvLSTMClassifier([4], 2, keep_prob=1)
    optimizer, loss = Adam(.03), CrossEntropy()
    for _ in range(40):
        model.zero_grad()
        loss(model(x), labels).backward()
        optimizer.step(model.parameters(with_layer=True))
    np.testing.assert_array_equal(zoo.predict(model, x).data.argmax(axis=1), labels)
