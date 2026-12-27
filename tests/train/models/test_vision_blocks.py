"""Block outputs and derivatives against torch, including the input and LayerScale."""

import numpy as np
import pytest
import torch
from torch import nn

from lunarlearn.core import Tensor
from lunarlearn.nn.optim.optimizers import Muon, Ranger21
from lunarlearn.train.models.vision.convnext import ConvNeXtBlock
from lunarlearn.train.models.vision.efficientnet import MBConv, SEBlock
from tests.helpers import assert_close_torch, to_torch
from tests.train.models.zoo_checks import image, predict


class _SE(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        z = self.fc1(x.mean((2, 3)))
        return x * self.fc2(nn.functional.silu(z)).sigmoid()[:, :, None, None]


class _MBConv(nn.Module):
    def __init__(self, c, out, expand, kernel, stride):
        super().__init__()
        self.residual = stride == 1 and c == out
        mid = c * expand
        if expand != 1:
            self.expand_conv = nn.Conv2d(c, mid, 1, bias=False)
            self.expand_norm = nn.BatchNorm2d(mid)
        self.dw_conv = nn.Conv2d(mid, mid, kernel, stride, kernel // 2, groups=mid, bias=False)
        self.dw_norm = nn.BatchNorm2d(mid)
        self.se = _SE(mid, max(1, c // 4))
        self.project_conv = nn.Conv2d(mid, out, 1, bias=False)
        self.project_norm = nn.BatchNorm2d(out)

    def forward(self, x):
        z = x
        if hasattr(self, "expand_conv"):
            z = nn.functional.silu(self.expand_norm(self.expand_conv(z)))
        z = nn.functional.silu(self.dw_norm(self.dw_conv(z)))
        z = self.project_norm(self.project_conv(self.se(z)))
        return x + z if self.residual else z


class _ConvNeXtBlock(nn.Module):
    def __init__(self, c, scale):
        super().__init__()
        self.dw_conv = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.dw_norm = nn.LayerNorm(c, eps=1e-6)
        self.pw_conv1 = nn.Linear(c, 4 * c)
        self.pw_conv2 = nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(torch.full((c,), scale)) if scale else None

    def forward(self, x):
        z = self.dw_norm(self.dw_conv(x).permute(0, 2, 3, 1))
        z = self.pw_conv2(nn.functional.gelu(self.pw_conv1(z), approximate="tanh"))
        if self.gamma is not None:
            z = z * self.gamma
        return x + z.permute(0, 3, 1, 2)


def _check_block(block, ref, channels):
    # Odd spatial sizes make SAME padding symmetric even at stride 2.
    x = Tensor(image(3, channels, 5, 7).data, requires_grad=True)
    y = block(x)
    params = dict(block.named_parameters())
    other = {name.replace(".weight", ".W").replace(".bias", ".b"): p
             for name, p in ref.double().named_parameters()}
    assert params.keys() == other.keys()
    with torch.no_grad():
        for name, p in params.items():
            # Group and broadcast axes collapse to torch's OIHW or vector layout.
            assert p.data.size == other[name].numel(), name
            other[name].copy_(to_torch(p).reshape(other[name].shape))

    tx = to_torch(x, requires_grad=True)
    z = ref(tx)
    assert_close_torch(y, z)
    grad = np.random.randn(*y.shape)
    y.backward(grad)
    z.backward(to_torch(grad))
    assert_close_torch(x.grad, tx.grad)
    for name, p in params.items():
        assert_close_torch(p.grad, other[name].grad.reshape(p.shape))


@pytest.mark.parametrize("channels,ratio,hidden", [(3, 0.25, 1), (12, 0.5, 6)])
def test_se(lunar, channels, ratio, hidden):
    _check_block(SEBlock(channels, ratio), _SE(channels, hidden), channels)


@pytest.mark.parametrize("expand,out,stride,kernel", [
    (1, 8, 1, 3),
    pytest.param(6, 8, 1, 3, marks=pytest.mark.xfail(strict=True, reason="K-906")),
    pytest.param(3, 12, 2, 5, marks=pytest.mark.xfail(strict=True, reason="K-906")),
])
def test_mbconv(lunar, expand, out, stride, kernel):
    block = MBConv(8, out, kernel, stride, expand)
    _check_block(block, _MBConv(8, out, expand, kernel, stride), 8)


@pytest.mark.xfail(strict=True, reason="K-906")
def test_mbconv_gate_width(lunar):
    # Dividing the ratio by 6 first would truncate 60 * (0.3 / 6) to 2.
    block = MBConv(10, 12, expand_ratio=6, se_ratio=0.3)
    assert block.se.fc1.nodes == 3
    assert block.se.fc2.nodes == 60


@pytest.mark.parametrize("scale", [0.2, None])
@pytest.mark.xfail(strict=True, reason="K-908")
def test_convnext_block(lunar, scale):
    _check_block(ConvNeXtBlock(4, scale), _ConvNeXtBlock(4, scale), 4)


@pytest.mark.parametrize("build", [
    pytest.param(lambda p: MBConv(4, 4, expand_ratio=1, keep_prob_dp=p), id="mbconv"),
    pytest.param(lambda p: ConvNeXtBlock(4, 0.2, keep_prob=p), id="convnext"),
])
def test_drop_path_in_eval(lunar, build):
    block, x = build(0.5), image(4, 4, 3, 3)
    y = predict(block, x)
    block.drop_path.keep_prob = 1.0
    full = predict(block, x)
    assert not np.array_equal(full.data, x.data)
    np.testing.assert_array_equal(y.data, full.data)


@pytest.mark.xfail(strict=True, reason="K-546")
def test_gamma_restore(lunar):
    block = ConvNeXtBlock(4)
    predict(block, image(2, 4, 3, 5))
    assert block.gamma.unit_axes == ()
    clone = ConvNeXtBlock(4)
    assert clone.load_state_dict(block.state_dict()) == ([], [])
    assert clone.gamma.unit_axes == ()


@pytest.mark.xfail(strict=True, reason="K-546")
def test_gamma_ranger_gc(lunar):
    gamma = ConvNeXtBlock(4).gamma
    before = gamma.data.copy()
    gamma.master.grad = np.ones_like(before)
    Ranger21(use_gc=True, use_norm_loss=False, weight_decay=0).step([gamma])
    assert (gamma.data != before).all()


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="K-546")
def test_gamma_muon(lunar):
    gamma = ConvNeXtBlock(4).gamma
    ref = to_torch(gamma.data.flatten(), requires_grad=True)
    optimizer = Muon(learning_rate=0.1, momentum=0.75, weight_decay=0)
    reference = torch.optim.SGD([ref], lr=0.1, momentum=0.75, nesterov=True)
    for _ in range(6):
        gamma.master.grad = np.random.randn(*gamma.shape)
        ref.grad = to_torch(gamma.grad.flatten())
        optimizer.step([gamma])
        reference.step()
        assert_close_torch(gamma.data.flatten(), ref)
