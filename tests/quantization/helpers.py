import numpy as np
import torch

from lunarlearn.core import Parameter
from lunarlearn.nn import Module


WEIGHTS = np.array([[1., .2], [-.5, .1]])


class Linear(Module):
    def __init__(self, weights=WEIGHTS):
        super().__init__()
        self.weight = Parameter(weights.copy())

    def forward(self, x):
        return x @ self.weight.to_compute()


# Independent nearest-level lookup for the symmetric table used by LunarLearn.
_POSITIVE = np.array([.042095, .127341, .215946, .310905, .416819, .542209, .707569, 1.])
_LEVELS = np.concatenate((-_POSITIVE[::-1], _POSITIVE))
_VALUES = np.array([[-2., .41, 0.], [1., -.3, .1], [0., 0., .52]])


def nf4_reference(values, block_size):
    indices, decoded = [], []
    for start in range(0, values.size, block_size):
        block = values.flat[start:start + block_size]
        scale = np.max(np.abs(block))
        levels = np.argmin(np.abs(block[:, None] / (scale or 1) - _LEVELS), axis=1)
        indices.extend(levels)
        rounded = torch.tensor(scale).to(torch.float8_e4m3fn).float().item()
        decoded.extend(_LEVELS[levels] * rounded)
    packed = [16 * i + j for i, j in zip(indices[::2], (indices + [0])[1::2], strict=True)]
    return packed, np.reshape(decoded, values.shape)
