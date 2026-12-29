"""Runtime kernel selection, checkpoint replay and optional GPU support."""

import subprocess
import sys

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.core.tensor.utils import checkpoint


def test_nested_switch_restores_after_exception(lunar):
    assert backend.CUSTOM_KERNELS is True
    lunar.set_custom_kernels(False)
    with lunar.custom_kernels():
        assert backend.CUSTOM_KERNELS is True
        with pytest.raises(RuntimeError), lunar.custom_kernels(False):
            assert backend.CUSTOM_KERNELS is False
            raise RuntimeError
        assert backend.CUSTOM_KERNELS is True
    assert backend.CUSTOM_KERNELS is False


def test_checkpoint_replays_forward_switch(lunar):
    modes = []

    def segment(x):
        modes.append(backend.CUSTOM_KERNELS)
        return x * x

    x = lunar.Tensor(3.0, requires_grad=True)
    with lunar.custom_kernels(False):
        y = checkpoint(segment, x)
    y.backward()
    assert modes == [False, False]
    assert backend.CUSTOM_KERNELS is True
    assert x.grad == 6


def test_import_without_cupy():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules['cupy'] = None
import lunarlearn
from lunarlearn.core.backend import kernels
assert not kernels.usable(lunarlearn.core.Tensor([1.]).data)
"""], check=True)


@pytest.mark.gpu
def test_import_does_not_build_kernels(gpu):
    subprocess.run([sys.executable, "-c", """
import cupy
calls = []
def record(*args, **kwargs):
    calls.append(args)
cupy.ElementwiseKernel = cupy.ReductionKernel = cupy.RawKernel = record
import lunarlearn
from lunarlearn.core.backend import kernels
assert not calls
"""], check=True)


@pytest.mark.gpu
def test_usable_checks_all_arrays_and_switch(lunar, gpu):
    from lunarlearn.core.backend import kernels

    a = gpu.zeros(3, dtype="float32")
    b = a.astype("float64")
    assert kernels.usable(a, a)
    assert kernels.usable(b)
    assert not kernels.usable(a, b)
    assert not kernels.usable(a, np.zeros(3, dtype="float32"))
    assert not kernels.usable(a.astype("float16"))
    assert not kernels.usable(a.astype("int32"))
    with lunar.custom_kernels(False):
        assert not kernels.usable(a)
