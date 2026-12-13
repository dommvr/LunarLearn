"""Shared backend setup for the operation test groups."""

import pytest

_CREATION = {
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "arange",
    "eye",
    "random_normal",
    "random_uniform",
}


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def ops_backend(request, lunar):
    """Run on the requested device in float64 with autograd enabled and AMP off."""
    from lunarlearn.core.backend import backend

    # lunar starts on CPU and restores the entire backend state after each case.
    if request.param == "gpu":
        lunar.use_gpu(warmup=False)
    assert backend.get_device() == request.param
    assert backend.DTYPE == backend.xp.float64
    assert backend.is_grad_enabled()
    assert not backend.MIXED_PRECISION
    return backend
