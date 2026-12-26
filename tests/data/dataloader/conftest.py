"""One fixture that runs the same dataset, collate and loader cases on CPU and GPU."""

import pytest

from lunarlearn.core.backend import backend


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request, lunar):
    """Activate CPU in float64 or GPU in float32 and return the name of the device."""
    if request.param == "gpu":
        request.getfixturevalue("gpu")
        backend.use_gpu()
        backend.set_dtype("float32")
    return request.param
