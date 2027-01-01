import pytest


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(lunar, request):
    if request.param == "gpu":
        request.getfixturevalue("gpu")
        lunar.use_gpu(warmup=False)
    return request.param
