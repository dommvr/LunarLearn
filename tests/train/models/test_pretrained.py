from inspect import Parameter, getmembers, isclass, signature

import pytest

from lunarlearn.nn.layers import BatchNorm2D
from lunarlearn.nn.resblocks import BasicResBlock
from lunarlearn.train.models import nlp, segmentation, vision

_MODELS_WITH_PRETRAINED = [
    model
    for package in (nlp, segmentation, vision)
    for _, model in getmembers(package, isclass)
    if "pretrained" in signature(model).parameters
]

_REQUIRED_ARGUMENTS = {
    "activation": "relu",
    "block": BasicResBlock,
    "d_model": 32,
    "depth": 1,
    "depths": [1, 1],
    "filters": 8,
    "group_width": 8,
    "final_activation": None,
    "layers": [1, 1, 1, 1],
    "mode": "transpose",
    "n_heads": 2,
    "n_layers": 1,
    "norm_layer": BatchNorm2D,
    "num_classes": 2,
    "patch_size": 4,
    "stem": True,
    "vocab_size": 16,
    "widths": [8, 16],
}


@pytest.mark.parametrize("model", _MODELS_WITH_PRETRAINED, ids=lambda model: model.__name__)
def test_pretrained_weights_are_unavailable(model):
    kwargs = {
        name: _REQUIRED_ARGUMENTS[name]
        for name, parameter in signature(model).parameters.items()
        if parameter.default is Parameter.empty
        and parameter.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    }

    with pytest.raises(NotImplementedError) as error:
        model(pretrained=True, **kwargs)

    assert str(error.value) == f"Pretrained weights are not available for {model.__name__} yet."
