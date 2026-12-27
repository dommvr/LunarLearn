"""BitFit selects offsets by their role, including the recurrent gates."""

import numpy as np
import pytest

from lunarlearn.core import Tensor
from lunarlearn.nn.layers import Dense, GRUCell, LSTMCell, RNNCell
from lunarlearn.nn.transformer import MultiHeadAttention
from lunarlearn.train.finetuning import apply_bitfit


@pytest.mark.parametrize("cell, names", [
    (RNNCell, {"bxh", "bhh"}),
    (GRUCell, {f"b{gate}_{source}" for gate in "zrh" for source in ("ih", "hh")}),
    (LSTMCell, {f"{prefix}b{gate}" for gate in "ifog" for prefix in ("", "u")}),
])
@pytest.mark.xfail(strict=True, reason="K-925")
def test_recurrent(lunar, cell, names):
    model = cell(4)
    h = Tensor(np.ones((2, 4)))
    model(Tensor(np.ones((2, 3))), (h, h) if cell is LSTMCell else h)
    apply_bitfit(model)
    assert {name for name, p in model.named_parameters() if p.requires_grad and not p.frozen} == names


@pytest.mark.xfail(strict=True, reason="K-925")
def test_attention_offsets(lunar):
    model = MultiHeadAttention(8, 2, bias=True)
    model(Tensor(np.random.randn(2, 3, 8)))
    apply_bitfit(model)
    assert {n for n, p in model.named_parameters() if p.requires_grad and not p.frozen} == {"bq", "bk", "bv", "bo"}


@pytest.mark.xfail(strict=True, reason="K-979")
def test_no_bias(lunar):
    layer = Dense(3, bias=False)
    layer(Tensor(np.ones((2, 5))))
    with pytest.raises(ValueError):
        apply_bitfit(layer)
