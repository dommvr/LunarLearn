from lunarlearn.nn.regularizers.base_regularizer import _BIAS_NAMES

from ._common import _freeze_base


def apply_bitfit(model):
    """Train only bias terms as in BitFit (Ben Zaken et al., 2021).

    Return the same Module with unchanged input and output shapes. Raises
    RuntimeError before initialization or ValueError if already applied
    or if no bias (including attention and recurrent offsets) exists.

    BitFit also trains the task head. Here only its biases are trainable.
    To train the full head, call model.<head>.unfreeze() on the base model.
    A FreezeManager policy with freeze_until or unfreeze_at on a module
    also unfreezes its base weights when the policy takes effect.
    """
    with _freeze_base(model, "BitFit") as named:
        biases = [p for name, p in named if name.rsplit(".", 1)[-1] in _BIAS_NAMES]
        if not biases:
            raise ValueError("BitFit requires a model with at least one bias")
    for p in biases:
        p.frozen = False
    return model
