from lunarlearn.nn.layers.rmsnorm import RMSNorm


def _make_norm(norm, d_model):
    """Normalize each token over its last dimension."""
    if isinstance(norm, type) and issubclass(norm, RMSNorm):
        return norm(normalize_shape=d_model)
    return norm(axis=-1)
