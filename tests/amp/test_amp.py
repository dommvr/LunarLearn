"""Runtime settings for the AMP loss scaler."""


def test_loss_scaler_uses_initial_scale_at_first_access(lunar):
    from lunarlearn.amp.amp import _AmpState
    from lunarlearn.core.backend import backend

    backend.set_scaling_factor(128)
    state = _AmpState()
    backend.set_scaling_factor(512)

    scaler = state.scaler
    assert scaler.scale == 512

    backend.set_scaling_factor(256)
    assert state.scaler is scaler
    assert state.scaler.scale == 512
