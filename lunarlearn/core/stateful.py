class Stateful:
    """Base for Tensor, Parameter, Module, BaseLayer, optimizers, schedulers, and regularizers.

    Exposes `state_dict`, `load_state_dict`, `get_config`, and `from_config` hooks.
    """

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def get_config(self):
        return {}

    @classmethod
    def from_config(cls, cfg):
        return cls(**cfg)