import lunarlearn.core.backend.backend as backend
from lunarlearn.nn.optim.schedulers.base_scheduler import BaseScheduler


class FixedStep(BaseScheduler):

    def __init__(self, target, attr_name: str, milestone, decay_rate):
        super().__init__(target, attr_name, mode='epoch')
        self.milestone = milestone
        self.decay_rate = decay_rate

    def step(self, step=None):
        xp = backend.xp
        epoch = super().step(step)
        base_value = self.initial_value
        new_value = base_value * (1/(1+self.decay_rate*xp.floor(epoch/self.milestone)))

        super().set_new_value(new_value)