"""CPU torch references for optimizers absent from torch.optim."""

import math

import torch


class _MomentReference:
    def __init__(self, params, *, lr, betas, eps):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.state = {p: (0, torch.zeros_like(p), torch.zeros_like(p)) for p in params}

    @torch.no_grad()
    def step(self):
        """Advance each parameter with a gradient by one local step."""
        b1, b2 = self.betas
        for p, (t, m, v) in self.state.items():
            if p.grad is None:
                continue
            t += 1
            m.lerp_(p.grad, 1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            self.state[p] = t, m, v
            p.sub_(self._delta(p, t, m, v))


class AdaBoundReference(_MomentReference):
    """Luo et al., arXiv:1902.09843, Luolc/AdaBound (adabound/adabound.py).

    At constant lr the final rate needs no scheduler rescaling.
    """

    def __init__(self, params, *, lr, final_lr=0.1, gamma=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.final_lr, self.gamma = final_lr, gamma

    def _delta(self, p, t, m, v):
        b1, b2 = self.betas
        scale = self.lr * math.sqrt(1 - b2**t) / (1 - b1**t)
        rate = scale / (v.sqrt() + self.eps)
        lower = self.final_lr * (1 - 1 / (self.gamma * t + 1))
        upper = self.final_lr * (1 + 1 / (self.gamma * t))
        return rate.clamp(lower, upper) * m


class LAMBReference(_MomentReference):
    """You et al., arXiv:1904.00962, tensorflow_addons/optimizers/lamb.py.

    Use identity scaling of the weight norm. D-063 decay is tested separately.
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.999), eps=1e-6):
        super().__init__(params, lr=lr, betas=betas, eps=eps)

    def _delta(self, p, t, m, v):
        b1, b2 = self.betas
        direction = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + self.eps)
        w_norm, u_norm = torch.linalg.vector_norm(p), torch.linalg.vector_norm(direction)
        ratio = w_norm / u_norm if w_norm > 0 and u_norm > 0 else 1.0
        return self.lr * ratio * direction
