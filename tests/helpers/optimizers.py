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

    Betas retain past moments. Only the scheduled group rate rescales bounds.
    """

    def __init__(self, params, *, lr, final_lr=0.1, gamma=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.final_lr, self.gamma = final_lr, gamma
        self.base_lr = lr
        self.layer_scale = 1.0

    def _delta(self, p, t, m, v):
        b1, b2 = self.betas
        scale = self.lr * self.layer_scale * math.sqrt(1 - b2**t) / (1 - b1**t)
        rate = scale / (v.sqrt() + self.eps)
        final = self.final_lr * self.lr / self.base_lr
        lower = final * (1 - 1 / (self.gamma * t + 1))
        upper = final * (1 + 1 / (self.gamma * t))
        return rate.clamp(lower, upper) * m


class LAMBReference(_MomentReference):
    """You et al., arXiv:1904.00962, tensorflow_addons/optimizers/lamb.py.

    Betas retain past moments. Unlike TFA's global iterations, use a local
    count (D-063). Include decay in the trust ratio (algorithm 2, D-108).
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0):
        self.weight_decay = weight_decay
        super().__init__(params, lr=lr, betas=betas, eps=eps)

    def _delta(self, p, t, m, v):
        b1, b2 = self.betas
        direction = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + self.eps)
        direction += self.weight_decay * p
        w_norm, u_norm = torch.linalg.vector_norm(p), torch.linalg.vector_norm(direction)
        ratio = w_norm / u_norm if w_norm > 0 and u_norm > 0 else 1.0
        return self.lr * ratio * direction


class QHAdamReference(_MomentReference):
    """Ma & Yarats, arXiv:1810.06801, facebookresearch/qhoptim (pyt/qhadam.py).

    Betas are retention factors. Normalize both EMAs before interpolation.
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.999), nus=(0.7, 1.0), eps=1e-8, weight_decay=0):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.nus, self.weight_decay = nus, weight_decay

    def _delta(self, p, t, m, v):
        b1, b2 = self.betas
        mean = p.grad.lerp(m / (1 - b1**t), self.nus[0])
        square = p.grad.square().lerp(v / (1 - b2**t), self.nus[1])
        return self.lr * (mean / (square.sqrt() + self.eps) + self.weight_decay * p)


class AdanReference:
    """Xie et al., arXiv:2208.06677, sail-sg/Adan (adan.py, no_prox).

    Code betas retain history, i.e. 1 minus each paper beta (0.92 vs 0.08).
    """

    def __init__(self, params, *, lr, betas=(0.98, 0.92, 0.99), eps=1e-8, weight_decay=0):
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.state = {p: (0, None, [torch.zeros_like(p) for _ in betas]) for p in params}

    @torch.no_grad()
    def step(self):
        """Correct all three averages using the local update count."""
        b2 = self.betas[1]
        for p, (t, previous, moments) in self.state.items():
            g = p.grad
            if g is None:
                continue
            diff = g - (g if previous is None else previous)
            samples = (g, diff, (g + b2 * diff).square())
            corrected = []
            for moment, sample, beta in zip(moments, samples, self.betas, strict=True):
                moment.lerp_(sample, 1 - beta)
                corrected.append(moment / (1 - beta ** (t + 1)))
            m, d, s = corrected
            p.mul_(1 - self.lr * self.wd).addcdiv_(m + b2 * d, s.sqrt() + self.eps, value=-self.lr)
            self.state[p] = t + 1, g.clone(), moments


class LionReference:
    """Chen et al., arXiv:2302.06675, google/automl/lion/lion_pytorch.py.

    Beta1 retains history for the sign only, beta2 for the stored momentum.
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.99)):
        self.lr, self.betas = lr, betas
        self.momentum = {p: torch.zeros_like(p) for p in params}

    @torch.no_grad()
    def step(self):
        """Take a sign step and independently update momentum."""
        b1, b2 = self.betas
        for p, m in self.momentum.items():
            if p.grad is not None:
                p.add_(m.lerp(p.grad, 1 - b1).sign(), alpha=-self.lr)
                m.lerp_(p.grad, 1 - b2)


class AdaNormReference:
    """Dubey et al., arXiv:2210.06364, Alg. 2, shivram1987/AdaNorm.

    Betas retain moments and gamma retains the L2 norm history. Only the
    first moment sees the corrected gradient.
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.999), eps=1e-8, gamma=0.95, bias_correction=True):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.gamma, self.correct = gamma, bias_correction
        self.state = {p: (0, 0., torch.zeros_like(p), torch.zeros_like(p)) for p in params}

    @torch.no_grad()
    def step(self):
        """Raise small nonzero norms to the running average."""
        b1, b2 = self.betas
        for p, (t, history, m, v) in self.state.items():
            g = p.grad
            if g is None:
                continue
            norm = torch.linalg.vector_norm(g)
            history = self.gamma * history + (1 - self.gamma) * norm
            sample = g * (history / norm) if 0 < norm < history else g
            m.lerp_(sample, 1 - b1)
            v.lerp_(g.square(), 1 - b2)
            t += 1
            self.state[p] = t, history, m, v
            mean, square = (m / (1 - b1**t), v / (1 - b2**t)) if self.correct else (m, v)
            p.addcdiv_(mean, square.sqrt() + self.eps, value=-self.lr)


class RangerReference:
    """RAdam (torch.optim, D-072) with Zhang et al. Lookahead, arXiv:1907.08610.

    For Ranger21 use its exposed subset of Wright & Demeure, arXiv:2106.13731,
    lessw2020/Ranger21 (ranger21.py). Use D-063 decay and the selected Adam
    or RAdam core. Betas and ema_decay are retention factors.
    """

    def __init__(self, params, *, lr, betas=(0.9, 0.999), eps=1e-8, k=6, alpha=0.5,
                 weight_decay=0, use_gc=False, use_radam=True, use_norm_loss=False,
                 clip_value=None, clip_norm=None, ema_decay=None, unit_axes=None):
        core = torch.optim.RAdam if use_radam else torch.optim.Adam
        self.core = core(params, lr=lr, betas=betas, eps=eps)
        self.k, self.alpha, self.decay = k, alpha, lr * weight_decay
        self.unit_axes = unit_axes or {}
        self.gc, self.norm_loss = use_gc, use_norm_loss
        self.clip_value, self.clip_norm = clip_value, clip_norm
        self.ema_decay = ema_decay
        self.slow = {p: p.detach().clone() for p in params}
        self.ema = {p: p.detach().clone() for p in params}

    def _unit_stat(self, p, values, reduction):
        # Put output units first, then flatten each filter like a row of a
        # torch weight matrix. D-110 includes both trailing axes for 3D.
        axes = self.unit_axes.get(p, (0,))
        front = tuple(range(len(axes)))
        ordered = values.movedim(axes, front)
        rows = ordered.flatten(start_dim=len(axes))
        result = reduction(rows, dim=-1)
        broadcast = result.shape + (1,) * (values.ndim - len(axes))
        return result.reshape(broadcast).movedim(front, axes)

    @torch.no_grad()
    def step(self):
        """Prepare gradients, take a fast step, then synchronize and average."""
        for p in self.slow:
            g = p.grad
            if g is None:
                continue
            if self.gc and g.ndim > 1:
                g = g - self._unit_stat(p, g, torch.mean)
            if self.clip_value is not None:
                g = g.clamp(-self.clip_value, self.clip_value)
            p.grad = g
            if self.clip_norm is not None:
                torch.nn.utils.clip_grad_norm_([p], self.clip_norm)
            p.mul_(1 - self.decay)
            if self.norm_loss:
                # Official norm loss uses a per-unit penalty with lambda=1e-4.
                norm = self._unit_stat(p, p, torch.linalg.vector_norm) if p.ndim > 1 else p.norm()
                penalty = 2e-4 * (1 - (norm + self.core.param_groups[0]["eps"]).reciprocal())
                p.mul_(1 - self.core.param_groups[0]["lr"] * penalty)
        self.core.step()
        for p, slow in self.slow.items():
            if p.grad is None:
                continue
            if int(self.core.state[p]["step"]) % self.k == 0:
                slow.lerp_(p, self.alpha)
                p.copy_(slow)
            if self.ema_decay is not None:
                self.ema[p].lerp_(p, 1 - self.ema_decay)


class SophiaReference(_MomentReference):
    """Liu et al., arXiv:2305.14342, Eq. 6 in the equivalent +/-rho form.

    Use the supplied gradient as a batch-of-one sample. H is LunarLearn's
    scalar curvature approximation, not a Hutchinson Hessian estimate.
    """

    def __init__(self, params, *, lr, betas=(0.965, 0.99), eps=1e-8, rho=0.04, mode="G"):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.rho, self.mode = rho, mode

    def _delta(self, p, t, m, v):
        h = v if self.mode == "G" else v.mean()
        return self.lr * (m / h.clamp_min(self.eps)).clamp(-self.rho, self.rho)


class ShampooReference:
    """Gupta et al., arXiv:1802.09568, Algorithm 2, with norm grafting.

    Accumulate one regularized Gram matrix per mode. Between refreshes
    reuse the last inverse roots, starting with the identity. Grafting
    borrows only the length of the SGD or bias-corrected Adam update.
    """

    def __init__(self, params, *, lr, eps, freq=1, graft="sgd", betas=(0.9, 0.999)):
        self.lr, self.eps, self.freq = lr, eps, freq
        self.steps = dict.fromkeys(params, 0)
        self.roots = {p: [torch.eye(n, dtype=p.dtype) for n in p.shape] for p in params}
        self.grams = {p: [eps * eye for eye in roots] for p, roots in self.roots.items()}
        self.deltas = {p: torch.zeros_like(p) for p in params}
        self.adam = torch.optim.Adam(self.deltas.values(), lr=1., betas=betas, eps=eps) if graft == "adam" else None

    @torch.no_grad()
    def step(self):
        """Apply each inverse root along its own axis of the gradient."""
        if self.adam:
            for p, delta in self.deltas.items():
                delta.zero_()
                delta.grad = p.grad
            self.adam.step()
        for p, g_matrices in self.grams.items():
            if p.grad is None:
                continue
            # With no modes, use the signed graft, including Adam momentum.
            if p.ndim == 0:
                p.add_(self.deltas[p] if self.adam else -p.grad, alpha=self.lr)
                continue
            self.steps[p] += 1
            direction = p.grad
            for axis, gram in enumerate(g_matrices):
                rows = p.grad.movedim(axis, 0).reshape(p.size(axis), -1)
                gram.addmm_(rows, rows.T)
                if self.steps[p] % self.freq == 0:
                    values, basis = torch.linalg.eigh(gram)
                    self.roots[p][axis] = (basis * values.pow(-0.5 / p.ndim)) @ basis.T
                root = self.roots[p][axis]
                direction = (direction.movedim(axis, -1) @ root).movedim(-1, axis)
            length = (self.deltas[p] if self.adam else p.grad).norm()
            p.sub_(self.lr * length * direction / (direction.norm() + self.eps))
