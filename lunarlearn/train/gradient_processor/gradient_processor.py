from numbers import Real
import lunarlearn.core.backend.backend as backend
from lunarlearn.amp.loss_scaler import _all_finite, _parameters_with_grad, _read_scalars
import math

import numpy as np


class GradientProcessor:
    """Prepare accumulated gradients for one optimizer update.

    Args:
        options (dict): Options are read at use time. Missing values and
            None select the defaults.

            - accumulation_steps (int, 1): backward calls per full group.
            - nan_inf_policy (str, "skip"): "skip" rejects the group without
              changing gradients, "zero" replaces nonfinite entries with zero,
              and "warn" reports them and continues without replacing them.
            - centralize (bool, False): subtract the mean over all axes except
              the first for gradients with at least two dimensions.
            - clip_norm (float, None): maximum joint L2 norm.
            - clip_norm_per_layer (float, None): maximum L2 norm of each
              parameter separately, even within the same layer.
            - clip_value (float, None): maximum absolute element value.
              None disables each corresponding clipping operation.
            - grad_noise_std (float, 0): initial Gaussian noise standard
              deviation. Zero disables noise.
            - grad_noise_decay (float, 0.999): multiply the initial deviation
              by decay**t after t previously accepted steps.
            - grad_ema_decay (float, 0.9): weight of previous moving statistics
              of the mean parameter gradient norm. Nonfinite means are
              excluded from statistics but accepted steps still count.

    Raises:
        ValueError: If nan_inf_policy is unknown.
    """
    def __init__(self, options: dict):
        self.options = options
        self.accum_step = 0
        self.optimizer_steps = 0
        self._validate_policy()
        self.grad_norm_ema = None
        self.grad_norm_var = 0.0  # for adaptive diagnostics

    # ---------------------------------------------------------------------
    # --- State and accumulation tracking ---
    # ---------------------------------------------------------------------
    def state_dict(self):
        """Return optimizer_steps and the gradient norm EMA and variance as a dict.

        Example:
            snapshot = processor.state_dict()
        """
        return {"optimizer_steps": self.optimizer_steps, "grad_norm_ema": self.grad_norm_ema,
                "grad_norm_var": self.grad_norm_var}

    def load_state_dict(self, state):
        """Restore the step counter and norm statistics between groups.

        Args:
            state (dict): A complete snapshot from state_dict().

        Raises:
            ValueError: If fields are missing, unknown or have invalid types.

        Example:
            processor.load_state_dict(snapshot)
        """
        if not isinstance(state, dict) or state.keys() != self.state_dict().keys():
            raise ValueError("Invalid gradient_processor fields")
        steps = state["optimizer_steps"]
        if type(steps) is not int or steps < 0:
            raise ValueError(f"Invalid gradient_processor.optimizer_steps: {steps!r}")
        for key in ("grad_norm_ema", "grad_norm_var"):
            value = state[key]
            if key == "grad_norm_ema" and value is None:
                continue
            if not isinstance(value, Real):
                raise ValueError(f"Invalid gradient_processor.{key}: {value!r}")
        self.optimizer_steps = steps
        self.grad_norm_ema = state["grad_norm_ema"]
        self.grad_norm_var = state["grad_norm_var"]

    def _option(self, name, default=None):
        value = self.options.get(name)
        return default if value is None else value

    @property
    def nan_inf_policy(self):
        """Return the current policy for nonfinite gradients."""
        return self._option("nan_inf_policy", "skip")

    @property
    def noise_std(self):
        """Return the current initial noise standard deviation."""
        return self._option("grad_noise_std", 0.0)

    @property
    def noise_decay(self):
        """Return the noise decay factor per accepted step."""
        return self._option("grad_noise_decay", 0.999)

    @property
    def ema_decay(self):
        """Return the weight of previous gradient norm statistics."""
        return self._option("grad_ema_decay", 0.9)

    def _validate_policy(self):
        policy = self.nan_inf_policy
        if policy not in ("skip", "zero", "warn"):
            raise ValueError(f"nan_inf_policy must be 'skip', 'zero' or 'warn', got {policy!r}")

    def accumulate(self):
        """Record one completed backward call in the current group."""
        self.accum_step += 1

    def step_ready(self) -> bool:
        """Return whether the group is full without changing either counter."""
        return self.accum_step >= self._option("accumulation_steps", 1)

    def reset(self):
        """Reset accumulation counter."""
        self.accum_step = 0

    # ---------------------------------------------------------------------
    # --- Gradient stability checks ---
    # ---------------------------------------------------------------------
    def _detect_invalid(self, gradients):
        """Detect NaN/Inf gradients with one host read for all of them."""
        return not _all_finite(gradients)

    def _handle_invalid(self, gradients):
        """Handle invalid gradients according to policy."""
        policy = self.nan_inf_policy
        if policy == "zero":
            for grad in gradients:
                xp = backend.get_array_module(grad)
                grad[~xp.isfinite(grad)] = 0.0
            print("Invalid gradients zeroed.")
        elif policy == "skip":
            print("NaN/Inf gradients detected — skipping optimizer step.")
        elif policy == "warn":
            print("Warning: NaN/Inf gradients detected.")

    # ---------------------------------------------------------------------
    # --- Gradient norm tracking (EMA) ---
    # ---------------------------------------------------------------------
    def _squared_norms(self, active):
        """Return sum(g**2) of each parameter gradient, read from the device at once.

        The squares are computed in the master dtype, because 300**2 already
        exceeds the largest float16.
        """
        return _read_scalars([(p.grad.astype(backend.DTYPE, copy=False) ** 2).sum() for p in active])

    def _update_grad_norm_stats(self, active):
        """Track gradient norm with EMA for diagnostics."""
        if not active:
            return

        # Mean of the parameter norms, not the joint norm of all gradients.
        total_norm = 0.0
        for norm in np.sqrt(np.array(self._squared_norms(active), dtype=backend.DTYPE)).tolist():
            total_norm += norm
        avg_norm = total_norm / len(active)
        if not math.isfinite(avg_norm):
            return

        if self.grad_norm_ema is None:
            self.grad_norm_ema = avg_norm
            self.grad_norm_var = 0.0
        else:
            diff = avg_norm - self.grad_norm_ema
            self.grad_norm_ema = self.ema_decay * self.grad_norm_ema + (1 - self.ema_decay) * avg_norm
            self.grad_norm_var = self.ema_decay * self.grad_norm_var + (1 - self.ema_decay) * (diff ** 2)

        # Optional live diagnostics
        if self.optimizer_steps % 50 == 0:
            std = math.sqrt(self.grad_norm_var)
            print(f"[GradStats] EMA norm: {self.grad_norm_ema:.6f} ± {std:.6f}")

    # ---------------------------------------------------------------------
    # --- Gradient noise injection ---
    # ---------------------------------------------------------------------
    def _add_gradient_noise(self, active):
        """
        Inject Gaussian noise into gradients for better exploration.
        Noise std decays over time: std_t = base_std * (decay ^ step)
        """
        if self.noise_std <= 0:
            return

        step_factor = self.noise_decay ** self.optimizer_steps
        noise_level = self.noise_std * step_factor

        for p in active:
            xp = backend.get_array_module(p.grad)
            noise = xp.random.normal(0, noise_level, size=p.grad.shape).astype(p.grad.dtype)
            p.grad += noise

    # ---------------------------------------------------------------------
    # --- Core processing logic ---
    # ---------------------------------------------------------------------
    def process(self, model):
        """Process one full or partial group after loss unscaling.

        Average over actual backward calls, handle NaN/Inf, centralize, clip
        globally, per parameter and by value, add noise, then update statistics.
        Frozen parameters and layers are excluded from all transformations
        and diagnostics. Each gradient is processed on its own device, so a
        model may keep parameters on both CPU and GPU. The group counter
        resets on acceptance and rejection.

        Args:
            model (Module): Model with accumulated gradients of any shape.

        Returns:
            bool: True to step the optimizer. False only when "skip" rejects
            nonfinite gradients. The caller must clear the unchanged sums.

        Raises:
            RuntimeError: If no backward call was recorded with accumulate().
            ValueError: If nan_inf_policy is unknown.
        """
        self._validate_policy()
        count = self.accum_step
        if not count:
            raise RuntimeError("Call accumulate() after each backward() before calling process().")
        self.reset()

        active = list(_parameters_with_grad(model))
        # Keep the original sums intact until the skip decision is known.
        # Dividing a NumPy scalar array gives a NumPy number, which asarray turns back into an array.
        averages = [backend.get_array_module(p.grad).asarray(p.grad / count) if count > 1 else p.grad for p in active]
        if self._detect_invalid(averages):
            self._handle_invalid(averages)
            if self.nan_inf_policy == "skip":
                return False
        for p, grad in zip(active, averages, strict=True):
            p.grad = grad

        # --- 1. Gradient centralization ---
        if self._option("centralize", False):
            for p in active:
                if p.grad.ndim > 1:
                    axes = tuple(range(1, p.grad.ndim))
                    p.grad -= p.grad.mean(axis=axes, keepdims=True)

        # --- 2. Clip by global norm ---
        clip_norm = self._option("clip_norm")
        if clip_norm is not None:
            total_norm = np.sqrt(sum(self._squared_norms(active)))
            clip_coef = clip_norm / (total_norm + 1e-6)
            if clip_coef < 1:
                for p in active:
                    p.grad *= clip_coef

        # --- 3. Clip by per-parameter norm ---
        clip_layer = self._option("clip_norm_per_layer")
        if clip_layer is not None:
            for p in active:
                xp = backend.get_array_module(p.grad)
                norm = xp.linalg.norm(p.grad)
                # min(c, 1) on the device replaces `if c < 1`, which would read c on the host.
                # fmin ignores NaN, so a NaN norm leaves the gradient unscaled.
                p.grad *= xp.fmin(clip_layer / (norm + 1e-6), 1)

        # --- 4. Clip by absolute value ---
        clip_val = self._option("clip_value")
        if clip_val is not None:
            for p in active:
                p.grad.clip(-clip_val, clip_val, out=p.grad)

        # --- 5. Add gradient noise (optional) ---
        self._add_gradient_noise(active)

        self.optimizer_steps += 1
        self._update_grad_norm_stats(active)
        return True
