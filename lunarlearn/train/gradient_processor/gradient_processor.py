import lunarlearn.core.backend.backend as backend
import math



class GradientProcessor:
    """Prepare accumulated gradients for one optimizer update.

    Args:
        options (dict): Missing values and None select the defaults.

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
              of the mean parameter gradient norm.

    Raises:
        ValueError: If nan_inf_policy is unknown.
    """
    def __init__(self, options: dict):
        self.options = options
        self.accum_step = 0
        self.optimizer_steps = 0
        self.nan_inf_policy = self._option("nan_inf_policy", "skip")
        if self.nan_inf_policy not in ("skip", "zero", "warn"):
            raise ValueError(f"nan_inf_policy must be 'skip', 'zero' or 'warn', got {self.nan_inf_policy!r}")
        self.noise_std = self._option("grad_noise_std", 0.0)
        self.noise_decay = self._option("grad_noise_decay", 0.999)
        self.ema_decay = self._option("grad_ema_decay", 0.9)
        self.grad_norm_ema = None
        self.grad_norm_var = 0.0  # for adaptive diagnostics

    # ---------------------------------------------------------------------
    # --- State and accumulation tracking ---
    # ---------------------------------------------------------------------
    def _option(self, name, default=None):
        value = self.options.get(name)
        return default if value is None else value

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
        """Detect NaN/Inf gradients."""
        return any(not backend.get_array_module(g).isfinite(g).all() for g in gradients)

    def _handle_invalid(self, gradients):
        """Handle invalid gradients according to policy."""
        xp = backend.xp
        policy = self.nan_inf_policy
        if policy == "zero":
            for grad in gradients:
                grad[~xp.isfinite(grad)] = 0.0
            print("Invalid gradients zeroed.")
        elif policy == "skip":
            print("NaN/Inf gradients detected — skipping optimizer step.")
        elif policy == "warn":
            print("Warning: NaN/Inf gradients detected.")

    # ---------------------------------------------------------------------
    # --- Gradient norm tracking (EMA) ---
    # ---------------------------------------------------------------------
    def _update_grad_norm_stats(self, model):
        """Track gradient norm with EMA for diagnostics."""
        xp = backend.xp
        total_norm = 0.0
        count = 0

        for param_desc in model.parameters(with_layer=True):
            p = param_desc["param"]
            if p.grad is not None:
                norm = float(xp.sqrt(xp.sum(p.grad.astype(backend.DTYPE) ** 2)))
                total_norm += norm
                count += 1

        if count == 0:
            return

        avg_norm = total_norm / count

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
    def _add_gradient_noise(self, model):
        """
        Inject Gaussian noise into gradients for better exploration.
        Noise std decays over time: std_t = base_std * (decay ^ step)
        """
        xp = backend.xp
        if self.noise_std <= 0:
            return

        step_factor = self.noise_decay ** self.optimizer_steps
        noise_level = self.noise_std * step_factor

        for param_desc in model.parameters(with_layer=True):
            p = param_desc["param"]
            if p.grad is not None:
                noise = xp.random.normal(0, noise_level, size=p.grad.shape).astype(p.grad.dtype)
                p.grad += noise

    # ---------------------------------------------------------------------
    # --- Core processing logic ---
    # ---------------------------------------------------------------------
    def process(self, model):
        """Process one full or partial group after loss unscaling.

        Average over actual backward calls, handle NaN/Inf, centralize, clip
        globally, per parameter and by value, add noise, then update statistics.
        The group counter resets on acceptance and rejection.

        Args:
            model (Module): Model with accumulated gradients of any shape.

        Returns:
            bool: True to step the optimizer. On False the caller must clear
            the rejected gradients before starting another group.
        """
        xp = backend.xp
        count = self.accum_step
        self.reset()
        if not count:
            return False

        active = [p for p in model.parameters() if p.grad is not None]
        # Keep the original sums intact until the skip decision is known.
        averages = [p.grad / count if count > 1 else p.grad for p in active]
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
                    p.grad -= xp.mean(p.grad, axis=axes, keepdims=True)

        # --- 2. Clip by global norm ---
        clip_norm = self._option("clip_norm")
        if clip_norm is not None:
            total_norm = xp.sqrt(sum(
                float(xp.sum(p.grad.astype(backend.DTYPE) ** 2))
                for p in active
            ))
            clip_coef = clip_norm / (total_norm + 1e-6)
            if clip_coef < 1:
                for p in active:
                    p.grad *= clip_coef

        # --- 3. Clip by per-parameter norm ---
        clip_layer = self._option("clip_norm_per_layer")
        if clip_layer is not None:
            for p in active:
                norm = xp.linalg.norm(p.grad)
                clip_coef = clip_layer / (norm + 1e-6)
                if clip_coef < 1:
                    p.grad *= clip_coef

        # --- 4. Clip by absolute value ---
        clip_val = self._option("clip_value")
        if clip_val is not None:
            for p in active:
                p.grad = xp.clip(p.grad, -clip_val, clip_val)

        # --- 5. Add gradient noise (optional) ---
        self._add_gradient_noise(model)

        self.optimizer_steps += 1
        self._update_grad_norm_stats(model)
        return True
