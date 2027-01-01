import numpy as np

from lunarlearn.core.backend import backend


def gradient_check(model, X, y, loss_fn, epsilon=1e-5, tolerance=1e-7, num_checks=10):
    """Compare master gradients with central differences in evaluation mode.

    Use float64 and a deterministic, differentiable loss. The check restores
    weights, parameter gradients and each module's training flag on exit.
    Skip frozen parameters and those with requires_grad=False. A layer's
    frozen flag alone does not exclude its weights. Missing gradients of
    trainable weights count as zero.
    If X requires gradients, its gradient is not restored.

    A finite gradient passes if its relative error is within tolerance or
    its absolute error is at most 10 * eps * max(1, abs(L)) / epsilon,
    where L is the initial loss and eps is float64 machine epsilon.

    Args:
        model (Module): Maps the input batch to predictions.
        X (Tensor): Input batch of shape (B, ...).
        y (Tensor): Matching targets of shape (B, ...).
        loss_fn (callable): Maps (predictions, y) to a scalar Tensor.
        epsilon (float): Perturbation in each direction, default 1e-5.
        tolerance (float): Maximum relative error, default 1e-7.
        num_checks (int): Random entries per parameter, default 10.

    Returns:
        bool: True if every sampled gradient passes the comparison.

    Raises:
        ValueError: If epsilon or num_checks is not positive.
    """
    if epsilon <= 0 or num_checks <= 0:
        raise ValueError(f"Expected positive epsilon and num_checks, got {epsilon} and {num_checks}")

    modes = [(module, module.training) for module in model.modules()]
    gradients = []
    try:
        model.eval()
        with backend.enabled_grad():
            # The first forward may create parameters lazily.
            loss = loss_fn(model(X), y)
            initial_loss = loss.data.item()
            if not np.isfinite(initial_loss):
                return False
            # Each rounded loss contributes error of order eps * |L| to the
            # numerator. Dividing by 2 * epsilon amplifies it for small steps.
            roundoff = 10 * np.finfo(np.float64).eps * max(1, abs(initial_loss)) / epsilon
            gradients = [(p, p.grad) for _, p in model.named_parameters()]
            model.zero_grad()
            loss.backward()

        with backend.no_grad():
            for param, _ in gradients:
                if not param.requires_grad or param.frozen:
                    continue
                for _ in range(num_checks):
                    idx = tuple(np.random.randint(s) for s in param.shape)
                    old_val = param.data[idx].item()
                    try:
                        param.data[idx] = old_val + epsilon
                        loss_plus = loss_fn(model(X), y).data.item()
                        param.data[idx] = old_val - epsilon
                        loss_minus = loss_fn(model(X), y).data.item()
                    finally:
                        param.data[idx] = old_val

                    g_num = (loss_plus - loss_minus) / (2 * epsilon)
                    g_anal = 0.0 if param.grad is None else param.grad[idx].item()
                    error = abs(g_num - g_anal)
                    rel_error = error / max(1e-8, abs(g_num) + abs(g_anal))
                    if not np.isfinite(rel_error) or (rel_error > tolerance and error > roundoff):
                        return False
        return True
    finally:
        for param, grad in gradients:
            param.grad = grad
        for module, training in modes:
            module.training = training
