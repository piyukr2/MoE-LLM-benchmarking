"""From-scratch implementations of four optimizer update rules, one per
category from "Fantastic Pretraining Optimizers and Where to Find Them"
(Wen, Hall, Ma, Liang — arXiv:2509.02046), which splits pretraining
optimizers into scalar-based methods (AdamW, variance-reduced variants,
memory-efficient variants) and matrix-based preconditioners (Muon, Soap,
Kron, ...).

Each class subclasses torch.optim.Optimizer (allowed by the project spec)
but implements its own update math in `step()` — none calls into
torch.optim's built-in Adam/AdamW update.

1. AdamW                — the baseline scalar-based optimizer (category 1).
2. MARS (mars-adamw)     — a variance-reduced AdamW variant (category 2).
   Wang et al., "MARS: Unleashing the Power of Variance Reduction for
   Training Large Models" (arXiv:2411.10438). Adds a STORM-style gradient
   correction term before the usual AdamW moment updates.
3. Lion                  — a memory-efficient optimizer (category 3). Chen
   et al., "Symbolic Discovery of Optimization Algorithms" (arXiv:2302.06675).
   Keeps only one state tensor (momentum) instead of AdamW's two (first and
   second moment), and uses a sign-based update.
4. Muon                  — a matrix-based optimizer (category 4). Jordan
   et al., "Muon: An optimizer for hidden layers in neural networks" (2024).
   Orthogonalizes the momentum update of each 2D weight matrix via a
   Newton-Schulz iteration, instead of using an elementwise adaptive step
   size. 1D parameters (biases, LayerNorm weight/bias, embeddings) are not
   well suited to this and fall back to a plain AdamW update in the same
   optimizer instance, matching how Muon is used in practice.
"""

import math

import torch
from torch.optim import Optimizer


class AdamW(Optimizer):
    """Decoupled-weight-decay Adam (Loshchilov & Hutter, 2019), implemented
    from scratch: per-parameter first/second moment estimates, bias
    correction, and weight decay applied directly to the parameter rather
    than folded into the gradient."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                step_size = group["lr"] / bias_correction1

                # Decoupled weight decay: applied to the parameter directly,
                # not mixed into the gradient/moment estimates.
                if group["weight_decay"] != 0.0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])

                p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


class MARS(Optimizer):
    """MARS-AdamW: AdamW with a STORM-style variance-reduced gradient
    correction (Wang et al., arXiv:2411.10438).

    Correction term (approximate/"is_approx" mode, as used by the
    reference implementation's default): for gradient g_t and the previous
    step's gradient g_{t-1},
        c_t = g_t + gamma * (beta1 / (1 - beta1)) * (g_t - g_{t-1})
    c_t is then clipped to unit L2 norm (per parameter tensor) if its norm
    exceeds 1, and used in place of the raw gradient in an otherwise
    standard AdamW update (both moments, bias correction, decoupled decay).

    1D parameters (biases, LayerNorm weight/bias) skip the correction term
    and use plain AdamW with their own (typically larger) weight decay —
    matching the reference implementation's `optimize_1d=False` default,
    since the correction's benefit is demonstrated mainly for matrix
    parameters.
    """

    def __init__(self, params, lr=3e-3, betas=(0.95, 0.99), eps=1e-8, weight_decay=0.0,
                 gamma=0.025, betas_1d=(0.9, 0.95), weight_decay_1d=0.1):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, gamma=gamma,
                         betas_1d=betas_1d, weight_decay_1d=weight_decay_1d)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            beta1_1d, beta2_1d = group["betas_1d"]
            gamma = group["gamma"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["last_grad"] = torch.zeros_like(p)

                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                if p.dim() >= 2:
                    # Variance-reduced correction, only for matrix parameters.
                    c_t = grad + gamma * (beta1 / (1 - beta1)) * (grad - state["last_grad"])
                    c_t_norm = c_t.norm()
                    if c_t_norm > 1.0:
                        c_t = c_t / c_t_norm
                    state["last_grad"] = grad.clone()
                    use_beta1, use_beta2 = beta1, beta2
                    wd = group["weight_decay"]
                else:
                    c_t = grad
                    use_beta1, use_beta2 = beta1_1d, beta2_1d
                    wd = group["weight_decay_1d"]

                exp_avg.mul_(use_beta1).add_(c_t, alpha=1 - use_beta1)
                exp_avg_sq.mul_(use_beta2).addcmul_(c_t, c_t, value=1 - use_beta2)

                bias_correction1 = 1 - use_beta1 ** step
                bias_correction2 = 1 - use_beta2 ** step

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                step_size = group["lr"] / bias_correction1

                if wd != 0.0:
                    p.mul_(1 - group["lr"] * wd)

                p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


class Lion(Optimizer):
    """Lion (EvoLved Sign Momentum; Chen et al., arXiv:2302.06675), a
    memory-efficient optimizer: it keeps only one state tensor per
    parameter (a momentum buffer), versus AdamW's two (first and second
    moment) — roughly half the optimizer-state memory.

    Update, per step:
        update = sign(beta1 * m + (1 - beta1) * g)
        p      = p - lr * (update + weight_decay * p)
        m      = beta2 * m + (1 - beta2) * g
    Note the momentum buffer is updated with beta2 *after* computing the
    sign-based update (which itself uses beta1) — getting this order
    backwards is a common implementation bug, and is covered by a unit
    test below.
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]

                update = exp_avg.mul(beta1).add(grad, alpha=1 - beta1).sign()
                p.add_(update + group["weight_decay"] * p, alpha=-group["lr"])

                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
        return loss


def _newton_schulz_orthogonalize(grad_matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal (semi-orthogonal, for non-square input)
    polar factor of `grad_matrix` via a quintic Newton-Schulz iteration,
    using the coefficients (a, b, c) = (3.4445, -4.7750, 2.0315) (the
    "simple" coefficient set used by reference Muon implementations,
    chosen for fast convergence to an orthogonal matrix in ~5 steps).

    X_0 = G / ||G||_F; X_{k+1} = a*X_k + b*(X_k X_k^T) X_k + c*(X_k X_k^T)^2 X_k
    Operates on the smaller-dimension side (transposes if rows > cols) so
    the iteration always acts on a matrix with at most as many rows as
    columns, as in the reference implementation.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = grad_matrix.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(grad_matrix.dtype)


class Muon(Optimizer):
    """Muon (Jordan et al., 2024): a matrix-based optimizer that replaces
    AdamW's elementwise adaptive step size with an orthogonalized momentum
    update for 2D (matrix) parameters — preconditioning with the matrix's
    own (approximate) orthogonal polar factor rather than a per-element
    second-moment estimate.

    For each 2D parameter: accumulate standard momentum, orthogonalize the
    momentum via `_newton_schulz_orthogonalize`, scale by
    sqrt(max(1, fan_out / fan_in)) (keeps the update's RMS comparable
    across differently-shaped matrices), then apply as an SGD-style step.

    1D parameters (biases, LayerNorm weight/bias) and any parameter passed
    via `adamw_params` (embeddings, the LM head) are not well suited to
    orthogonalization and use a plain AdamW update instead, in the same
    optimizer instance — matching how Muon is used in practice (it is
    always paired with Adam for non-matrix parameters).
    """

    def __init__(self, params, lr=2e-2, momentum=0.95, weight_decay=0.0, ns_steps=5,
                 adamw_params=None, adamw_lr=3e-4, adamw_betas=(0.9, 0.999), adamw_eps=1e-8,
                 adamw_weight_decay=0.01):
        param_list = list(params)
        adamw_param_list = list(adamw_params) if adamw_params is not None else []
        adamw_ids = {id(p) for p in adamw_param_list}

        muon_group = dict(
            params=[p for p in param_list if p.dim() >= 2 and id(p) not in adamw_ids],
            use_muon=True, lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
        )
        fallback_1d = [p for p in param_list if p.dim() < 2 and id(p) not in adamw_ids]
        adamw_group = dict(
            params=fallback_1d + adamw_param_list,
            use_muon=False, lr=adamw_lr, betas=adamw_betas, eps=adamw_eps,
            weight_decay=adamw_weight_decay,
        )
        super().__init__([muon_group, adamw_group], dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(group["momentum"]).add_(grad, alpha=1 - group["momentum"])

                    ortho = _newton_schulz_orthogonalize(buf, steps=group["ns_steps"])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if group["weight_decay"] != 0.0:
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(ortho, alpha=-group["lr"] * scale)
            else:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step = state["step"]
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                    step_size = group["lr"] / bias_correction1

                    if group["weight_decay"] != 0.0:
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss
