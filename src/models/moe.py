"""Mixture-of-Experts FFN layer: router, experts, actual token dispatch,
and a Switch-style load-balancing auxiliary loss.

Implements the FFN interface used by src/models/transformer.py:
forward(x) -> (output, aux_loss), so it can be swapped in for DenseFFN
without changing the rest of the model.

Design choices (documented here since the spec leaves them open):
- Combine weights: the raw softmax router probability of each selected
  expert is used directly as its combine weight (Switch Transformer /
  GShard convention) — NOT renormalized to sum to 1 across the top-k
  selection. This keeps the router's confidence directly reflected in the
  output magnitude and preserves the gradient signal through the router
  that the literature relies on.
- Load-balancing loss (Switch-style, generalized to top-k): for each
  expert e, f_e = (fraction of the T*k total token-to-expert assignment
  slots that went to e), P_e = (mean full-softmax probability assigned to
  e across all T tokens, NOT just the selected ones). aux_loss =
  num_routed_experts * sum_e(f_e * P_e). This reduces to the standard
  Switch Transformer formula when top_k=1. The caller (the training loop)
  is responsible for scaling by lambda_aux and logging both terms
  separately, per the spec.
- Shared experts (for the "shared + routed" variant) are always active,
  contribute their output unconditionally, and are excluded entirely from
  the router and the aux loss computation, per the spec.
- No capacity factor, no token dropping: every token-to-expert assignment
  selected by the router is processed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A single expert: the same two-layer MLP shape as DenseFFN, without
    the FFN-interface's (output, aux_loss) tuple — MoEFFN handles aux_loss."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class Router(nn.Module):
    """Computes per-token logits over the routed experts."""

    def __init__(self, d_model: int, num_experts: int):
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


class MoEFFN(nn.Module):
    """Mixture-of-Experts FFN with real per-expert token dispatch.

    Args:
        d_model: model hidden size.
        d_ff_expert: hidden size of each routed (and shared) expert's MLP.
        num_routed_experts: number of experts the router chooses among.
        top_k: number of routed experts activated per token.
        num_shared_experts: experts that are always active for every token,
            excluded from routing and from the aux loss (0 for plain MoE).
        dropout: dropout applied inside each expert's MLP.
    """

    def __init__(
        self,
        d_model: int,
        d_ff_expert: int,
        num_routed_experts: int,
        top_k: int,
        num_shared_experts: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if top_k < 1 or top_k > num_routed_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, num_routed_experts ({num_routed_experts})]")

        self.d_model = d_model
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        self.router = Router(d_model, num_routed_experts)
        self.routed_experts = nn.ModuleList(
            [Expert(d_model, d_ff_expert, dropout) for _ in range(num_routed_experts)]
        )
        self.shared_experts = (
            nn.ModuleList([Expert(d_model, d_ff_expert, dropout) for _ in range(num_shared_experts)])
            if num_shared_experts > 0
            else None
        )

        # Populated by the most recent forward() call, for expert-utilization
        # logging (Milestone 2.5) without needing a second forward pass.
        self.last_assignment_counts: torch.Tensor | None = None  # (num_routed_experts,)
        self.last_mean_router_probs: torch.Tensor | None = None  # (num_routed_experts,)

    def forward(self, x: torch.Tensor):
        batch, seq_len, d_model = x.shape
        flat = x.reshape(-1, d_model)  # (T, d_model), T = batch * seq_len
        num_tokens = flat.shape[0]

        logits = self.router(flat)                       # (T, E)
        probs = F.softmax(logits, dim=-1)                 # (T, E)
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)  # (T, k) each

        output = torch.zeros_like(flat)

        for expert_id, expert in enumerate(self.routed_experts):
            # Dynamic per-expert token group: gather only the tokens actually
            # routed to this expert (across any of its k slots), run the
            # expert on exactly that group, then scatter-add the weighted
            # result back. No token is dropped and no expert processes a
            # token it was not assigned.
            slot_mask = topk_indices == expert_id             # (T, k) bool
            if not slot_mask.any():
                continue
            token_idx, slot_idx = slot_mask.nonzero(as_tuple=True)
            expert_input = flat.index_select(0, token_idx)     # (n_e, d_model)
            expert_output = expert(expert_input)                # (n_e, d_model)
            weights = topk_weights[token_idx, slot_idx].unsqueeze(-1)  # (n_e, 1)
            output.index_add_(0, token_idx, expert_output * weights)

        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                output = output + shared_expert(flat)

        output = output.reshape(batch, seq_len, d_model)

        aux_loss, assignment_counts, mean_probs = self._load_balancing_loss(probs, topk_indices, num_tokens)
        self.last_assignment_counts = assignment_counts.detach()
        self.last_mean_router_probs = mean_probs.detach()

        return output, aux_loss

    def _load_balancing_loss(self, probs: torch.Tensor, topk_indices: torch.Tensor, num_tokens: int):
        """Switch-style load-balancing loss, generalized to top-k (see module docstring)."""
        num_experts = self.num_routed_experts
        k = self.top_k

        flat_assignments = topk_indices.reshape(-1)  # (T * k,)
        assignment_counts = torch.zeros(num_experts, device=probs.device, dtype=probs.dtype)
        assignment_counts.scatter_add_(0, flat_assignments, torch.ones_like(flat_assignments, dtype=probs.dtype))

        f = assignment_counts / (num_tokens * k)   # fraction of assignment slots per expert
        mean_probs = probs.mean(dim=0)             # (E,) mean full-softmax prob per expert

        aux_loss = num_experts * torch.sum(f * mean_probs)
        return aux_loss, assignment_counts, mean_probs


def moe_ffn_factory(
    d_model: int,
    d_ff_expert: int,
    num_routed_experts: int,
    top_k: int,
    num_shared_experts: int = 0,
    dropout: float = 0.0,
):
    """Zero-arg factory producing fresh MoEFFN instances, for DecoderOnlyTransformer's ffn_factory."""
    return lambda: MoEFFN(
        d_model=d_model,
        d_ff_expert=d_ff_expert,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        num_shared_experts=num_shared_experts,
        dropout=dropout,
    )


def matched_expert_d_ff(dense_d_ff: int, top_k: int, round_to: int = 8) -> int:
    """Compute the per-expert hidden dim so that top_k active experts have
    ~the same active-parameter count as one dense FFN of hidden dim dense_d_ff.

    Both dense FFN and each expert share the same 2-layer-MLP shape
    (params ~ 2 * d_model * d_ff), so matching active params reduces to:
        top_k * d_ff_expert ~= dense_d_ff  =>  d_ff_expert ~= dense_d_ff / top_k
    """
    raw = dense_d_ff / top_k
    return max(round_to, round(raw / round_to) * round_to)


def total_matched_expert_d_ff(dense_d_ff: int, num_experts: int, round_to: int = 8) -> int:
    """Compute the per-expert hidden dim so that `num_experts` experts together
    have ~the same TOTAL parameter count as one dense FFN (used for MoE
    configs 2-4, which must keep total params comparable, not active params).
    """
    raw = dense_d_ff / num_experts
    return max(round_to, round(raw / round_to) * round_to)
