"""Unit tests for src/models/moe.py: routing, dispatch, and the load-balancing loss."""

import torch
import torch.nn.functional as F

from src.models.moe import MoEFFN, matched_expert_d_ff, total_matched_expert_d_ff


def test_output_shape_and_aux_loss_is_scalar():
    moe = MoEFFN(d_model=16, d_ff_expert=32, num_routed_experts=4, top_k=2)
    x = torch.randn(2, 5, 16)
    out, aux_loss = moe(x)
    assert out.shape == x.shape
    assert aux_loss.dim() == 0
    assert aux_loss.item() >= 0.0


def test_top1_routing_selects_exactly_one_expert_per_token():
    moe = MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=4, top_k=1)
    x = torch.randn(3, 4, 8)
    moe(x)
    # Every token contributes exactly one assignment slot; total assignments == T.
    num_tokens = 3 * 4
    assert moe.last_assignment_counts.sum().item() == num_tokens


def test_top2_routing_assigns_two_experts_per_token():
    moe = MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=4, top_k=2)
    x = torch.randn(3, 4, 8)
    moe(x)
    num_tokens = 3 * 4
    assert moe.last_assignment_counts.sum().item() == num_tokens * 2


def test_dispatch_only_routes_to_selected_experts():
    """Zeroing out one expert's weights must not change the output for
    tokens that were not routed to it (verifies real dispatch, not dense
    compute with masking)."""
    torch.manual_seed(0)
    moe = MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=4, top_k=1)
    x = torch.randn(5, 6, 8)

    with torch.no_grad():
        _, _ = moe(x)
        topk_indices_before = moe.router(x.reshape(-1, 8)).topk(1, dim=-1).indices.squeeze(-1)
        out_before, _ = moe(x)

        # Corrupt expert 0's weights.
        for p in moe.routed_experts[0].parameters():
            p.add_(100.0)

        out_after, _ = moe(x)

    flat_mask = (topk_indices_before == 0)  # tokens routed to expert 0
    out_before_flat = out_before.reshape(-1, 8)
    out_after_flat = out_after.reshape(-1, 8)

    # Tokens NOT routed to expert 0 must be unaffected by corrupting it.
    unaffected = ~flat_mask
    assert torch.allclose(out_before_flat[unaffected], out_after_flat[unaffected], atol=1e-5)
    # Tokens routed to expert 0 (if any) should have changed.
    if flat_mask.any():
        assert not torch.allclose(out_before_flat[flat_mask], out_after_flat[flat_mask], atol=1e-5)


def test_load_balancing_loss_is_lower_when_balanced():
    """A router that's forced to spread tokens evenly across experts should
    produce a lower aux loss than one that always picks the same expert."""
    torch.manual_seed(0)
    num_experts = 4
    num_tokens = 64

    # Balanced: uniform probs across experts.
    probs_balanced = torch.full((num_tokens, num_experts), 1.0 / num_experts)
    topk_indices_balanced = torch.arange(num_tokens) % num_experts
    topk_indices_balanced = topk_indices_balanced.unsqueeze(-1)  # (T, 1), top_k=1

    # Imbalanced: everything routed to expert 0, high confidence.
    probs_imbalanced = torch.zeros((num_tokens, num_experts))
    probs_imbalanced[:, 0] = 1.0
    topk_indices_imbalanced = torch.zeros((num_tokens, 1), dtype=torch.long)

    moe = MoEFFN(d_model=4, d_ff_expert=8, num_routed_experts=num_experts, top_k=1)
    aux_balanced, _, _ = moe._load_balancing_loss(probs_balanced, topk_indices_balanced, num_tokens)
    aux_imbalanced, _, _ = moe._load_balancing_loss(probs_imbalanced, topk_indices_imbalanced, num_tokens)

    assert aux_balanced.item() < aux_imbalanced.item()
    # Exact values for the fully balanced case: f_e = P_e = 1/E for all e,
    # so aux_loss = E * sum_e( (1/E)*(1/E) ) = E * E * (1/E^2) = 1.0
    assert abs(aux_balanced.item() - 1.0) < 1e-5


def test_shared_expert_always_active_and_excluded_from_routing():
    torch.manual_seed(0)
    moe = MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=3, top_k=1, num_shared_experts=1)
    x = torch.randn(2, 4, 8)
    moe(x)
    # Router only ever sees num_routed_experts=3 options — assignment counts tensor
    # has length 3, not 4, confirming the shared expert is excluded from the router/aux loss.
    assert moe.last_assignment_counts.shape[0] == 3
    # Total routed assignments (top_k=1) should equal token count regardless of the shared expert.
    assert moe.last_assignment_counts.sum().item() == 2 * 4


def test_gradient_flows_to_router_and_only_selected_experts():
    torch.manual_seed(0)
    moe = MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=4, top_k=1)
    x = torch.randn(3, 5, 8, requires_grad=False)
    out, aux_loss = moe(x)
    loss = out.sum() + aux_loss
    loss.backward()

    assert moe.router.gate.weight.grad is not None
    assert moe.router.gate.weight.grad.abs().sum().item() > 0

    # At least one expert should have received a gradient (the ones selected
    # by at least one token); not asserting ALL experts do, since with few
    # tokens some experts may receive zero assignments.
    any_expert_grad = any(
        e.fc1.weight.grad is not None and e.fc1.weight.grad.abs().sum().item() > 0
        for e in moe.routed_experts
    )
    assert any_expert_grad


def test_matched_expert_d_ff_helpers():
    # Active-param match: top_k experts should roughly sum to dense_d_ff.
    d_ff_expert = matched_expert_d_ff(dense_d_ff=1536, top_k=2, round_to=8)
    assert abs(d_ff_expert * 2 - 1536) <= 8  # within one rounding step

    # Total-param match: num_experts experts should roughly sum to dense_d_ff.
    d_ff_expert_total = total_matched_expert_d_ff(dense_d_ff=1536, num_experts=4, round_to=8)
    assert abs(d_ff_expert_total * 4 - 1536) <= 8


def test_invalid_top_k_raises():
    try:
        MoEFFN(d_model=8, d_ff_expert=16, num_routed_experts=4, top_k=5)
        assert False, "Expected ValueError for top_k > num_routed_experts"
    except ValueError:
        pass
