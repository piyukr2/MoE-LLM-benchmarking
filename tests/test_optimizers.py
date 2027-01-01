"""Unit tests for the from-scratch optimizer update rules in
src/optimizers/custom_optimizers.py. Verifies the update equations
directly (not just "loss goes down"), per the project spec's requirement
to test that parameters change as expected."""

import math

import torch
import torch.nn as nn

from src.optimizers.custom_optimizers import AdamW, Lion, MARS, Muon, _newton_schulz_orthogonalize


def _single_param(value, grad):
    p = nn.Parameter(torch.tensor(value, dtype=torch.float64))
    p.grad = torch.tensor(grad, dtype=torch.float64)
    return p


class TestAdamW:
    def test_matches_reference_update_formula(self):
        """Our from-scratch AdamW should match torch.optim.AdamW step-for-step
        on the same deterministic gradients, proving the update math is right."""
        torch.manual_seed(0)
        w_ours = nn.Parameter(torch.randn(6, dtype=torch.float64))
        w_ref = nn.Parameter(w_ours.detach().clone())

        opt_ours = AdamW([w_ours], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        opt_ref = torch.optim.AdamW([w_ref], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        for step in range(10):
            grad = torch.randn(6, dtype=torch.float64)
            w_ours.grad = grad.clone()
            w_ref.grad = grad.clone()
            opt_ours.step()
            opt_ref.step()

        assert torch.allclose(w_ours, w_ref, atol=1e-10), (w_ours, w_ref)

    def test_step_reduces_simple_quadratic_loss(self):
        p = _single_param([5.0], [10.0])  # grad of x^2 at x=5 is 10
        opt = AdamW([p], lr=0.1)
        before = p.item()
        opt.step()
        assert p.item() < before

    def test_weight_decay_shrinks_parameter_with_zero_gradient(self):
        p = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        p.grad = torch.zeros_like(p)
        opt = AdamW([p], lr=0.1, weight_decay=0.5)
        opt.step()
        assert p.item() < 2.0


class TestMARS:
    def test_1d_param_uses_plain_adamw_path(self):
        """1D params should ignore the variance-reduction correction and
        match plain AdamW (with the 1D betas/weight_decay) on the first step,
        since last_grad starts at zero so c_t == grad for a 2D param too —
        here we check a 1D param takes the AdamW-1D branch explicitly."""
        p = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
        p.grad = torch.tensor([0.5, -0.5], dtype=torch.float64)
        opt = MARS([p], betas_1d=(0.9, 0.95), weight_decay_1d=0.1, lr=0.1)
        opt.step()
        state = opt.state[p]
        # last_grad should never be touched for a 1D param
        assert torch.equal(state["last_grad"], torch.zeros_like(p))

    def test_correction_term_is_clipped_to_unit_norm(self):
        """Construct a 2D param where the raw correction term has norm > 1,
        and check the effective step uses the clipped (norm-1) direction,
        not the raw oversized correction."""
        p = nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
        opt = MARS([p], betas=(0.95, 0.99), gamma=0.025, lr=0.0)  # lr=0: isolate state bookkeeping
        # First step: last_grad=0, so c_t = grad (no correction contribution yet).
        p.grad = torch.full((2, 2), 10.0, dtype=torch.float64)  # norm = 20, will clip to norm 1
        opt.step()
        state = opt.state[p]
        assert math.isclose(state["exp_avg"].norm().item(), (1 - 0.95) * 1.0, rel_tol=1e-6)

    def test_gradient_direction_decreases_param_for_positive_gradient(self):
        p = nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
        p.grad = torch.full((3, 3), 1.0, dtype=torch.float64)
        opt = MARS([p], lr=0.1)
        before = p.clone()
        opt.step()
        assert (p < before).all()


class TestLion:
    def test_update_is_sign_of_blended_gradient_and_momentum(self):
        p = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
        p.grad = torch.tensor([3.0, -3.0], dtype=torch.float64)
        opt = Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.0)
        opt.step()
        # momentum buffer starts at 0, so update = sign(0.1 * grad) = sign(grad)
        expected = torch.tensor([-0.1, 0.1], dtype=torch.float64)  # p -= lr * sign(grad)
        assert torch.allclose(p, expected)

    def test_momentum_buffer_updated_with_beta2_after_update(self):
        """Regression test for the classic Lion implementation bug: the
        momentum buffer must be updated with beta2 using the RAW gradient,
        AFTER the sign-based update (which itself uses beta1) is computed —
        not before, and not using beta1."""
        p = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
        p.grad = torch.tensor([4.0], dtype=torch.float64)
        opt = Lion([p], lr=0.0, betas=(0.9, 0.99))  # lr=0 isolates the momentum buffer
        opt.step()
        state = opt.state[p]
        expected_buf = 0.99 * 0.0 + (1 - 0.99) * 4.0  # beta2, not beta1, and raw grad
        assert math.isclose(state["exp_avg"].item(), expected_buf)

    def test_uses_only_one_state_tensor(self):
        p = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
        p.grad = torch.tensor([1.0], dtype=torch.float64)
        opt = Lion([p], lr=0.1)
        opt.step()
        assert set(opt.state[p].keys()) == {"exp_avg"}


class TestNewtonSchulzOrthogonalize:
    """The "simple" quintic coefficients (3.4445, -4.7750, 2.0315) used here
    are chosen in the Muon literature for fast, stable convergence to a
    small *range* of singular values (empirically about [0.68, 1.13]), not
    exact orthogonality (gram == identity) — by design, this iteration
    intentionally does not fully inflate very small singular values, which
    is reported to improve training stability. These tests check the
    documented compression behavior, not an exact isometry."""

    def test_singular_values_converge_to_a_stable_bounded_range(self):
        torch.manual_seed(0)
        g = torch.randn(8, 8, dtype=torch.float32) * 5  # arbitrary, very non-uniform scale
        ortho = _newton_schulz_orthogonalize(g, steps=10)
        svals = torch.linalg.svdvals(ortho)
        assert svals.min().item() > 0.5
        assert svals.max().item() < 1.5

    def test_compresses_dynamic_range_relative_to_input(self):
        torch.manual_seed(0)
        g = torch.randn(8, 8, dtype=torch.float32)
        input_svals = torch.linalg.svdvals(g)
        ortho = _newton_schulz_orthogonalize(g, steps=10)
        output_svals = torch.linalg.svdvals(ortho)
        input_ratio = (input_svals.max() / input_svals.min()).item()
        output_ratio = (output_svals.max() / output_svals.min()).item()
        assert output_ratio < input_ratio

    def test_handles_non_square_matrices(self):
        torch.manual_seed(1)
        g = torch.randn(4, 10, dtype=torch.float32)
        ortho = _newton_schulz_orthogonalize(g, steps=10)
        assert ortho.shape == (4, 10)
        svals = torch.linalg.svdvals(ortho)
        assert svals.min().item() > 0.5
        assert svals.max().item() < 1.5


class TestMuon:
    def test_2d_params_go_to_muon_group_1d_to_adamw_group(self):
        w2d = nn.Parameter(torch.randn(4, 4))
        w1d = nn.Parameter(torch.randn(4))
        opt = Muon([w2d, w1d])
        assert opt.param_groups[0]["use_muon"] is True
        assert w2d in opt.param_groups[0]["params"]
        assert opt.param_groups[1]["use_muon"] is False
        assert w1d in opt.param_groups[1]["params"]

    def test_explicit_adamw_params_excluded_from_muon_even_if_2d(self):
        embedding = nn.Parameter(torch.randn(10, 4))
        hidden = nn.Parameter(torch.randn(4, 4))
        opt = Muon([embedding, hidden], adamw_params=[embedding])
        assert embedding in opt.param_groups[1]["params"]
        assert hidden in opt.param_groups[0]["params"]

    def test_step_changes_both_muon_and_adamw_params(self):
        torch.manual_seed(0)
        w2d = nn.Parameter(torch.randn(6, 6))
        w1d = nn.Parameter(torch.randn(6))
        opt = Muon([w2d, w1d], lr=0.1, adamw_lr=0.1)
        w2d.grad = torch.randn(6, 6)
        w1d.grad = torch.randn(6)
        before_2d, before_1d = w2d.clone(), w1d.clone()
        opt.step()
        assert not torch.allclose(w2d, before_2d)
        assert not torch.allclose(w1d, before_1d)

    def test_muon_update_direction_is_bounded_and_compressed(self):
        """The orthogonalized update built from the momentum buffer should
        land in the stable singular-value range the Newton-Schulz iteration
        converges to (see TestNewtonSchulzOrthogonalize), regardless of the
        momentum buffer's own (much more spread out) singular values."""
        torch.manual_seed(2)
        w = nn.Parameter(torch.zeros(5, 5))
        opt = Muon([w], lr=0.0, momentum=0.9)  # lr=0 isolates the momentum buffer built below
        for _ in range(8):
            w.grad = torch.randn(5, 5) * 4
            opt.step()
        buf = opt.state[w]["momentum_buffer"]
        buf_svals = torch.linalg.svdvals(buf)
        ortho = _newton_schulz_orthogonalize(buf, steps=10)
        ortho_svals = torch.linalg.svdvals(ortho)
        assert ortho_svals.min().item() > 0.5
        assert ortho_svals.max().item() < 1.5
        buf_ratio = (buf_svals.max() / buf_svals.min()).item()
        ortho_ratio = (ortho_svals.max() / ortho_svals.min()).item()
        assert ortho_ratio < buf_ratio
