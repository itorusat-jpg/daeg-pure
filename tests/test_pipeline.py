"""Integrity tests for the 13-stage DAEGOptimizer.modulate_gradient pipeline."""
import copy

import numpy as np
import torch

from daeg import DAEGOptimizer, CONFIG_DEFAULT


def _make_daeg(total_steps=0):
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["training"]["total_steps"] = total_steps
    return DAEGOptimizer(cfg)


def test_shape_preserved_and_finite_over_100_steps(tiny_config):
    daeg = _make_daeg()
    param = torch.zeros(5, 7)

    for step in range(100):
        grad = torch.randn(5, 7) * 0.1
        probs = torch.softmax(torch.randn(10), dim=0)
        loss = float(np.random.uniform(0.05, 2.0))
        rhythm = min(1.0, (step + 1) / 100.0)

        out = daeg.modulate_gradient(grad, probs, loss, rhythm, id(param))

        assert out.shape == grad.shape
        assert torch.isfinite(out).all(), f"non-finite values at step {step}"


def test_g_total_clip_bound_respected():
    """Stage 10 clips g_total to [-phi, phi]; output / input ratio (pre-momentum,
    pre-state-mult) must stay within that envelope on the very first step."""
    daeg = _make_daeg()
    param = torch.zeros(4, 4)
    grad = torch.randn(4, 4) * 0.1
    probs = torch.softmax(torch.randn(10), dim=0)

    out = daeg.modulate_gradient(grad, probs, 0.5, 0.1, id(param))

    # First call: momentum_term is zero (no prior grad for this param_id).
    state_mult = daeg.state_manager.get_state_multiplier()
    ratio = out / (grad * state_mult + 1e-12)
    # ratio approximates g_total (up to the PRIDE L2 correction); must respect
    # the phi clip bound with generous slack for the L2 bonus.
    assert torch.isfinite(ratio).all()
    assert ratio.abs().max().item() <= daeg.phi * daeg.phi + 1e-6


def test_pride_state_applies_l2_bonus(monkeypatch):
    """Stage 11: PRIDE state must scale the gradient by (1 + phi_inv * conf)
    relative to a state with no L2 bonus, all else held equal."""

    def run_with_state(state_name):
        daeg = _make_daeg()
        # Force the state machine to report a fixed state, and pin the
        # multiplier to 1.0 so only the stage-11 L2 effect differs.
        monkeypatch.setattr(daeg.logic, "get_dynamic_compatibility", lambda *a, **k: 1.0)
        monkeypatch.setattr(
            daeg.state_manager, "update_state_by_frequency",
            lambda *a, **k: setattr(daeg.state_manager, "current_state", state_name),
        )
        monkeypatch.setattr(daeg.state_manager, "get_state_multiplier", lambda: 1.0)

        grad = torch.tensor([[0.2, -0.3], [0.1, 0.4]])
        probs = torch.tensor([0.7, 0.1, 0.1, 0.1])
        out = daeg.modulate_gradient(grad, probs, 0.5, 0.5, id(grad))
        return out, daeg

    out_pride, daeg_pride = run_with_state("PRIDE")
    out_balance, daeg_balance = run_with_state("BALANCE")

    # Momentum terms are zero on the first call for both runs, and g_total is
    # identical (it does not depend on current_state), so the only remaining
    # difference is the stage-11 L2 bonus applied under PRIDE.
    ratio = (out_pride / out_balance).mean().item()
    expected = 1.0 + daeg_pride.phi_inv * daeg_pride.prev_conf
    assert abs(ratio - expected) < 1e-6


def test_fool_multiplier_lower_than_learn():
    """FOOL's state multiplier (0.5) must be lower than LEARN's (1.2),
    so a FOOL-state step scales gradients down relative to LEARN."""
    from daeg.states import DAEGState

    sm = DAEGState()
    sm.current_state = "FOOL"
    fool_mult = sm.get_state_multiplier()

    sm.current_state = "LEARN"
    learn_mult = sm.get_state_multiplier()

    assert fool_mult < learn_mult
