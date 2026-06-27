"""Tests for daeg/fisher.py — FisherMemory and ConsolidationState."""
import numpy as np
import pytest

from daeg.fisher import ConsolidationState, FisherMemory


def test_fisher_lambda_without_snapshot_returns_base():
    fm = FisherMemory(lambda_r_base=1.0)
    assert fm.get_lambda("p0") == 1.0


def test_fisher_normalises_to_unit_range_and_scales_lambda():
    fm = FisherMemory(lambda_r_base=1.0)
    rng = np.random.default_rng(0)

    for _ in range(5):
        fm.accumulate({"low": rng.standard_normal(10) * 0.1,
                       "high": rng.standard_normal(10) * 5.0})
    fm.finalise()
    fm.snapshot_weights({"low": np.zeros(10), "high": np.zeros(10)})

    assert fm.fisher_norm["high"] == pytest.approx(1.0, abs=1e-6)  # max-normalised
    assert fm.fisher_norm["low"] < fm.fisher_norm["high"]

    lam_high = fm.get_lambda("high")
    lam_low  = fm.get_lambda("low")
    assert lam_high > lam_low
    assert lam_high <= fm.lambda_r_base * (1.0 + 1.6180339887498949)  # base * (1+phi)


def test_fisher_penalty_pulls_toward_snapshot():
    fm = FisherMemory(lambda_r_base=1.0)
    fm.accumulate({"p": np.array([1.0, 1.0])})
    fm.finalise()
    fm.snapshot_weights({"p": np.array([0.0, 0.0])})

    current = np.array([2.0, 2.0])
    penalty = fm.get_penalty("p", current)
    # Penalty should point back toward theta_A (i.e. be negative-correcting
    # in the gradient sense: proportional to (theta - theta_A) > 0 here).
    assert np.all(penalty > 0)


def test_fisher_penalty_zero_without_snapshot():
    fm = FisherMemory()
    penalty = fm.get_penalty("missing", np.array([1.0, 2.0]))
    assert np.allclose(penalty, 0.0)


def test_consolidation_triggers_on_repeated_state_changes():
    cs = ConsolidationState(tau_m=20)
    assert not cs.is_active

    cs.update(grad_norm=1.0, state_changed=True)
    triggered = cs.update(grad_norm=1.0, state_changed=True)
    assert triggered
    assert cs.is_active


def test_consolidation_deactivates_after_window():
    cs = ConsolidationState(tau_m=20)
    cs.update(grad_norm=1.0, state_changed=True)
    cs.update(grad_norm=1.0, state_changed=True)
    assert cs.is_active

    for _ in range(cs.n_consolidate + 1):
        cs.update(grad_norm=1.0, state_changed=False)
    assert not cs.is_active
