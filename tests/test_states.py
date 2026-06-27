"""Tests for daeg/states.py — the 10-state cognitive machine (R6 dwell)."""
from daeg.states import DAEGState


def test_default_state_is_balance():
    sm = DAEGState()
    assert sm.current_state == "BALANCE"


def test_all_states_have_multipliers():
    sm = DAEGState()
    for state in DAEGState.STATE_MAP:
        sm.current_state = state
        mult = sm.get_state_multiplier()
        assert isinstance(mult, float)
        assert mult > 0


def test_dwell_blocks_immediate_transition():
    """R6: a single request for a new state must not commit immediately —
    it should be queued and only commit once dwell_min requests accumulate."""
    sm = DAEGState()
    sm.current_state = "BALANCE"

    # First request for INIT's frequency: should NOT transition yet (dwell=1 < dwell_min=2).
    sm.update_state_by_frequency(DAEGState.STATE_MAP["INIT"], resonance=0.9)
    assert sm.current_state == "BALANCE"

    # Second consecutive request: dwell_min reached, transition commits.
    sm.update_state_by_frequency(DAEGState.STATE_MAP["INIT"], resonance=0.9)
    assert sm.current_state == "INIT"


def test_dwell_resets_on_competing_request():
    sm = DAEGState()
    sm.current_state = "BALANCE"

    sm.update_state_by_frequency(DAEGState.STATE_MAP["INIT"], resonance=0.9)
    # A request for the *current* state resets the dwell counter.
    sm.update_state_by_frequency(DAEGState.STATE_MAP["BALANCE"], resonance=0.9)
    assert sm.current_state == "BALANCE"

    # Now it takes two more consecutive INIT requests to transition again.
    sm.update_state_by_frequency(DAEGState.STATE_MAP["INIT"], resonance=0.9)
    assert sm.current_state == "BALANCE"
    sm.update_state_by_frequency(DAEGState.STATE_MAP["INIT"], resonance=0.9)
    assert sm.current_state == "INIT"


def test_low_resonance_shadow_mapping():
    """resonance < 0.4 remaps the nearest-state candidate via RESONANCE_SHADOW."""
    sm = DAEGState()
    sm.current_state = "PRIDE"
    # Frequency nearest to PRIDE, but low resonance shadows PRIDE -> OVER.
    sm.update_state_by_frequency(DAEGState.STATE_MAP["PRIDE"], resonance=0.1)
    sm.update_state_by_frequency(DAEGState.STATE_MAP["PRIDE"], resonance=0.1)
    assert sm.current_state == "OVER"
