"""Tests for daeg/meta_tuner.py — MetaAutoTuner phi-harmonic adjustments."""
from daeg.meta_tuner import MetaAutoTuner, ETA_BOUNDS, LR_BOUNDS


def test_no_adjustment_before_dwell_satisfied():
    tuner = MetaAutoTuner(init_lr=0.001, init_eta=0.5, min_dwell=3)
    assert tuner.step("UNCERT", grad_norm=1.0, loss=0.5) is None
    assert tuner.step("UNCERT", grad_norm=1.0, loss=0.5) is None
    # Third consecutive UNCERT step satisfies dwell=3 and fires.
    result = tuner.step("UNCERT", grad_norm=1.0, loss=0.5)
    assert result is not None
    assert result["trigger"] == "UNCERT"


def test_uncert_shortens_period_and_raises_eta():
    tuner = MetaAutoTuner(init_lr=0.001, init_eta=0.5, init_T_p=100.0, min_dwell=2)
    tuner.step("UNCERT", 1.0, 0.5)
    result = tuner.step("UNCERT", 1.0, 0.5)
    assert result["T_p"] < 100.0
    assert result["eta"] > 0.5


def test_no_op_states_never_adjust():
    tuner = MetaAutoTuner(min_dwell=1)
    for state in ("LEARN", "BALANCE", "CONF"):
        result = tuner.step(state, grad_norm=1.0, loss=0.3)
        assert result is None


def test_cooldown_blocks_back_to_back_adjustments():
    tuner = MetaAutoTuner(init_eta=0.5, min_dwell=1)
    first = tuner.step("OVER", 1.0, 0.5)
    assert first is not None
    # Cooldown active immediately after firing — next OVER step must not fire.
    second = tuner.step("OVER", 1.0, 0.5)
    assert second is None


def test_parameters_stay_within_bounds():
    tuner = MetaAutoTuner(init_lr=1e-2, init_eta=1.9, min_dwell=1)
    for _ in range(50):
        tuner.step("PRIDE", 1.0, 0.5)
        tuner.step("OVER", 1.0, 0.5)
    assert LR_BOUNDS[0] <= tuner.base_lr <= LR_BOUNDS[1]
    assert ETA_BOUNDS[0] <= tuner.eta <= ETA_BOUNDS[1]
