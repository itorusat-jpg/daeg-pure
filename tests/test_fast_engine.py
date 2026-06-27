"""FastDAEGEngine must be numerically identical to DAEGPort.modulate()."""
import numpy as np

from daeg._engine import DAEGPort
from daeg._fast_engine import FastDAEGEngine
from daeg.configs import CONFIG_DEFAULT, CONFIG_MASTER


def _check_equivalence(config, n_params=500, n_steps=25):
    rng = np.random.default_rng(42)
    flat = rng.standard_normal(n_params).astype(np.float64)
    probs = np.ones(10) / 10

    std  = DAEGPort(config)
    fast = FastDAEGEngine(config, total_params=n_params)

    for step in range(n_steps):
        loss = float(rng.uniform(0.1, 1.0))
        rhythm = (step + 1) / n_steps
        out_s = std.modulate(flat.copy(), probs, loss, rhythm, "p0")
        out_f = fast.step(flat.copy(), probs, loss, rhythm)
        np.testing.assert_allclose(
            out_f, out_s, rtol=1e-4, atol=1e-8,
            err_msg=f"Mismatch at step {step}",
        )
        assert fast.state_manager.current_state == std.current_state


def test_fast_matches_standard_engine_default_config():
    _check_equivalence(CONFIG_DEFAULT)


def test_fast_matches_standard_engine_master_config():
    _check_equivalence(CONFIG_MASTER)


def test_fast_engine_handles_resize_between_calls():
    """If total_params changes between calls, the momentum buffer must resize cleanly."""
    fast = FastDAEGEngine(CONFIG_DEFAULT, total_params=10)
    probs = np.ones(4) / 4
    out1 = fast.step(np.random.randn(10), probs, 0.5, 0.1)
    assert out1.shape == (10,)
    out2 = fast.step(np.random.randn(50), probs, 0.5, 0.2)
    assert out2.shape == (50,)
