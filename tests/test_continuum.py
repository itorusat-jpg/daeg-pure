"""
tests/test_continuum.py — Tests for daeg/continuum.py
"""
import pytest
from daeg.continuum import Continuum


def test_alpha_beta_sum_to_one():
    c = Continuum()
    for _ in range(20):
        alpha, beta = c.update(A=0.6, I=0.4)
        assert abs(alpha + beta - 1.0) < 1e-9


def test_initial_balance():
    c = Continuum()
    assert c.alpha == 0.5
    assert c.beta == 0.5


def test_high_action_increases_alpha():
    c = Continuum()
    alpha, beta = c.update(A=10.0, I=0.1)
    assert alpha > 0.5


def test_low_action_decreases_alpha():
    c = Continuum()
    # Build up passive context first
    for _ in range(10):
        c.update(A=0.1, I=1.0)
    alpha, _ = c.update(A=0.01, I=1.0)
    assert alpha < 0.5


def test_is_balanced():
    c = Continuum()
    assert c.is_balanced()


def test_predict_transition_infinite_when_not_converging():
    c = Continuum()
    assert c.predict_transition(dalpha_dt=0.0) == float("inf")
    assert c.predict_transition(dalpha_dt=-0.1) == float("inf")


def test_predict_transition_finite():
    c = Continuum(alpha0=0.5)
    steps = c.predict_transition(dalpha_dt=0.1)
    assert steps == pytest.approx(3.0, rel=1e-3)


def test_reset():
    c = Continuum()
    c.update(A=5.0, I=1.0)
    c.reset()
    assert c.alpha == 0.5
    assert c.P == 0.0
    assert c._step == 0


def test_state_dict_roundtrip():
    c = Continuum()
    for _ in range(5):
        c.update(A=0.7, I=0.3)
    state = c.state_dict()
    c2 = Continuum()
    c2.load_state_dict(state)
    assert c2.alpha == c.alpha
    assert c2.P == c.P
    assert c2._step == c._step


def test_invalid_init():
    with pytest.raises(ValueError):
        Continuum(alpha0=0.6, beta0=0.6)
    with pytest.raises(ValueError):
        Continuum(alpha0=1.5, beta0=-0.5)
