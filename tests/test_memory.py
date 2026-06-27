"""Tests for daeg/memory.py — Living Memory φ-growth law and R1 balance cap."""
import copy

import pytest

from daeg._constants import PHI_INV
from daeg.configs import CONFIG_DEFAULT
from daeg.memory import DAEGMemory


def _mem(tau_m=100):
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["memory_system"]["tau_m"] = tau_m
    return DAEGMemory(cfg)


def test_memory_volume_grows_by_phi_every_tau_m_steps():
    mem = _mem(tau_m=10)
    for _ in range(9):
        mem.update_growth()
    vol_before = mem.memory_volume
    mem.update_growth()  # 10th step crosses the tau_m boundary
    assert mem.memory_volume == pytest.approx(vol_before * mem.phi)


def test_balance_factor_capped_at_phi_inv():
    """R1: even with confidence near zero, balance_factor must never exceed phi_inv."""
    mem = _mem(tau_m=10)
    for _ in range(1000):
        mem.update_growth()
    balance = mem.calculate_balance(confidence=1e-6)
    assert balance <= PHI_INV + 1e-9


def test_balance_factor_neutral_at_zero_confidence():
    mem = _mem()
    assert mem.calculate_balance(confidence=0.0) == pytest.approx(PHI_INV)


def test_tau_m_below_10_emits_warning_and_clamps():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["memory_system"]["tau_m"] = 3
    with pytest.warns(RuntimeWarning):
        mem = DAEGMemory(cfg)
    assert mem.tau_m == 10.0
