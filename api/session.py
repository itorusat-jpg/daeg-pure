"""
api/session.py — async-safe DAEG session store.

Each active user gets one DAEGPort instance kept alive in memory, preserving:
  - h_rubber, h_ema            (rubber memory)
  - cognitive state + dwell    (state machine)
  - prev_loss, prev_conf       (meta-regulator history)
  - Fisher snapshot            (Premium only)

A background coroutine (wired in api/main.py) evicts sessions idle for more
than SESSION_TTL_SECONDS. For multi-replica deployments, replace this
in-process dict with Redis behind the same async interface.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from api.auth import get_enabled_features
from api.config import get_settings
from api.models import DAEGConfig, Tier
from daeg._engine import DAEGPort

settings = get_settings()
log = logging.getLogger("daeg.session")

SESSION_TTL_SECONDS = settings.SESSION_TTL_SECONDS


def _to_daeg_cfg(c: DAEGConfig) -> dict:
    return {
        "meta_regulator": {
            "phi": c.phi, "delta_max": c.delta_max, "eta": c.eta,
        },
        "model_params": {
            "vanishing_threshold": c.vanishing_threshold,
            "mu": c.mu, "lambda_conf": c.lambda_conf, "base_lr": c.base_lr,
        },
        "rubber_params": {"beta": c.beta_rubber, "lambda_rubber": c.lambda_rubber},
        "phi_pi_params": {"T_p": c.T_p},
        "states":        {"theta_pride": 0.8, "theta_fool": 0.3, "epsilon_loss": 0.01},
        "memory_system": {"m_0": 0.1, "tau_m": c.tau_m, "xi": c.xi, "t_0": 1.0},
        "training":      {"total_steps": c.total_steps},
    }


class SessionStore:
    """Async-safe, TTL-evicted store of live DAEGPort sessions."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._lock = asyncio.Lock()

    async def create(self, tier: Tier, config: DAEGConfig) -> str:
        """Create a new DAEG session and return its session_id."""
        session_id = str(uuid.uuid4())
        features = get_enabled_features(tier)
        daeg = DAEGPort(_to_daeg_cfg(config))

        # Apply feature gates: disable subsystems for Trial
        if not features["meta_tuner"]:
            daeg.meta_tuner.min_dwell = 10_000_000
        if not features["gamma_step"]:
            daeg._lam_step = 0.0

        async with self._lock:
            self._sessions[session_id] = {
                "daeg":        daeg,
                "tier":        tier,
                "config":      config,
                "features":    features,
                "created_at":  time.time(),
                "last_used":   time.time(),
                "step":        0,
            }
        return session_id

    async def get(self, session_id: str) -> Optional[dict]:
        """Retrieve an active session, touching its last_used timestamp. None if absent/expired."""
        async with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                return None
            if time.time() - entry["last_used"] > SESSION_TTL_SECONDS:
                del self._sessions[session_id]
                return None
            entry["last_used"] = time.time()
            entry["step"] += 1
            return entry

    async def close(self, session_id: str) -> bool:
        """Remove a session. Returns True if it existed."""
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    async def evict_stale(self) -> int:
        """Remove all sessions idle longer than SESSION_TTL_SECONDS. Returns count evicted."""
        now = time.time()
        async with self._lock:
            stale = [
                sid for sid, e in self._sessions.items()
                if now - e["last_used"] > SESSION_TTL_SECONDS
            ]
            for sid in stale:
                del self._sessions[sid]
        if stale:
            log.info("Evicted %d stale sessions", len(stale))
        return len(stale)

    @property
    def count(self) -> int:
        return len(self._sessions)


_store = SessionStore()


# ── Public session API (used by api/main.py) ──────────────────────────────────

async def create_session(tier: Tier, config: DAEGConfig) -> str:
    return await _store.create(tier, config)


async def get_session(session_id: str) -> dict:
    """Retrieve an active session entry or raise KeyError."""
    entry = await _store.get(session_id)
    if entry is None:
        raise KeyError(f"Session '{session_id}' not found or expired")
    return entry


async def close_session(session_id: str) -> None:
    await _store.close(session_id)


async def evict_stale_sessions() -> int:
    return await _store.evict_stale()


def active_session_count() -> int:
    return _store.count
