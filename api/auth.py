"""
api/auth.py — Authentication middleware and tier enforcement for DAEG PURE.

Two access tiers:
  Trial   — 1,000 calls/day, basic φ-π + state machine, ≤1M params/request
  Premium — Unlimited calls, full pipeline (Fisher, MetaTuner, all states)

The tier gate is enforced at two levels:
  1. Middleware: validates key, increments counter, attaches key_row to request
  2. Session: filters which DAEG subsystems are active based on tier
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.database import APIKey, Tier, get_db, lookup_key, increment_usage
from api.models import ModulateRequest

settings = get_settings()


# ── Key resolution ────────────────────────────────────────────────────────────

async def resolve_key(
    x_api_key: str = Header(..., alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
) -> APIKey:
    """
    FastAPI dependency: resolve and validate the API key from X-API-Key header.
    Raises 401 if missing/invalid, 403 if expired or inactive.
    """
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )

    key_row = await lookup_key(db, x_api_key)
    if key_row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    if not key_row.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key has been deactivated",
        )

    if key_row.expires_at and key_row.expires_at < datetime.now(timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key has expired",
        )

    return key_row


# ── Rate limiting ─────────────────────────────────────────────────────────────

def check_rate_limit(key_row: APIKey) -> None:
    """
    Enforce daily call limits for Trial tier.
    Premium tier has no limit — this function is a no-op for Premium keys.
    """
    if key_row.tier == Tier.PREMIUM:
        return

    if key_row.calls_today >= settings.TRIAL_DAILY_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Trial tier daily limit reached ({settings.TRIAL_DAILY_LIMIT} calls). "
                "Upgrade to Premium for unlimited access."
            ),
            headers={"X-Upgrade-URL": "https://daeg-pure.ai/upgrade"},
        )


# ── Param size gate ───────────────────────────────────────────────────────────

def check_param_size(key_row: APIKey, request: ModulateRequest) -> None:
    """
    Trial tier: reject requests with more than 1M total parameters.
    This gates large-model usage to Premium without exposing the core logic limit.
    """
    n = request.total_params
    limit = (
        settings.PREMIUM_MAX_PARAMS if key_row.tier == Tier.PREMIUM
        else settings.TRIAL_MAX_PARAMS
    )
    if n > limit:
        msg = (
            f"Request contains {n:,} parameters; "
            f"{'Trial' if key_row.tier == Tier.TRIAL else 'Premium'} "
            f"tier limit is {limit:,}."
        )
        if key_row.tier == Tier.TRIAL:
            msg += " Upgrade to Premium for models up to 500M parameters."
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=msg,
        )


# ── Feature gates ─────────────────────────────────────────────────────────────

def get_enabled_features(tier: Tier) -> dict[str, bool]:
    """
    Returns which DAEG subsystems are active for this tier.
    The DAEGPort in session.py reads this dict to conditionally enable features.

    Trial:
        phi_pi_engine     ON   — basic gradient modulation
        state_machine     ON   — 10 cognitive states
        auto_rubber       ON   — relative λ anomaly damping
        meta_tuner        OFF  — autonomous hyper-parameter adjustment
        fisher_protection OFF  — per-parameter forgetting protection
        gamma_step        OFF  — η-transition damping

    Premium:
        ALL               ON
    """
    if tier == Tier.PREMIUM:
        return {
            "phi_pi_engine":     True,
            "state_machine":     True,
            "auto_rubber":       True,
            "meta_tuner":        True,
            "fisher_protection": True,
            "gamma_step":        True,
        }
    return {
        "phi_pi_engine":     True,
        "state_machine":     True,
        "auto_rubber":       True,
        "meta_tuner":        False,
        "fisher_protection": False,
        "gamma_step":        False,
    }


def calls_remaining(key_row: APIKey) -> Optional[int]:
    """Returns None for Premium (unlimited), int for Trial."""
    if key_row.tier == Tier.PREMIUM:
        return None
    return max(0, settings.TRIAL_DAILY_LIMIT - key_row.calls_today)
