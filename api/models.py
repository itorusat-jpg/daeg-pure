"""
api/models.py — Pydantic schemas for DAEG PURE API.

Three endpoint groups:
  /auth   — key generation and validation
  /session — DAEG stateful session lifecycle
  /modulate — core gradient modulation
"""

from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── Enums ─────────────────────────────────────────────────────────────────────

class Tier(str, Enum):
    TRIAL   = "trial"
    PREMIUM = "premium"


class CognitiveState(str, Enum):
    INIT     = "INIT"
    LEARN    = "LEARN"
    CONF     = "CONF"
    PRIDE    = "PRIDE"
    OVER     = "OVER"
    UNCERT   = "UNCERT"
    FOOL     = "FOOL"
    CURIOUS  = "CURIOUS"
    SURPRISE = "SURPRISE"
    BALANCE  = "BALANCE"


# ── Auth ──────────────────────────────────────────────────────────────────────

class KeyCreateRequest(BaseModel):
    """Request to generate a new API key."""
    email: str = Field(..., description="User email — used for key recovery")
    tier: Tier = Field(Tier.TRIAL, description="Access tier")


class KeyCreateResponse(BaseModel):
    api_key: str
    tier: Tier
    daily_limit: Optional[int] = Field(None, description="None = unlimited (Premium)")
    expires_at: Optional[str]  = None


class KeyStatusResponse(BaseModel):
    api_key: str
    tier: Tier
    calls_today: int
    daily_limit: Optional[int]
    is_valid: bool


# ── Session ───────────────────────────────────────────────────────────────────

class DAEGConfig(BaseModel):
    """DAEG initialisation parameters. Sensible defaults match validated benchmarks."""
    phi: float             = Field(1.61803398875, ge=1.4, le=2.0)
    delta_max: float       = Field(1.0, gt=0)
    eta: float             = Field(0.5, gt=0)
    T_p: float             = Field(100.0, gt=0)
    base_lr: float         = Field(0.01, gt=0)
    mu: float              = Field(0.9, ge=0, le=0.99)
    lambda_rubber: float   = Field(1.0, gt=0)
    beta_rubber: float     = Field(0.95, ge=0.5, le=0.999)
    tau_m: float           = Field(100.0, ge=10)
    xi: float              = Field(0.3, gt=0, le=1.0)
    lambda_conf: float     = Field(0.7, ge=0, le=1.0)
    vanishing_threshold: float = Field(1e-6, gt=0)
    total_steps: int       = Field(0, ge=0)


class SessionStartRequest(BaseModel):
    api_key: str
    config: DAEGConfig = Field(default_factory=DAEGConfig)


class SessionStartResponse(BaseModel):
    session_id: str
    tier: Tier
    config: DAEGConfig
    message: str


class SessionEndRequest(BaseModel):
    session_id: str


# ── Modulate ──────────────────────────────────────────────────────────────────

class GradientTensor(BaseModel):
    """One parameter's gradient — flat float32 list + original shape."""
    key: str              = Field(..., description="Parameter identifier, e.g. 'layer0.weight'")
    values: list[float]   = Field(..., description="Flattened gradient values")
    shape: list[int]      = Field(..., description="Original tensor shape for reshaping")

    @field_validator("values")
    @classmethod
    def no_nan_inf(cls, v: list[float]) -> list[float]:
        import math
        if any(not math.isfinite(x) for x in v):
            raise ValueError("Gradient contains NaN or Inf values")
        return v

    @property
    def n_params(self) -> int:
        return len(self.values)


class ModulateRequest(BaseModel):
    session_id: str
    gradients: list[GradientTensor] = Field(..., min_length=1)
    probs: list[float]              = Field(..., description="Batch-mean softmax probabilities")
    loss: float                     = Field(..., description="Scalar loss value")
    rhythm: float                   = Field(..., ge=0.0, le=1.0,
                                            description="Training progress ∈ (0, 1]")

    @field_validator("rhythm")
    @classmethod
    def rhythm_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("rhythm must be > 0")
        return v

    @property
    def total_params(self) -> int:
        return sum(g.n_params for g in self.gradients)


class ModulatedGradient(BaseModel):
    key: str
    values: list[float]
    shape: list[int]


class DAEGMetrics(BaseModel):
    """Live observability metrics returned with every modulate response."""
    cognitive_state: CognitiveState
    auto_lambda: float    = Field(..., description="Current rubber λ ∈ [base, base·φ²]")
    gamma_step: float     = Field(..., description="η-damping coefficient ∈ [0, 1]")
    balance_factor: float = Field(..., description="Memory/confidence balance ∈ [0, φ⁻¹]")
    warmup_active: bool


class ModulateResponse(BaseModel):
    gradients: list[ModulatedGradient]
    metrics: DAEGMetrics
    calls_remaining: Optional[int] = Field(
        None, description="None for Premium (unlimited)"
    )


# ── Telemetry ─────────────────────────────────────────────────────────────────

class TelemetryPoint(BaseModel):
    step: int
    cognitive_state: CognitiveState
    auto_lambda: float
    gamma_step: float
    balance_factor: float
    loss: float


class TelemetryBatch(BaseModel):
    session_id: str
    points: list[TelemetryPoint]


# ── Error ─────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: str             = "DAEG_ERROR"
