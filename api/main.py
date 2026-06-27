"""
api/main.py — DAEG PURE FastAPI Gateway.

Endpoints:
  POST /auth/keys          — generate a new API key
  GET  /auth/keys/status   — check key validity and usage
  POST /session/start      — initialise a stateful DAEG session
  POST /session/end        — terminate a session
  POST /modulate           — core gradient modulation (main endpoint)
  POST /telemetry          — batch telemetry ingest from client
  GET  /health             — liveness probe
  GET  /ready               — readiness probe (DB connectivity)
"""

from __future__ import annotations

import asyncio
import logging
import time
import numpy as np
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth import (
    calls_remaining, check_param_size, check_rate_limit,
    resolve_key,
)
from api.config import get_settings
from api.database import (
    APIKey, Tier, get_db, create_api_key, increment_usage, init_db, lookup_key,
)
from api.models import (
    CognitiveState, DAEGMetrics,
    ErrorResponse, KeyCreateRequest, KeyCreateResponse, KeyStatusResponse,
    ModulateRequest, ModulateResponse, ModulatedGradient,
    SessionEndRequest, SessionStartRequest, SessionStartResponse,
    TelemetryBatch,
)
from api.session import (
    active_session_count, close_session, create_session, evict_stale_sessions,
    get_session,
)

settings = get_settings()
log = logging.getLogger("daeg.api")

EVICTION_INTERVAL_SECONDS = 300


# ── App lifecycle ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    evict_task = asyncio.create_task(_evict_loop())
    yield
    evict_task.cancel()


async def _evict_loop() -> None:
    while True:
        await asyncio.sleep(EVICTION_INTERVAL_SECONDS)
        await evict_stale_sessions()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "DAEG PURE — bio-mimetic gradient modulation API. "
        "Authenticate via X-API-Key header."
    ),
    lifespan=lifespan,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info('{"method":"%s","path":"%s","status":%d,"ms":%s}',
             request.method, request.url.path,
             response.status_code, duration_ms)
    return response


# ── Exception handler ─────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        raise exc
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc) if settings.DEBUG else None,
            code="DAEG_INTERNAL",
        ).model_dump(),
    )


# ── Health / readiness ────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "version": settings.APP_VERSION,
        "active_sessions": active_session_count(),
    }


@app.get("/ready", tags=["System"])
async def ready(db: AsyncSession = Depends(get_db)):
    try:
        await db.execute(text("SELECT 1"))
        return {"status": "ready", "active_sessions": active_session_count()}
    except Exception as e:
        return JSONResponse(503, {"status": "not_ready", "detail": str(e)})


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.post("/auth/keys", response_model=KeyCreateResponse, tags=["Authentication"])
async def create_key(
    body: KeyCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Generate a new API key. Trial keys are created instantly."""
    raw, row = await create_api_key(db, email=body.email, tier=body.tier)
    return KeyCreateResponse(
        api_key=raw,
        tier=body.tier,
        daily_limit=settings.TRIAL_DAILY_LIMIT if body.tier == Tier.TRIAL else None,
    )


@app.get("/auth/keys/status", response_model=KeyStatusResponse, tags=["Authentication"])
async def key_status(
    key_row: APIKey = Depends(resolve_key),
):
    return KeyStatusResponse(
        api_key=key_row.key_prefix + "…",
        tier=key_row.tier,
        calls_today=key_row.calls_today,
        daily_limit=(
            settings.TRIAL_DAILY_LIMIT if key_row.tier == Tier.TRIAL else None
        ),
        is_valid=True,
    )


# ── Session ───────────────────────────────────────────────────────────────────

@app.post("/session/start", response_model=SessionStartResponse, tags=["Session"])
async def session_start(
    body: SessionStartRequest,
    db: AsyncSession = Depends(get_db),
):
    """Initialise a stateful DAEG session and get a session_id."""
    key_row = await lookup_key(db, body.api_key)
    if key_row is None or not key_row.is_active:
        raise HTTPException(status_code=401, detail="Invalid API key")

    check_rate_limit(key_row)

    sid = await create_session(tier=key_row.tier, config=body.config)
    await increment_usage(db, key_row)

    return SessionStartResponse(
        session_id=sid,
        tier=key_row.tier,
        config=body.config,
        message=(
            "Full pipeline active (Fisher + MetaTuner)."
            if key_row.tier == Tier.PREMIUM
            else "Trial pipeline active. Fisher and MetaTuner disabled."
        ),
    )


@app.post("/session/end", tags=["Session"])
async def session_end(body: SessionEndRequest):
    await close_session(body.session_id)
    return {"status": "closed", "session_id": body.session_id}


# ── Modulate ──────────────────────────────────────────────────────────────────

@app.post(
    "/modulate",
    response_model=ModulateResponse,
    tags=["Core"],
    summary="Modulate gradients through the DAEG PURE pipeline",
)
async def modulate(
    body: ModulateRequest,
    key_row: APIKey = Depends(resolve_key),
    db: AsyncSession = Depends(get_db),
):
    """
    Core endpoint. The client sends raw gradients; the server returns
    modulated gradients with live DAEG telemetry.
    """
    check_rate_limit(key_row)
    check_param_size(key_row, body)

    try:
        sess = await get_session(body.session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if sess["tier"] != key_row.tier:
        raise HTTPException(status_code=403, detail="Session / key tier mismatch")

    daeg  = sess["daeg"]
    probs = np.array(body.probs, dtype=np.float64)
    modulated_grads: list[ModulatedGradient] = []

    for grad_tensor in body.gradients:
        flat_in  = np.array(grad_tensor.values, dtype=np.float64)
        flat_out = daeg.modulate(
            flat_in,
            probs,
            body.loss,
            body.rhythm,
            grad_tensor.key,
        )
        modulated_grads.append(
            ModulatedGradient(
                key=grad_tensor.key,
                values=flat_out.tolist(),
                shape=grad_tensor.shape,
            )
        )

    await increment_usage(db, key_row)

    metrics = DAEGMetrics(
        cognitive_state=CognitiveState(daeg.current_state),
        auto_lambda=round(float(daeg.auto_lambda), 6),
        gamma_step=round(float(daeg.gamma_step), 6),
        balance_factor=round(float(daeg.balance_factor), 6),
        warmup_active=(daeg.global_step <= daeg.warmup_steps),
    )

    return ModulateResponse(
        gradients=modulated_grads,
        metrics=metrics,
        calls_remaining=calls_remaining(key_row),
    )


# ── Telemetry ─────────────────────────────────────────────────────────────────

@app.post("/telemetry", tags=["Observability"])
async def telemetry(
    body: TelemetryBatch,
    key_row: APIKey = Depends(resolve_key),
):
    """
    Ingest a batch of telemetry points from the local (Premium) client.
    Used to populate the Observatory dashboard for local-mode sessions.
    """
    try:
        await get_session(body.session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Store points (in production: write to a time-series DB / ClickHouse)
    # For now: acknowledge receipt
    return {"received": len(body.points), "session_id": body.session_id}
