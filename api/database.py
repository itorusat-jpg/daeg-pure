"""
api/database.py — Async SQLAlchemy ORM for DAEG PURE API.

Tables:
  api_keys  — key registry with tier and usage tracking
  sessions  — per-session DAEG state snapshots
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, Column, DateTime, Enum, Integer,
    String, Text, UniqueConstraint, func,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from api.config import get_settings
from api.models import Tier

settings = get_settings()

# ── Engine ────────────────────────────────────────────────────────────────────

_engine_kwargs = {"echo": settings.DEBUG, "pool_pre_ping": True}
if not settings.DATABASE_URL.startswith("sqlite"):
    # SQLite's aiosqlite dialect uses NullPool and rejects pool_size/max_overflow.
    _engine_kwargs.update(pool_size=10, max_overflow=20)

engine = create_async_engine(settings.DATABASE_URL, **_engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


# ── Models ────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class APIKey(Base):
    __tablename__ = "api_keys"

    id         = Column(Integer, primary_key=True, index=True)
    key_hash   = Column(String(64), unique=True, nullable=False, index=True)
    key_prefix = Column(String(8),  nullable=False)   # first 8 chars — human readable
    email      = Column(String(255), nullable=False)
    tier       = Column(Enum(Tier), nullable=False, default=Tier.TRIAL)
    is_active  = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=True)

    # Usage counters (reset daily via cron / background task)
    calls_today = Column(Integer, default=0, nullable=False)
    calls_total = Column(Integer, default=0, nullable=False)
    last_used   = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (UniqueConstraint("key_hash", name="uq_api_keys_hash"),)


class Session(Base):
    __tablename__ = "sessions"

    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    key_id      = Column(Integer, nullable=False, index=True)
    tier        = Column(Enum(Tier), nullable=False)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())
    last_active = Column(DateTime(timezone=True), server_default=func.now())
    config_json = Column(Text, nullable=False)    # serialised DAEGConfig
    is_active   = Column(Boolean, default=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def generate_api_key(tier: Tier) -> str:
    prefix = (
        settings.KEY_PREFIX_PREMIUM if tier == Tier.PREMIUM
        else settings.KEY_PREFIX_TRIAL
    )
    token = secrets.token_urlsafe(32)
    return f"{prefix}{token}"


async def create_api_key(
    db: AsyncSession, email: str, tier: Tier
) -> tuple[str, APIKey]:
    """Generate, hash, and persist a new API key. Returns (raw_key, db_row)."""
    raw  = generate_api_key(tier)
    row  = APIKey(
        key_hash   = _hash_key(raw),
        key_prefix = raw[:8],
        email      = email,
        tier       = tier,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return raw, row


async def lookup_key(db: AsyncSession, raw: str) -> APIKey | None:
    """Find an active APIKey row by raw key value."""
    from sqlalchemy import select
    h   = _hash_key(raw)
    res = await db.execute(
        select(APIKey).where(APIKey.key_hash == h, APIKey.is_active == True)
    )
    return res.scalar_one_or_none()


async def increment_usage(db: AsyncSession, key_row: APIKey) -> None:
    key_row.calls_today += 1
    key_row.calls_total += 1
    key_row.last_used    = datetime.now(timezone.utc)
    await db.commit()


# ── Schema bootstrap ──────────────────────────────────────────────────────────

async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
