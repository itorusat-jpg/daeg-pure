"""
api/config.py — Environment configuration for DAEG PURE API.
All secrets come from environment variables; defaults are for local development only.
"""

import os
from functools import lru_cache


class Settings:
    # Server
    APP_NAME: str        = "DAEG PURE API"
    APP_VERSION: str     = "1.0.0"
    DEBUG: bool          = os.getenv("DEBUG", "false").lower() == "true"
    HOST: str            = os.getenv("HOST", "0.0.0.0")
    PORT: int            = int(os.getenv("PORT", "8000"))

    # Database
    DATABASE_URL: str    = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://daeg:daeg_secret@db:5432/daeg_pure"
    )

    # Security
    SECRET_KEY: str      = os.getenv("SECRET_KEY", "change-me-in-production-32chars+")
    KEY_PREFIX_TRIAL: str   = "dt_"   # daeg trial
    KEY_PREFIX_PREMIUM: str = "dp_"   # daeg premium

    # Rate limits
    TRIAL_DAILY_LIMIT: int       = 1_000
    TRIAL_MAX_PARAMS: int        = 1_000_000    # 1M params max per request
    PREMIUM_MAX_PARAMS: int      = 500_000_000  # 500M params

    # Session
    SESSION_TTL_SECONDS: int     = 3_600        # 1 hour idle expiry
    MAX_SESSIONS_PER_KEY: int    = 5

    # CORS — tighten in production; override via ALLOWED_ORIGINS env var
    ALLOWED_ORIGINS: list[str]   = os.getenv(
        "ALLOWED_ORIGINS", "https://your-deployment-url"
    ).split(",")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
