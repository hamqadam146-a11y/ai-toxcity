"""Runtime settings loaded from environment variables (see .env.example)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("hamqadam.settings")

ROOT = Path(__file__).resolve().parent.parent

ROLES = ("service", "moderator", "admin")


@dataclass
class ApiKey:
    name: str
    role: str
    sha256: str


@dataclass
class Settings:
    env: str = "development"
    db_path: str = str(ROOT / "data" / "hamqadam_safety.db")
    model_path: str = str(ROOT / "models" / "current")
    encryption_key: str | None = None
    api_keys: list[ApiKey] = field(default_factory=list)
    retention_days: int = 90
    message_log_retention_hours: int = 48
    api_rate_limit_per_min: int = 6000
    sender_rate_limit_per_min: int = 60
    moderation_timeout_ms: int = 1500
    enable_demo: bool = True
    # "core" = only POST /v1/moderation/check (+ /health); "full" = admin, rules, metrics, dashboard and demo too
    api_mode: str = "core"
    cors_origins: list[str] = field(default_factory=list)
    log_level: str = "INFO"

    @property
    def is_production(self) -> bool:
        return self.env == "production"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _parse_keys(raw: str | None) -> list[ApiKey]:
    if not raw:
        return []
    data = json.loads(raw)
    keys = []
    for item in data:
        role = item.get("role")
        if role not in ROLES:
            raise ValueError(f"HQ_API_KEYS: invalid role {role!r} (allowed: {ROLES})")
        digest = item.get("sha256") or (hash_key(item["key"]) if item.get("key") else None)
        if not digest:
            raise ValueError("HQ_API_KEYS: each entry needs 'sha256' (preferred) or 'key'")
        keys.append(ApiKey(name=item.get("name", role), role=role, sha256=digest.lower()))
    return keys


def load_settings() -> Settings:
    env = os.getenv("HQ_ENV", "development").lower()
    s = Settings(
        env=env,
        db_path=os.getenv("HQ_DB_PATH", Settings.db_path),
        model_path=os.getenv("HQ_MODEL_PATH", Settings.model_path),
        encryption_key=os.getenv("HQ_ENCRYPTION_KEY") or None,
        api_keys=_parse_keys(os.getenv("HQ_API_KEYS")),
        retention_days=int(os.getenv("HQ_RETENTION_DAYS", "90")),
        message_log_retention_hours=int(os.getenv("HQ_MESSAGE_LOG_RETENTION_HOURS", "48")),
        api_rate_limit_per_min=int(os.getenv("HQ_API_RATE_LIMIT_PER_MIN", "6000")),
        sender_rate_limit_per_min=int(os.getenv("HQ_SENDER_RATE_LIMIT_PER_MIN", "60")),
        moderation_timeout_ms=int(os.getenv("HQ_MODERATION_TIMEOUT_MS", "1500")),
        enable_demo=os.getenv("HQ_ENABLE_DEMO", "true" if env != "production" else "false").lower() == "true",
        api_mode=os.getenv("HQ_API_MODE", "core").lower(),
        cors_origins=[o.strip() for o in os.getenv("HQ_CORS_ORIGINS", "").split(",") if o.strip()],
        log_level=os.getenv("HQ_LOG_LEVEL", "INFO"),
    )
    if s.is_production:
        problems = []
        if not s.encryption_key:
            problems.append("HQ_ENCRYPTION_KEY is required in production")
        if not s.api_keys:
            problems.append("HQ_API_KEYS is required in production")
        if s.enable_demo:
            problems.append("HQ_ENABLE_DEMO must be false in production")
        if problems:
            raise RuntimeError("Refusing to start: " + "; ".join(problems))
    elif not s.api_keys:
        log.warning("No HQ_API_KEYS configured - using INSECURE development keys "
                    "(dev-service-key / dev-moderator-key / dev-admin-key). Never use these in production.")
        s.api_keys = [ApiKey("dev-service", "service", hash_key("dev-service-key")),
                      ApiKey("dev-moderator", "moderator", hash_key("dev-moderator-key")),
                      ApiKey("dev-admin", "admin", hash_key("dev-admin-key"))]
    return s
