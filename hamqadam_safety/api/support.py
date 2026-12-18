"""Auth (API keys + RBAC), rate limiting and Prometheus metrics."""
from __future__ import annotations

import hmac
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from ..settings import ROLES, hash_key

ROLE_RANK = {r: i for i, r in enumerate(ROLES)}  # service < moderator < admin


@dataclass
class Principal:
    name: str
    role: str


def authenticate(request: Request, x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Principal:
    if not x_api_key:
        raise HTTPException(401, detail={"error_code": "UNAUTHENTICATED", "message": "X-API-Key header required"})
    digest = hash_key(x_api_key)
    for k in request.app.state.settings.api_keys:
        if hmac.compare_digest(k.sha256, digest):
            return Principal(k.name, k.role)
    raise HTTPException(401, detail={"error_code": "UNAUTHENTICATED", "message": "invalid API key"})


def require(*roles: str):
    """Dependency: principal must have one of ``roles`` (admin is always allowed)."""
    def dep(p: Principal = Depends(authenticate)) -> Principal:
        if p.role == "admin" or p.role in roles:
            return p
        raise HTTPException(403, detail={"error_code": "FORBIDDEN", "message": f"role {p.role} cannot access this resource"})
    return dep


class RateLimiter:
    """Sliding-window-ish token bucket per key (in-process). Put an API gateway limit in front for multi-host setups."""

    def __init__(self, per_minute: int, max_keys: int = 200_000):
        self.rate = per_minute / 60.0
        self.capacity = float(per_minute)
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.pop(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            ok = tokens >= 1.0
            if ok:
                tokens -= 1.0
            self._buckets[key] = (tokens, now)
            if len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
            retry_after = 0.0 if ok else (1.0 - tokens) / self.rate
            return ok, retry_after


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.decisions = Counter("hq_moderation_decisions_total", "Moderation decisions", ["decision", "error_code", "content_type"],
                                 registry=self.registry)
        self.latency = Histogram("hq_moderation_latency_seconds", "Moderation latency",
                                 buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5), registry=self.registry)
        self.failures = Counter("hq_moderation_failures_total", "Moderation failures (fail-closed responses)", ["reason"],
                                registry=self.registry)
        self.replays = Counter("hq_idempotent_replays_total", "Idempotent replays", registry=self.registry)
        self.rate_limited = Counter("hq_rate_limited_total", "Rate limited requests", ["scope"], registry=self.registry)
        self.reviews = Counter("hq_review_outcomes_total", "Admin review outcomes", ["outcome", "category"], registry=self.registry)
        self.model_ready = Gauge("hq_model_ready", "1 if the intent model is loaded", registry=self.registry)
