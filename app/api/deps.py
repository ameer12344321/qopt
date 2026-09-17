"""FastAPI dependencies (SPEC sections 5, 8.2, 8.3).

* ``require_tenant``  — ``X-API-Key`` -> tenant dict; missing/unknown/revoked
  -> 401 ``UNAUTHORIZED``; disabled tenant -> 403 ``FORBIDDEN_TIER`` (a
  legacy wire code: see ``errors.ForbiddenTierError``).
* ``require_admin``   — ``X-Admin-Key`` vs ``settings.admin_key`` in constant
  time; an unset admin key disables the admin routes (401 always).
* ``rate_limit``      — per-tenant token bucket (capacity =
  ``settings.rate_per_minute``, refill rate/60 per second, monotonic clock)
  -> 429 ``RATE_LIMITED`` with ``Retry-After`` >= 1.  State lives on
  ``app.state.rate_limiter``.
* ``check_quota``     — POST /v1/jobs only: jobs created since UTC midnight
  >= ``settings.jobs_per_day`` -> 429 ``QUOTA_EXCEEDED``.  Unlimited by
  default (``jobs_per_day is None``), in which case no query is made.

There are no plans or tiers: both limits are deployment-wide and identical
for every tenant, and no feature of the service is gated on who is calling.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import Depends, Header, Request

from app.config import Settings
from app.errors import (
    ForbiddenTierError,
    QuotaExceededError,
    RateLimitedError,
    UnauthorizedError,
)
from app.security import constant_time_equals, sha256_hash
from app.store import jobs as jobs_repo
from app.store import tenants as tenants_repo


class TokenBucketLimiter:
    """In-process per-tenant token bucket.  ``acquire`` is thread-safe."""

    def __init__(self, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, list[float]] = {}  # tenant_id -> [tokens, last_ts]

    def acquire(self, key: str, rate_per_minute: int, cost: float = 1.0) -> tuple[bool, int]:
        """Returns (allowed, retry_after_s)."""
        capacity = float(max(1, int(rate_per_minute)))
        refill_per_s = capacity / 60.0
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = [capacity, now]
                self._buckets[key] = bucket
            tokens, last = bucket
            tokens = min(capacity, tokens + (now - last) * refill_per_s)
            if tokens >= cost:
                bucket[0] = tokens - cost
                bucket[1] = now
                return True, 0
            bucket[0] = tokens
            bucket[1] = now
            deficit = cost - tokens
            retry = max(1, int(math.ceil(deficit / refill_per_s)))
            return False, retry

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def require_tenant(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    key = (x_api_key or "").strip()
    if not key:
        raise UnauthorizedError("Missing X-API-Key header.")
    tenant = tenants_repo.lookup_by_key_hash(sha256_hash(key), db_path=settings.db_path)
    if tenant is None:
        raise UnauthorizedError("Unknown or revoked API key.")
    if tenant.get("disabled"):
        raise ForbiddenTierError(
            "This tenant is disabled; contact support to re-enable it.",
            details={"tenant_id": tenant["id"], "disabled": True},
        )
    request.state.tenant = tenant
    return tenant


def require_admin(
    request: Request,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> None:
    settings: Settings = request.app.state.settings
    configured = settings.admin_key
    if not configured:
        raise UnauthorizedError(
            "Admin routes are disabled on this deployment (QOPT_ADMIN_KEY is not set)."
        )
    candidate = (x_admin_key or "").strip()
    if not candidate or not constant_time_equals(candidate, configured):
        raise UnauthorizedError("Missing or invalid X-Admin-Key header.")


def rate_limit(
    request: Request, tenant: dict[str, Any] = Depends(require_tenant)
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    limiter: TokenBucketLimiter = request.app.state.rate_limiter
    rate = int(settings.rate_per_minute)
    allowed, retry_after = limiter.acquire(str(tenant["id"]), rate)
    if not allowed:
        raise RateLimitedError(
            f"Rate limit of {rate} requests/minute exceeded; retry in {retry_after} s.",
            retry_after_s=retry_after,
            details={"rate_per_minute": rate},
        )
    return tenant


def utc_midnight_iso() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT00:00:00.000Z")


def check_quota(
    request: Request, tenant: dict[str, Any] = Depends(rate_limit)
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    quota = settings.jobs_per_day
    if quota is not None:
        used = jobs_repo.count_jobs_since(str(tenant["id"]), utc_midnight_iso(), db_path=settings.db_path)
        if used >= quota:
            raise QuotaExceededError(
                f"This deployment allows {quota} jobs per day (UTC); {used} already "
                f"submitted today. Try again after UTC midnight, or ask your operator "
                f"to raise QOPT_JOBS_PER_DAY.",
                details={"jobs_per_day": quota, "used_today": used},
            )
    return tenant


__all__ = [
    "TokenBucketLimiter",
    "check_quota",
    "get_settings_dep",
    "rate_limit",
    "require_admin",
    "require_tenant",
    "utc_midnight_iso",
]
