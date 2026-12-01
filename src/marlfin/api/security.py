"""API authentication (constant-time key check) and per-identity token-bucket rate limiting.

The limiter is in-process; behind multiple replicas use a shared store (e.g. Redis) instead.
"""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections.abc import Callable


def key_identity(key: str) -> str:
    """Stable, non-reversible identifier for logs/rate-limit buckets (never log the key)."""
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def check_key(candidate: str | None, valid_keys: list[str]) -> str | None:
    if not candidate:
        return None
    ok = False
    for k in valid_keys:  # do not short-circuit: constant work per configured key
        ok |= secrets.compare_digest(candidate.encode(), k.encode())
    return key_identity(candidate) if ok else None


class TokenBucket:
    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.clock = clock
        self._state: dict[str, tuple[float, float]] = {}  # identity -> (tokens, last_ts)
        self._lock = threading.Lock()

    def allow(self, identity: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        now = self.clock()
        with self._lock:
            tokens, last = self._state.get(identity, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._state[identity] = (tokens - 1.0, now)
                return True, 0.0
            self._state[identity] = (tokens, now)
            return False, (1.0 - tokens) / self.rate
