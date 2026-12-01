"""Shared fixed-window rate limiter on Redis, so limits hold across API replicas.

Fixed window (not token bucket): simpler and atomic via MULTI, at the cost of allowing up to
2x the limit across a window boundary. The key is created with its TTL in the same transaction,
so a crashed client can never leave an immortal counter.
"""


class RedisRateLimiter:
    def __init__(self, client, per_minute: int, window_s: int = 60, prefix: str = "marlfin:rl:"):
        self.r = client
        self.limit = per_minute
        self.window = window_s
        self.prefix = prefix

    def allow(self, identity: str) -> tuple[bool, float]:
        key = f"{self.prefix}{identity}"
        pipe = self.r.pipeline(transaction=True)
        pipe.set(key, 0, nx=True, ex=self.window)
        pipe.incr(key)
        pipe.ttl(key)
        _, count, ttl = pipe.execute()
        if count <= self.limit:
            return True, 0.0
        return False, float(ttl if ttl and ttl > 0 else self.window)
