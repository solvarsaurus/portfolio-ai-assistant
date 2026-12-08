"""Request guard: body size, client IP from a trusted proxy, per-IP token bucket.

Self-contained on purpose: it imports only the stdlib and third-party packages, so other
projects can copy it with its tests. Call `guard(...)` first in each route that costs money.
"""

import math
from collections.abc import Callable

from starlette.requests import Request
from starlette.responses import JSONResponse

MAX_BODY_BYTES = 4096


class TokenBucket:
    """In-memory buckets, one per key. Per process: run one worker."""

    def __init__(
        self,
        capacity: float,
        refill_per_s: float,
        now: Callable[[], float],
        max_keys: int = 10_000,
    ) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self.now = now
        self.max_keys = max_keys
        self.buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, at)

    def _tokens(self, key: str, t: float) -> float:
        tokens, at = self.buckets.get(key, (self.capacity, t))
        return min(self.capacity, tokens + (t - at) * self.refill_per_s)

    def take(self, key: str) -> int:
        """Take one token. Return 0 when allowed, else the seconds to wait."""
        t = self.now()
        if key not in self.buckets and len(self.buckets) >= self.max_keys:
            full = [k for k in self.buckets if self._tokens(k, t) >= self.capacity]
            for k in full:
                del self.buckets[k]
        tokens = self._tokens(key, t)
        if tokens >= 1:
            self.buckets[key] = (tokens - 1, t)
            return 0
        self.buckets[key] = (tokens, t)
        return max(1, math.ceil(round((1 - tokens) / self.refill_per_s, 6)))


def client_ip(request: Request, trusted_proxies: frozenset[str]) -> str:
    """The first X-Forwarded-For entry, but only when the peer is a trusted proxy."""
    peer = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for")
    if peer in trusted_proxies and forwarded:
        return forwarded.split(",")[0].strip()
    return peer


def guard(
    request: Request,
    bucket: TokenBucket,
    trusted_proxies: frozenset[str],
    max_body: int = MAX_BODY_BYTES,
) -> JSONResponse | None:
    """None when the request may go on, else the refusal to send. Reads headers only."""
    length = request.headers.get("content-length")
    if length is None:
        return JSONResponse({"detail": "Content-Length required"}, status_code=411)
    if not length.isdigit():
        return JSONResponse({"detail": "bad Content-Length"}, status_code=400)
    if int(length) > max_body:
        return JSONResponse({"detail": "body too large"}, status_code=413)
    wait = bucket.take(client_ip(request, trusted_proxies))
    if wait:
        return JSONResponse(
            {"detail": "rate limited"}, status_code=429, headers={"Retry-After": str(wait)}
        )
    return None
