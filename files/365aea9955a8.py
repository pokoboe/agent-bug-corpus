"""Process-wide rate limiting (ADR-0018).

`shazam_bucket()` — ONE async token bucket shared by every job in the worker process,
acquired before each Shazam call. The per-job `music_concurrency` semaphore bounds
in-flight calls; this bucket bounds the SUSTAINED cross-job rate — without it, K
parallel backfill jobs multiply Shazam pressure K-fold (ADR-0016 §6's backfill blocker).
"""

import asyncio
import time

from app.core.config import get_settings


class TokenBucket:
    """Classic token bucket on the event-loop clock. `acquire()` waits until a token
    is available; refill is continuous at `rate` tokens/s up to `burst`."""

    def __init__(self, rate: float, burst: int) -> None:
        self._rate = max(0.01, float(rate))
        self._burst = max(1, int(burst))
        self._tokens = float(self._burst)
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:  # FIFO fairness; serializes token accounting
            while True:
                now = time.monotonic()
                self._tokens = min(
                    self._burst, self._tokens + (now - self._last) * self._rate
                )
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                await asyncio.sleep((1.0 - self._tokens) / self._rate)


_shazam: TokenBucket | None = None


def shazam_bucket() -> TokenBucket:
    """The process-wide Shazam bucket (lazy — settings are read once)."""
    global _shazam
    if _shazam is None:
        s = get_settings()
        _shazam = TokenBucket(s.music_global_rate, s.music_global_burst)
    return _shazam
