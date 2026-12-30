"""Transient-error retry for Supabase / httpx I/O on the worker's hot path.

A multi-minute transcribe makes many small Supabase calls (per-chunk resume saves, heartbeats,
stage updates). The LOCAL Supabase fronts PostgREST with Kong, which closes idle keep-alive
connections after ~60-75 s — so a call made after a long GPU/Demucs stretch can reuse a
half-closed socket and raise ``httpx.ReadError`` (and friends). supabase-py surfaces these raw.
A SINGLE such blip must not sink the whole job (observed 2026-06-28: a per-chunk save ReadError
failing an otherwise-healthy 113-min transcribe).

``retry_transient`` retries an IDEMPOTENT call with exponential backoff. Use it for upserts,
updates, selects, and RPCs that are safe to repeat. Do NOT wrap a plain INSERT: a ReadError can
arrive AFTER the row was written (the failure was reading the response), so a blind retry would
duplicate. Inserts are made safe instead by the job-level retry (finalize clears-then-inserts).
"""

import time

import httpx

# httpx.TransportError is the base of every "the connection misbehaved" failure: ReadError,
# ConnectError, ConnectTimeout, ReadTimeout, WriteError, WriteTimeout, PoolTimeout,
# RemoteProtocolError. Status errors (4xx/5xx) are NOT TransportErrors and are not retried here.
TRANSIENT_ERRORS = (httpx.TransportError,)


def retry_transient(fn, *args, attempts: int = 3, base_delay: float = 0.4,
                    cap: float = 4.0, **kwargs):
    """Call ``fn(*args, **kwargs)``, retrying on a transient httpx transport error with
    exponential backoff (``min(base_delay * 2**i, cap)``). Re-raises the last error once
    ``attempts`` are exhausted. Sync (run it via ``asyncio.to_thread`` off the event loop)."""
    last: Exception | None = None
    for i in range(max(1, attempts)):
        try:
            return fn(*args, **kwargs)
        except TRANSIENT_ERRORS as exc:
            last = exc
            if i < attempts - 1:
                time.sleep(min(base_delay * (2 ** i), cap))
    raise last  # type: ignore[misc]
