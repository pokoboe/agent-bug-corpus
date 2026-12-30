"""Supabase service client for the worker.

The worker talks to Postgres ONLY through supabase-py (PostgREST / RPC) — never
raw SQL or an ORM. It uses the service-role key, so RLS is bypassed; the worker
is trusted to read/write job state, pipeline_stages and result tables.
"""

import os
import ssl as _ssl
import tempfile
from functools import lru_cache
from pathlib import PurePosixPath

from supabase import Client, create_client

from app.core.config import get_settings

# A system HTTP proxy must NOT intercept the worker's localhost traffic (Supabase, Redis,
# Ollama) — it mangles it ("incomplete chunked read" / 502). Bypass the proxy for localhost
# only (external MusicBrainz/Shazam still use it). See backend/app/core/supabase.py.
for _var in ("NO_PROXY", "no_proxy"):
    _hosts = {h.strip() for h in os.environ.get(_var, "").split(",") if h.strip()}
    os.environ[_var] = ",".join(sorted(_hosts | {"localhost", "127.0.0.1", "::1"}))

# httpx builds a fresh SSL context per client (loads the cert bundle, ~0.8 s here).
# Memoize it so all clients reuse one context (≈0 ms after first); TLS unchanged. See the
# backend's supabase.py for the full rationale. (Worker uses a cached service client, so
# the win is mostly the first call + any reconnect — applied for consistency.)
import httpx._transports.default as _httpx_default  # noqa: E402

_orig_create_ssl_context = _httpx_default.create_ssl_context


@lru_cache(maxsize=16)
def _memo_ssl_context(verify, cert, trust_env):
    return _orig_create_ssl_context(verify=verify, cert=cert, trust_env=trust_env)


def _fast_create_ssl_context(verify=True, cert=None, trust_env=True):
    if isinstance(verify, _ssl.SSLContext):
        return verify
    try:
        return _memo_ssl_context(verify, cert, trust_env)
    except TypeError:
        return _orig_create_ssl_context(verify=verify, cert=cert, trust_env=trust_env)


_httpx_default.create_ssl_context = _fast_create_ssl_context


@lru_cache
def get_service_client() -> Client:
    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_service_role_key)


def download_to_tempfile(client: Client, bucket: str, path: str) -> str:
    """Download a private-bucket object to a local temp file; return its path.

    The extension is preserved so PyAV/CTranslate2 can sniff the container.
    The caller owns the file and MUST delete it when done.
    """
    data = client.storage.from_(bucket).download(path)
    suffix = PurePosixPath(path).suffix or ".bin"
    fd, tmp = tempfile.mkstemp(prefix="rt-audio-", suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return tmp
