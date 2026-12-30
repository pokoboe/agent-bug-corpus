"""First-party image cache (ADR-0039 P5).

Third-party image hosts (Wikimedia, mzstatic, Discogs) block or throttle hotlinks —
40/65 artist tiles rendered broken. Instead of proxying per-request (backend must stay
thin), the WORKER downloads a chosen image once into the public `entity-images` bucket
and the DB stores our URL. Server-side fetch with a descriptive UA succeeds where the
browser hotlink 403s.

Service-role only (bucket writes bypass RLS); never raises — callers treat a None as
"keep the original URL" so enrichment stays additive.
"""

import ipaddress
import re
import urllib.parse

import httpx

BUCKET = "entity-images"
_UA = "RadioTranscribe/1.0 (non-commercial radio archive; contact: contact@example.org)"
# Wikimedia's robot policy 403s generic-client fetches of Special:FilePath redirects.
# The compliant path: ask the Commons API for the direct upload.wikimedia.org URL
# (descriptive UA + trivial volume), then download that.
_COMMONS_FILEPATH = re.compile(
    r"commons\.wikimedia\.org/wiki/Special:FilePath/(.+)$", re.IGNORECASE
)
_MAX_BYTES = 8 * 1024 * 1024
_EXT_BY_TYPE = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def is_cached_url(url: str | None) -> bool:
    """True when the URL already points at our storage (no re-caching needed)."""
    return bool(url) and f"/storage/v1/object/public/{BUCKET}/" in url


_BLOCKED_NAMES = {"localhost", "metadata.google.internal", "instance-data"}
_MAX_HOPS = 5


def _fetch_allowed(url: str) -> bool:
    """Defense-in-depth (security review 2026-07-19): https only, and never a literal
    private/loopback/link-local IP. URLs here come from enrichment APIs / the DB, not
    user input, and this runs only in worker/tooling — this is a blind-SSRF belt, not
    the primary control."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        return False
    host = (parts.hostname or "").lower()
    if host in _BLOCKED_NAMES or host.endswith(".localhost"):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return True  # a DNS name — NOT resolved here (see the caveat above)


def _resolve_commons(url: str) -> str:
    """Special:FilePath -> the direct upload.wikimedia.org URL via the Commons API."""
    m = _COMMONS_FILEPATH.search(url)
    if not m:
        return url
    name = urllib.parse.unquote(m.group(1))
    r = httpx.get(
        "https://commons.wikimedia.org/w/api.php",
        params={"action": "query", "titles": f"File:{name}",
                "prop": "imageinfo", "iiprop": "url", "format": "json"},
        headers={"User-Agent": _UA}, timeout=25,
    )
    r.raise_for_status()
    for page in (r.json().get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("url"):
            return info["url"]
    return url


def cache_to_storage(client, url: str, key: str) -> str | None:
    """Download `url` and store it as `{key}{ext}` in the public bucket.

    Returns the public URL, or None on any failure (bad type, too big, network).
    `key` is extension-less (e.g. "artists/<uuid>"); the extension follows the
    served content-type. Upsert — re-caching the same key is idempotent.
    """
    try:
        if not _fetch_allowed(url):
            return None
        # Follow redirects BY HAND, checking every hop BEFORE the request is issued.
        # `follow_redirects=True` + a check on the final URL is not a control: httpx has
        # already talked to every intermediate host by the time you see where it ended, so a
        # 302 chain through http://169.254.169.254/ or a loopback admin port lands the
        # internal request and then bounces back to a public image. Streaming with an
        # incremental cap matters for the same reason — `resp.content` materialises the whole
        # body before any size check can reject it.
        target = _resolve_commons(url)
        if not _fetch_allowed(target):
            return None  # the Commons resolver's answer is input too
        body = bytearray()
        ctype = ext = None
        for _hop in range(_MAX_HOPS):
            with httpx.stream(
                "GET", target, headers={"User-Agent": _UA}, timeout=25, follow_redirects=False,
            ) as resp:
                if resp.is_redirect:
                    nxt = resp.headers.get("location") or ""
                    target = urllib.parse.urljoin(str(resp.url), nxt)
                    if not _fetch_allowed(target):
                        return None  # refuse the hop instead of discovering it afterwards
                    continue
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                ext = _EXT_BY_TYPE.get(ctype)
                if ext is None:
                    return None
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > _MAX_BYTES:
                    return None
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > _MAX_BYTES:
                        return None  # stop reading, never buffer past the cap
                break
        if not body or ext is None:
            return None
        path = f"{key}{ext}"
        client.storage.from_(BUCKET).upload(
            path, bytes(body),
            file_options={"content-type": ctype, "upsert": "true"},
        )
        public = client.storage.from_(BUCKET).get_public_url(path)
        return public.rstrip("?")  # supabase-py appends a bare '?' on some versions
    except Exception:  # noqa: BLE001 — cache is best-effort; caller keeps the origin URL
        return None
