"""ISRC -> MusicBrainz recording MBID enrichment (ADR-0018).

Runs as a best-effort step of the ENTITY_RESOLUTION job (blocking; the runner calls it
via asyncio.to_thread). Every ISRC is resolved ONCE per archive lifetime through the
`isrc_mbid_cache` table — `not_found` is cached too, so MusicBrainz (a ~1 req/s shared
community service) is hit at most once per distinct ISRC ever.

1:many policy (ADR-0018): one returned recording -> use it; several -> take the first
and keep ALL candidates in the cache row for later human/M3 refinement. Heuristics
never mint canonical ids beyond that recorded, auditable choice.
"""


import httpx

from app.core.config import get_settings
from app.core.ratelimit import musicbrainz_wait


def _musicbrainz_lookup(isrc: str, s) -> list[str]:
    """All recording MBIDs MusicBrainz knows for the ISRC ([] = not found).
    Raises on network/HTTP errors other than 404 (caller decides)."""
    musicbrainz_wait(s.musicbrainz_rate_s)  # process-wide etiquette gate (core.ratelimit)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/isrc/{isrc}",
        params={"fmt": "json"},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    if resp.status_code == 404:  # ISRC unknown to MusicBrainz
        return []
    resp.raise_for_status()
    recs = resp.json().get("recordings") or []
    return [r["id"] for r in recs if r.get("id")]


def enrich_recording_mbids(client, recording_id: str, s=None) -> dict:
    """Resolve MBIDs for all of the recording's ISRC tracks lacking one.

    `client` = service-role supabase client. Returns PII-free counts. Each track:
    cache hit -> reuse; miss -> one MusicBrainz call, cached forever (incl. not_found).
    """
    s = s or get_settings()
    counts = {"mbid_resolved": 0, "mbid_cached_hits": 0, "mbid_not_found": 0, "mbid_errors": 0}
    if not s.mbid_enrichment_enabled:
        return counts

    rows = (
        client.table("tracks")
        .select("id, isrc")
        .eq("recording_id", recording_id)
        .is_("mbid", "null")
        .neq("isrc", "null")
        .execute()
        .data
        or []
    )
    by_isrc: dict[str, list[str]] = {}
    for r in rows:
        if r.get("isrc"):
            by_isrc.setdefault(r["isrc"].strip().upper(), []).append(r["id"])

    for isrc, track_ids in by_isrc.items():
        cached = (
            client.table("isrc_mbid_cache")
            .select("mbid, status")
            .eq("isrc", isrc)
            .limit(1)
            .execute()
            .data
        )
        if cached:
            counts["mbid_cached_hits"] += 1
            mbid = cached[0].get("mbid")
        else:
            try:
                candidates = _musicbrainz_lookup(isrc, s)
            except Exception:  # noqa: BLE001 — enrichment is additive; don't cache errors
                counts["mbid_errors"] += 1
                continue
            mbid = candidates[0] if candidates else None
            client.table("isrc_mbid_cache").upsert(
                {
                    "isrc": isrc,
                    "mbid": mbid,
                    "candidates": candidates,
                    "status": "resolved" if mbid else "not_found",
                },
                on_conflict="isrc",
            ).execute()
        if mbid:
            for tid in track_ids:
                client.table("tracks").update({"mbid": mbid}).eq("id", tid).execute()
                counts["mbid_resolved"] += 1
        else:
            counts["mbid_not_found"] += 1
    return counts
