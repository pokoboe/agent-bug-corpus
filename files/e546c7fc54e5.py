"""Artist image enrichment (Phase-2, ADR-0029) — best-effort, open sources only.

A step of the ENTITY_RESOLUTION job (after MBID enrichment), run via asyncio.to_thread.
For each canonical artist of the recording's tracks that still lacks an image:

  1. MusicBrainz artist -> Wikidata (P18) -> Wikimedia Commons image  (open, no key)
  2. Discogs artist image                                             (only if a token is set)
  3. Shazam coverart already in tracks.provider_payload               (zero-cost fallback)

Persisted to `artists.image_url` (+ `image_source`). MusicBrainz/Wikidata calls are
process-wide rate-limited (community etiquette). Once an artist has an image it is never
re-fetched. Fully additive — any failure just leaves the monogram fallback in the UI.
The image is rendered MONOCHROME (duotone) on the public tile, so a release cover from
Shazam reads fine as a fallback.
"""


import httpx

from app.core.config import get_settings
from app.core.ratelimit import musicbrainz_wait
from app.pipeline.image_cache import cache_to_storage, is_cached_url


def _throttle(s) -> None:
    """Reuse the MusicBrainz etiquette window for all open-data calls — via the ONE
    process-wide gate, not a private copy (see `core.ratelimit.musicbrainz_wait`)."""
    musicbrainz_wait(s.musicbrainz_rate_s)


def cover_key(recording_id: str, start_sec) -> str:
    """Stable storage key for a track's cached cover.

    NOT `covers/{track_id}`: `clear_results` deletes and re-inserts `tracks` on every
    finalize, so each re-run minted a fresh UUID, uploaded a new object and orphaned the
    old one in a PUBLIC bucket that nothing enumerates or reaps — while the freshly
    inserted row carried the raw third-party URL again, so the download was repeated too.
    The recording + the track's start second survive a re-run, so the cache does too."""
    return f"covers/{recording_id}-{round(float(start_sec or 0.0), 2)}"


def _all_rows(query_fn, page: int = 1000) -> list[dict]:
    """Every row of a repo-wide sweep, not just the first PostgREST page.

    Both sweeps issued one unbounded `.select()`. PostgREST caps a response at the server's
    `db-max-rows` (1000 on Supabase), so past that the sweep silently walked only the first
    page and reported completion — and since it is re-run by hand, it re-walked the SAME
    page forever while the tail was never enriched. `query_fn(offset)` must return a fresh
    query (filters included); paging stops on a short page."""
    out: list[dict] = []
    offset = 0
    while True:
        rows = query_fn(offset).range(offset, offset + page - 1).execute().data or []
        out.extend(rows)
        if len(rows) < page:
            return out
        offset += page


def _mb_artist_mbid(name: str, s) -> str | None:
    """Confident MusicBrainz artist MBID for a name ([] / low score -> None)."""
    _throttle(s)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/artist",
        params={"query": f'artist:"{name}"', "fmt": "json", "limit": 1},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    resp.raise_for_status()
    arts = resp.json().get("artists") or []
    # Only trust a high-confidence match — name collisions would mint the wrong photo.
    if arts and int(arts[0].get("score") or 0) >= 90:
        return arts[0].get("id")
    return None


def _wikidata_image(mbid: str, s) -> str | None:
    """MusicBrainz artist (url-rels) -> Wikidata QID -> P18 -> Commons image URL."""
    _throttle(s)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/artist/{mbid}",
        params={"fmt": "json", "inc": "url-rels"},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    resp.raise_for_status()
    qid = None
    for rel in resp.json().get("relations") or []:
        if rel.get("type") == "wikidata":
            url = (rel.get("url") or {}).get("resource", "")
            if "wikidata.org" in url:
                qid = url.rstrip("/").split("/")[-1]
                break
    if not qid:
        return None
    _throttle(s)
    wd = httpx.get(
        "https://www.wikidata.org/w/api.php",
        params={"action": "wbgetclaims", "entity": qid, "property": "P18", "format": "json"},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    wd.raise_for_status()
    claims = (wd.json().get("claims") or {}).get("P18") or []
    if not claims:
        return None
    try:
        fname = claims[0]["mainsnak"]["datavalue"]["value"]
    except (KeyError, IndexError, TypeError):
        return None
    # Special:FilePath redirects to the actual Commons file; <img> follows it.
    return "https://commons.wikimedia.org/wiki/Special:FilePath/" + httpx.URL(
        path=fname.replace(" ", "_")
    ).path.lstrip("/")


def _discogs_image(name: str, s) -> str | None:
    """Discogs artist thumbnail — needs a user token (image URLs are auth-gated)."""
    token = getattr(s, "discogs_token", None)
    if not token:
        return None
    _throttle(s)
    resp = httpx.get(
        "https://api.discogs.com/database/search",
        params={"q": name, "type": "artist", "per_page": 1, "token": token},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    if resp.status_code != 200:
        return None
    results = resp.json().get("results") or []
    if not results:
        return None
    # Name-collision guard (mirrors the MusicBrainz score>=90 gate): only accept Discogs's
    # top hit when its title matches the artist name, so a same-named act can't mint the
    # wrong person's photo onto a permanent public page.
    if (results[0].get("title") or "").strip().casefold() != name.strip().casefold():
        return None
    return results[0].get("cover_image") or results[0].get("thumb")


def _shazam_coverart(payloads: list[dict]) -> str | None:
    """The coverart Shazam already returned for one of the artist's tracks (in DB)."""
    for p in payloads:
        imgs = (p or {}).get("images") or {}
        url = imgs.get("coverarthq") or imgs.get("coverart")
        if url:
            return url
    return None


def enrich_artist_images(client, recording_id: str, s=None) -> dict:
    """Resolve images for this recording's canonical artists that lack one.

    `client` = service-role supabase client. Returns PII-free counts.
    """
    s = s or get_settings()
    counts = {"art_img_resolved": 0, "art_img_skipped": 0, "art_img_errors": 0}
    if not getattr(s, "artist_image_enabled", True):
        return counts

    rows = (
        client.table("tracks")
        .select("artist_id, provider_payload, artists(id, name, mbid, image_url)")
        .eq("recording_id", recording_id)
        .not_.is_("artist_id", "null")
        .execute()
        .data
        or []
    )
    # Group: artist -> its record + any Shazam coverart payloads from its tracks.
    artists: dict[str, dict] = {}
    covers: dict[str, list[dict]] = {}
    for r in rows:
        a = r.get("artists") or {}
        aid = a.get("id")
        if not aid:
            continue
        artists.setdefault(aid, a)
        if r.get("provider_payload"):
            covers.setdefault(aid, []).append(r["provider_payload"])

    for aid, a in artists.items():
        if a.get("image_url"):
            counts["art_img_skipped"] += 1
            continue
        url, source = None, None
        try:
            mbid = a.get("mbid") or _mb_artist_mbid(a.get("name") or "", s)
            if mbid:
                url = _wikidata_image(mbid, s)
                source = "wikidata" if url else None
            if not url:
                url = _discogs_image(a.get("name") or "", s)
                source = "discogs" if url else source
            if not url:
                url = _shazam_coverart(covers.get(aid, []))
                source = "shazam" if url else source
        except Exception:  # noqa: BLE001 — additive enrichment, never fail the job
            counts["art_img_errors"] += 1
            continue
        if url:
            # ADR-0039 P5: store OUR copy, never a hotlink (third-party hosts 403
            # browser hotlinks). On cache failure keep the origin URL — better a
            # sometimes-broken image than none.
            cached = cache_to_storage(client, url, f"artists/{aid}")
            client.table("artists").update(
                {"image_url": cached or url, "image_source": source}
            ).eq("id", aid).execute()
            counts["art_img_resolved"] += 1

    counts.update(cache_track_covers(client, recording_id))
    return counts


def fill_missing_artist_images(client, s=None) -> dict:
    """Repo-wide sweep: resolve images for artists that have NONE.

    Closes the one-shot gap: `enrich_artist_images` runs at entity_resolution time,
    so an artist whose tracks are linked LATER (moderator confirms an identity, the
    announce recognizer's proposal is accepted) was never enriched and nothing
    retried. Same chain (MB->Wikidata -> Discogs -> a Shazam coverart from ANY of the
    artist's tracks), cached first-party. Idempotent; called from
    `tooling/cache_entity_images.py`.
    """
    s = s or get_settings()
    counts = {"filled": 0, "no_source": 0, "errors": 0}
    artists = _all_rows(
        lambda _o: client.table("artists").select("id, name, mbid")
        .is_("image_url", "null").eq("status", "active").order("id")
    )
    for a in artists:
        try:
            # Same ORDER as the primary chain (`enrich_artist_images`): a portrait first,
            # a record sleeve only as the last resort. Trying the cheap Shazam cover art
            # first was faster but gave most swept artists an ALBUM COVER as their portrait —
            # and permanently, since the sweep only selects rows where `image_url is null`,
            # so the same artist looks different depending on which path filled them in.
            url, source = None, None
            mbid = a.get("mbid") or _mb_artist_mbid(a.get("name") or "", s)
            if mbid:
                url = _wikidata_image(mbid, s)
                source = "wikidata" if url else None
            if not url:
                url = _discogs_image(a.get("name") or "", s)
                source = "discogs" if url else None
            if not url:  # last resort: album art the DB already holds (no external call)
                rows = (
                    client.table("tracks").select("images:provider_payload->images")
                    .eq("artist_id", a["id"]).not_.is_("provider_payload", "null")
                    .limit(10).execute().data or []
                )
                url = _shazam_coverart([{"images": r.get("images")} for r in rows])
                source = "shazam" if url else None
        except Exception:  # noqa: BLE001 — additive sweep, keep going
            counts["errors"] += 1
            continue
        if not url:
            counts["no_source"] += 1
            continue
        cached = cache_to_storage(client, url, f"artists/{a['id']}")
        client.table("artists").update(
            {"image_url": cached or url, "image_source": source}
        ).eq("id", a["id"]).execute()
        counts["filled"] += 1
    return counts


def _mb_release_mbid_from_recording(recording_mbid: str, s) -> str | None:
    """A MusicBrainz RECORDING mbid -> the mbid of one release it appears on. The
    announcement-recognizer / setlist fusion (announce.mb_resolve) stores RECORDING
    mbids, but Cover Art Archive is keyed by RELEASE — this is the extra hop."""
    _throttle(s)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/recording/{recording_mbid}",
        params={"fmt": "json", "inc": "releases"},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    resp.raise_for_status()
    releases = resp.json().get("releases") or []
    return releases[0]["id"] if releases else None


def _mb_release_search(artist: str, title: str, s) -> str | None:
    """Best-guess release mbid for an (artist, title) pair with no recording mbid to hop
    from (a hand-typed override with no MB lookup behind it). High score bar — a wrong
    cover on a public page is worse than no cover."""
    if not (artist and title):
        return None
    _throttle(s)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/release",
        params={"query": f'artist:"{artist}" AND recording:"{title}"', "fmt": "json", "limit": 1},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    resp.raise_for_status()
    rels = resp.json().get("releases") or []
    if rels and int(rels[0].get("score") or 0) >= 90:
        return rels[0].get("id")
    return None


def _cover_art_archive_front(release_mbid: str, s) -> str | None:
    """Cover Art Archive's front image for a release, or None — most non-major releases
    simply have none there, which is a normal 404, not a failure. No `_throttle` here:
    that limiter paces MusicBrainz/Wikidata etiquette specifically; Cover Art Archive is
    a separate Internet Archive service with its own (much more permissive) limits."""
    resp = httpx.get(
        f"https://coverartarchive.org/release/{release_mbid}/front",
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s, follow_redirects=True,
    )
    return str(resp.url) if resp.status_code == 200 else None


def fill_missing_track_covers(client, s=None) -> dict:
    """Repo-wide sweep: resolve cover art for a track whose identity came from a
    CONFIRMED `track_overrides` row (an accepted announcement-recognizer proposal, or a
    hand-typed editor fix) rather than Shazam.

    `apply_track_overrides` (ADR-0026, read layer) never touches `cover_url` — only
    identity fields — and `cache_track_covers` only re-points an ALREADY-set URL. So a
    track corrected after the fact stays blank forever otherwise (REC-0496f4db: every
    one of the owner's 9 corrected tracks published with no image). Matched by time
    overlap per recording (track_overrides has no track_id FK — ADR-0026's durable key
    is the time window). Additive + idempotent; a release absent from Cover Art Archive
    just stays uncovered, never an error."""
    s = s or get_settings()
    counts = {"filled": 0, "no_source": 0, "errors": 0}
    blank = _all_rows(
        lambda _o: client.table("tracks").select("id, recording_id, start_sec, end_sec")
        .is_("cover_url", "null").order("id")
    )
    by_recording: dict[str, list[dict]] = {}
    for t in blank:
        by_recording.setdefault(t["recording_id"], []).append(t)

    for rid, tracks in by_recording.items():
        overrides = (
            client.table("track_overrides")
            .select("start_sec,end_sec,artist,title,mbid")
            .eq("recording_id", rid).eq("status", "confirmed").execute().data or []
        )
        if not overrides:
            continue
        for t in tracks:
            ts, te = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
            best, best_ov = None, 0.0
            for ov in overrides:
                os_ = float(ov.get("start_sec") or 0.0)
                oe = float(ov.get("end_sec") or os_)
                amt = max(0.0, min(te, oe) - max(ts, os_))
                if amt > best_ov:
                    best, best_ov = ov, amt
            if best is None:
                continue
            try:
                release_mbid = None
                if best.get("mbid"):
                    release_mbid = _mb_release_mbid_from_recording(str(best["mbid"]), s)
                if not release_mbid:
                    release_mbid = _mb_release_search(best.get("artist"), best.get("title"), s)
                url = _cover_art_archive_front(release_mbid, s) if release_mbid else None
            except Exception:  # noqa: BLE001 — additive sweep, never fail the job
                counts["errors"] += 1
                continue
            if not url:
                counts["no_source"] += 1
                continue
            cached = cache_to_storage(client, url, cover_key(rid, t.get("start_sec")))
            client.table("tracks").update({"cover_url": cached or url}).eq("id", t["id"]).execute()
            counts["filled"] += 1
    return counts


def cache_track_covers(client, recording_id: str) -> dict:
    """Re-point this recording's `tracks.cover_url` at the first-party cache.

    Finalize writes the raw Shazam/mzstatic URL (it must stay network-free); this
    enrichment pass (security review 2026-07-19: without it every NEW recording would
    hotlink Apple's CDN until a manual backfill) downloads each cover once into the
    `entity-images` bucket. Failure keeps the origin URL — additive, never worse."""
    counts = {"cover_cached": 0, "cover_failed": 0}
    rows = (
        client.table("tracks").select("id, cover_url, start_sec")
        .eq("recording_id", recording_id).not_.is_("cover_url", "null")
        .execute().data or []
    )
    for r in rows:
        if is_cached_url(r["cover_url"]):
            continue
        cached = cache_to_storage(
            client, r["cover_url"], cover_key(recording_id, r.get("start_sec"))
        )
        if cached:
            client.table("tracks").update({"cover_url": cached}).eq("id", r["id"]).execute()
            counts["cover_cached"] += 1
        else:
            counts["cover_failed"] += 1
    return counts
