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


# --- RC-3: link the entities we already capture, by NAME -------------------------
# Measured before this was written (`tooling/eval_entity_ceiling.py --mb`, step 3a): of the 13
# entities the owner hand-verified on N175, 12 are in the transcript and MusicBrainz resolves
# 11 of them from the form the ASR actually produced — with no local dump, no NER and no
# fine-tuned resolver. The archive was linking 0. RC-3 is a missing write-back, not a
# recognition problem.
#
# What made the difference was ALWAYS the artist named alongside: a title on its own is
# hopeless ("Cheat", "On Line" and "El tangao" each match thousands of recordings) and every
# one of them resolves once the artist is attached. The host always says both, and the
# tracklist always has both, so the context is free.
#
# The ISRC path (ADR-0018) stays and is not this: it answers a different question (this exact
# master recording) and on 2000-era radio it resolves 3 of 10 tracks, because Shazam's ISRCs
# for that catalogue are largely absent from MusicBrainz.


_LEAD_ARTICLES = ("the ", "a ", "an ", "le ", "la ", "les ", "el ", "los ", "il ", "lo ")


def _fold_act(name: str) -> str:
    """Case, accents, punctuation and `&`/`and` folded away; a leading article dropped."""
    import re
    import unicodedata

    t = unicodedata.normalize("NFKD", name or "").casefold().replace("ё", "е")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("&", " and ")
    t = " ".join(re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE).split())
    for art in _LEAD_ARTICLES:
        if t.startswith(art):
            return t[len(art):]
    return t


def _same_act(want: str, got: str) -> bool:
    """Is MusicBrainz's act the SAME act, not merely a similar-sounding one?

    Deliberately far stricter than `announce._artist_ok`, which exists to VALIDATE a proposal
    a human will review — a different job from minting a canonical identity. On the first dry
    run the permissive guard turned «Towa Tei & UA» into "TOWA TEI" and attached the solo
    artist's mbid: a collaboration collapsed into one act, which is exactly what ADR-0016 §5
    forbids ("never heuristic &/feat. splits"). It also matched «The Ladytron» to Ladytron,
    which may well be right and is still not ours to decide silently.

    So: equal after folding case, accents, punctuation, `&`/`and` and a leading article —
    nothing else. That keeps the diacritic and spelling repairs this pass exists for
    (Martires Del Compas -> Mártires del Compás, Lena Franca -> Lena França) and refuses
    everything that changes WHO the act is. A cross-script link (Zoopark -> Зоопарк) is
    refused too: probably right, still a moderator's call.
    """
    return bool(want and got) and _fold_act(want) == _fold_act(got)


def resolve_artist_mbid(name: str, s) -> tuple[str, str] | None:
    """(mbid, canonical name) for an artist NAME, or None. Verified, never trusted blindly."""
    from app.pipeline.announce import _mb_get

    if not (name or "").strip():
        return None
    for row in (_mb_get("artist", {"query": name, "limit": 5}, s).get("artists") or []):
        got = row.get("name") or ""
        if row.get("id") and _same_act(name, got):
            return row["id"], got
    return None


def resolve_recording_mbid(artist: str, title: str, s) -> tuple[str, str] | None:
    """(mbid, canonical title) for a recording, using the artist as context."""
    from app.pipeline.announce import _lucene, _mb_get, _title_ok

    qt = _lucene(title or "")
    if not qt:
        return None
    qa = _lucene(artist or "")
    query = f'recording:"{qt}" AND artist:"{qa}"' if qa else f'recording:"{qt}"'
    for row in (_mb_get("recording", {"query": query, "limit": 5}, s).get("recordings") or []):
        got = row.get("title") or ""
        if row.get("id") and _title_ok(title, got):
            return row["id"], got
    return None


def enrich_entity_mbids(client, recording_id: str, s=None) -> dict:
    """Link this recording's tracks and canonical artists to MusicBrainz BY NAME.

    Two writes, both additive and both verified before they happen:

    * `tracks.mbid` — only when still NULL, so the ISRC path (which answers a stricter
      question) always wins and this never overwrites it.
    * `artists.mbid` — and, when MusicBrainz spells the act differently, `artists.name` is
      corrected to the canonical spelling. That is defect A2/E1: the linker was already right
      once and nothing wrote the name back, so the archive kept «D-Line» while holding
      Deee-Lite's real mbid.

    A REJECTED artist is never touched: a moderator's verdict outranks a match.
    """
    s = s or get_settings()
    counts = {"entity_mbid_tracks": 0, "entity_mbid_artists": 0, "entity_names_corrected": 0}
    if not s.mbid_enrichment_enabled:
        return counts

    tracks = (
        client.table("tracks").select("id, artist, title, mbid, artist_id")
        .eq("recording_id", recording_id).execute().data or []
    )
    for t in tracks:
        if t.get("mbid") or not (t.get("title") and t.get("artist")):
            continue
        hit = resolve_recording_mbid(t["artist"], t["title"], s)
        if hit:
            client.table("tracks").update({"mbid": hit[0]}).eq("id", t["id"]).execute()
            counts["entity_mbid_tracks"] += 1

    seen: set[str] = set()
    for t in tracks:
        aid = t.get("artist_id")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        row = (client.table("artists").select("id, name, mbid, status")
               .eq("id", aid).limit(1).execute().data or [None])[0]
        if not row or row.get("mbid") or row.get("status") != "active":
            continue
        hit = resolve_artist_mbid(row["name"], s)
        if not hit:
            continue
        patch = {"mbid": hit[0]}
        if hit[1] and hit[1] != row["name"]:
            patch["name"] = hit[1]
            counts["entity_names_corrected"] += 1
        client.table("artists").update(patch).eq("id", aid).execute()
        counts["entity_mbid_artists"] += 1
    return counts
