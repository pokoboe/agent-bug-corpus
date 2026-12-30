"""ADR-0040 persistence: turn `namefix` proposals into moderator-gated override rows.

Impure half of the feature (the matching itself is pure — `namefix.py`). Loads the
recording's reading + tracks + artists canon, computes proposals, and writes them as
`reading_overrides(status='proposed')`. Idempotent: prior PROPOSALS for the recording
are cleared first; `confirmed` / `rejected` rows a human made are never touched.
Service-role (worker/tooling only).
"""

from app.pipeline.namefix import _CYRILLIC, propose_name_fixes


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _with_confirmed_overrides(tracks: list[dict], overrides: list[dict]) -> list[dict]:
    """Fold CONFIRMED track_overrides onto the raw tracks by greatest time overlap —
    the same matching rule as the read layer's apply_track_overrides (ADR-0026), kept
    here rather than imported since worker/backend are separate services.

    Without this, a track a human corrected (an announcement-recognizer proposal they
    accepted, or a hand-typed fix) still matches namefix against the STALE Shazam
    identity — REC-0496f4db: the raw `tracks` row for 1269s still says "Sparky D" after
    the owner corrected it to "Prefuse 73" (overrides live in a separate table, applied
    only at read time), so every OTHER mention of "Prefuse 73" nearby stayed unfixable
    even after the correction existed. Re-scoring with overrides folded in found 23
    corrections on that show instead of 9 — the matcher wasn't wrong, it was
    evidence-starved."""
    confirmed = [o for o in overrides if o.get("status") == "confirmed"]
    if not confirmed:
        return tracks
    out = []
    for t in tracks:
        ts = float(t.get("start_sec") or 0.0)
        te = float(t.get("end_sec") or ts)
        best, best_ov = None, 0.0
        for ov in confirmed:
            os_ = float(ov.get("start_sec") or 0.0)
            oe = float(ov.get("end_sec") or os_)
            ov_amt = _overlap(ts, te, os_, oe)
            if ov_amt > best_ov:
                best, best_ov = ov, ov_amt
        if best is None:
            out.append(t)
            continue
        merged = dict(t)
        # `is not None`, not truthy — mirrors apply_track_overrides (fusion.py) exactly:
        # an override explicitly clearing a field to "" must still win over the stale value.
        if best.get("artist") is not None:
            merged["artist"] = best["artist"]
        if best.get("title") is not None:
            merged["title"] = best["title"]
        if best.get("album") is not None:
            merged["album"] = best["album"]
        out.append(merged)
    return out


def apply_name_proposals(client, recording_id: str, *, verbose: bool = False) -> dict:
    """Compute + persist proposed text corrections. Returns PII-free counts."""
    counts = {"name_props": 0, "name_fixes": 0}
    rec = (
        client.table("recordings").select("reading")
        .eq("id", recording_id).limit(1).execute().data
    )
    blocks = (rec[0].get("reading") if rec else None) or []
    if not blocks:
        return counts

    tracks = (
        client.table("tracks").select("start_sec,end_sec,artist,title,album")
        .eq("recording_id", recording_id).order("start_sec").execute().data or []
    )
    track_overrides = (
        client.table("track_overrides").select("start_sec,end_sec,artist,title,album,status")
        .eq("recording_id", recording_id).execute().data or []
    )
    tracks = _with_confirmed_overrides(tracks, track_overrides)
    # A2 gate 1, archive-wide. The pass drops a LOCAL act's romanized `artist` from the track
    # pool using evidence on the row itself (its title or album is in the speech's script) —
    # but the canon pool has no such context, and `artists.name` is populated from the SAME
    # Shazam identities, so "Mumiy Troll" and "Nochnye Snaipery" would walk straight back in
    # through source B and rewrite «Мумий Тролль» in Russian speech. Verified live: the canon
    # path proposed exactly that at score 1.0 while the track gate correctly refused it.
    # So carry the evidence across: a canon name that is the artist of ANY track whose own
    # title or album is in the local script is a romanization, not a canonical name.
    romanized = {
        (t.get("artist") or "").strip().casefold()
        for t in (client.table("tracks").select("artist,title,album")
                  .limit(5000).execute().data or [])
        if t.get("artist") and (_CYRILLIC.search(t.get("title") or "")
                                or _CYRILLIC.search(t.get("album") or ""))
    }
    canon = [
        a["name"] for a in
        (client.table("artists").select("name").eq("status", "active")
         .limit(1000).execute().data or [])
        if a.get("name") and a["name"].strip().casefold() not in romanized
    ]

    proposals = propose_name_fixes(blocks, tracks, canon)

    # A human's verdict always wins: only our own prior proposals are replaced.
    existing = (
        client.table("reading_overrides").select("id,start_sec,status")
        .eq("recording_id", recording_id).execute().data or []
    )
    # Round BOTH sides identically: a human row's start_sec may carry a different
    # precision than the matcher's, and an unrounded compare could miss a verdict.
    human_keys = {round(float(o["start_sec"]), 2) for o in existing if o["status"] != "proposed"}
    stale = [o["id"] for o in existing if o["status"] == "proposed"]
    if stale:
        client.table("reading_overrides").delete().in_("id", stale).execute()

    rows = []
    for p in proposals:
        if round(float(p.start_sec), 2) in human_keys:
            continue  # already decided by a human
        rows.append({
            "recording_id": recording_id,
            "start_sec": round(p.start_sec, 2),
            "end_sec": round(p.end_sec, 2),
            "text": p.text,
            "status": "proposed",
        })
        counts["name_fixes"] += len(p.fixes)
        if verbose:
            for f in p.fixes:
                print(f"  {int(p.start_sec):5d}s  {f.original!r} -> {f.canonical!r} "
                      f"({f.score:.2f}, {f.source})")
    if rows:
        client.table("reading_overrides").upsert(
            rows, on_conflict="recording_id,start_sec"
        ).execute()
    counts["name_props"] = len(rows)
    return counts
