"""Late-fusion read layer (ADR-0025 L3) — merge raw track windows for display.

The worker persists tracks RAW (un-merged) with a `boundary_confidence`. The displayed
tracklist is computed here at read time, so a moderator edit or a re-run re-derives it and
nothing was lost to an early destructive merge. Pure; shared by the public + editor detail
endpoints (via `public_repo.assemble_recording_detail`) so the two surfaces can't drift.
"""

import re

# Merge two same-title tracks only when the boundary between them is BELOW this — i.e. a quiet
# passage the energy split cut one song across. A higher boundary_confidence (a host
# announcement / energy gap / title change) keeps them split.
MERGE_BELOW = 0.5

# Two UNRECOGNISED windows merge only when the boundary between them has NO evidence at all
# (bnd below this) AND they are contiguous (gap below this). bnd≈0 means: no Shazam title
# change, no host talk-island, no energy gap — i.e. the energy splitter cut one continuous
# unidentified stretch at a meaningless point. A genuine beatmix of two distinct unknown songs
# keeps an energy dip (bnd>=0.3) or a gap, so it stays split. Conservative + reversible (the
# studio can re-split). Without this, ADR-0025's "title-less never merge" rule left a real song
# shown as two "Unidentified music" blocks at a fake boundary (observed 2026-06-29 via the
# Phase-1 confidence instrument: bnd=0.0 on the second half).
UNREC_MERGE_BELOW = 0.1
UNREC_MERGE_GAP_S = 2.0

_ARTICLES = {"the", "a", "an", "le", "la", "les", "el", "los", "il", "lo"}


def _should_merge(prev: dict | None, t: dict, threshold: float) -> bool:
    if not prev:
        return False
    bnd = float(t.get("boundary_confidence") or 0.0)
    # (a) same recognised song the energy split cut across a quiet passage (ADR-0025 L3).
    if (
        t.get("title") and prev.get("title")
        and _title_key(t["title"]) == _title_key(prev["title"])
        and bnd < threshold
    ):
        return True
    # (b) two unrecognised windows cut at an evidence-free, contiguous boundary -> one stretch.
    if (
        not t.get("title") and not prev.get("title")
        and bnd < UNREC_MERGE_BELOW
        and (float(t["start_sec"]) - float(prev["end_sec"])) <= UNREC_MERGE_GAP_S
    ):
        return True
    return False


def _title_key(title: str | None) -> str:
    """Normalized title for the same-title merge: punctuation folded, leading articles
    dropped, the REST kept.

    It used to return `toks[0]` — the first non-article word — so "The Wall" and "Wall
    Street Shuffle" shared a key, as did "Love Me Do" and "Love Story". With a low
    boundary confidence between them (routine on a smooth DJ transition) `merge_tracks_for_view`
    absorbed the second into the first: one row where two songs played, the wrong title, a
    duration spanning both, and the absorbed track's inline marker deleted from the reading.
    The docstring said "same-title" — now the key implements it."""
    s = re.sub(r"\s+", " ", re.sub(r"[^\w ]+", " ", (title or "").lower())).strip()
    toks = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)


def merge_tracks_for_view(
    tracks: list[dict], threshold: float = MERGE_BELOW
) -> tuple[list[dict], dict]:
    """Join consecutive same-title tracks across a LOW-confidence boundary (one song split by
    a quiet passage); keep them split across a HIGH-confidence one (host talked mid-track).
    Title-less (unrecognized) tracks NEVER merge — distinct unknown songs stay distinct.

    Returns (merged_tracks, absorbed) where `absorbed` maps each absorbed track id -> the
    surviving track id, so the caller can drop the absorbed tracks' reading markers.
    """
    ordered = sorted(tracks, key=lambda t: float(t["start_sec"]))
    out: list[dict] = []
    absorbed: dict = {}
    for t in ordered:
        prev = out[-1] if out else None
        if _should_merge(prev, t, threshold):
            prev["end_sec"] = max(float(prev["end_sec"]), float(t["end_sec"]))
            if t.get("id"):
                absorbed[t["id"]] = prev.get("id")
        else:
            out.append(dict(t))
    return out, absorbed


def visible_track_count(tracks: list[dict], overrides: list[dict]) -> int:
    """How many tracks the recording page shows: the raw rows merged for view (L3), minus the
    ones a moderator rejected (L5) — the same two passes `assemble_recording_detail` runs, so a
    count on another surface (My shows) cannot drift from the page. Needs only
    `id,start_sec,end_sec,title,boundary_confidence` and overrides' `start_sec,end_sec,status`."""
    merged, _ = merge_tracks_for_view(tracks)
    shown, _ = apply_track_overrides(merged, overrides)
    return len(shown)


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the temporal intersection of [a_start,a_end] and [b_start,b_end] (>=0)."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def apply_track_overrides(
    tracks: list[dict], overrides: list[dict]
) -> tuple[list[dict], set]:
    """Apply the human layer (ADR-0026 L5) on top of the merged tracklist.

    Each override is matched to its track by GREATEST temporal overlap — not by id — so a
    correction survives a re-transcribe that regenerated the `tracks` rows (the durable key
    is the time window, per ADR-0026). A `confirmed` override sets artist/title (NULL leaves
    the machine value); a `rejected` override drops the track from the view (a false match).

    Returns (tracks, dropped_ids) where dropped_ids are rejected tracks' ids, so the caller
    can also drop their reading markers. Raw `tracks` rows are never mutated (ADR-0025).
    """
    if not overrides:
        return tracks, set()
    out: list[dict] = []
    dropped: set = set()
    # Partition FIRST, exactly as `apply_reading_overrides` does. Ranking every override by
    # raw overlap let a machine `proposed` row that happens to span more of the track beat a
    # human `confirmed` one: the editor's corrected artist/title/mbid and moved boundaries
    # were silently dropped, so the studio showed the uncorrected machine track (plus the
    # suggestion the editor had already accepted) while anonymous readers — for whom RLS
    # filters proposed rows out entirely — saw the corrected version. The two surfaces the
    # module docstring promises cannot drift, drifted.
    decided = [ov for ov in overrides if ov.get("status") != "proposed"]
    proposals = [ov for ov in overrides if ov.get("status") == "proposed"]
    for t in tracks:
        ts, te = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
        best, best_ov = None, 0.0
        for ov in decided:
            o = _overlap(ts, te, float(ov["start_sec"]),
                         float(ov.get("end_sec") or ov["start_sec"]))
            if o > best_ov:
                best, best_ov = ov, o
        if best is None:  # no human verdict on this track — a proposal may ride along
            for ov in proposals:
                o = _overlap(ts, te, float(ov["start_sec"]),
                             float(ov.get("end_sec") or ov["start_sec"]))
                if o > best_ov:
                    best, best_ov = ov, o
        if best is None:
            out.append(t)
            continue
        if best["status"] == "rejected":
            if t.get("id"):
                dropped.add(t["id"])
            continue
        if best["status"] == "proposed":
            # Phase A: a machine-proposed identity (announcement recognizer) is a SUGGESTION only
            # — it never changes the public artist/title; the editor surfaces it for one human
            # click, and confirming writes a normal `confirmed` override. Editor-visible only
            # (RLS hides 'proposed' from anon), so this is never public until confirmed.
            t = dict(t)
            t["proposed"] = {
                "artist": best.get("artist"), "title": best.get("title"),
                "mbid": str(best["mbid"]) if best.get("mbid") else None,
                "album": best.get("album"), "source": best.get("source"),
            }
            out.append(t)
            continue
        t = dict(t)
        if best.get("title") is not None:
            t["title"] = best["title"]
        if best.get("artist") is not None:
            t["artist"] = best["artist"]
            # The corrected artist string isn't canonicalized — drop the stale wiki link so the
            # tracklist doesn't point at the wrong artist page (re-canonicalization is a follow-up).
            t["artists"] = None
            t["artist_id"] = None
        if best.get("album") is not None:
            t["album"] = best["album"]
        if best.get("label") is not None:
            t["label"] = best["label"]
        if best.get("mbid") is not None:
            t["mbid"] = best["mbid"]
        # Moved track boundaries (waveform editor); NULL leaves the machine span.
        if best.get("start_override") is not None:
            t["start_sec"] = float(best["start_override"])
        if best.get("end_override") is not None:
            t["end_sec"] = float(best["end_override"])
        # The override's row key (its ORIGINAL machine start) so the studio can re-edit the
        # same row even though the displayed start_sec now shows the moved boundary.
        t["override_key"] = float(best["start_sec"])
        t["provider"] = "moderator"
        t["overridden"] = True
        out.append(t)
    return out, dropped


def apply_reading_overrides(reading: list[dict], overrides: list[dict]) -> list[dict]:
    """Apply the speech-block correction layer (Moderation Studio) on top of the stored
    reading blocks. The speech-side mirror of `apply_track_overrides`: each override is
    matched to its block by GREATEST temporal overlap (durable across a re-transcribe).
    A `confirmed` override corrects text and/or moves the block boundary; a `rejected`
    override drops the block (a mis-segmented non-speech span). Music markers pass through —
    they are corrected via `track_overrides`. Raw `reading` is never mutated.

    ADR-0040: a `proposed` override is a MACHINE suggestion (a canonical name recovered
    from the tracklist). It is never applied — it rides along as `proposed_text` for the
    editor to accept with one click. The caller strips it for anon (RLS also hides the
    row), so unconfirmed machine text can never reach the public reading."""
    if not overrides:
        return reading or []
    out: list[dict] = []
    # Both the public and the workspace record endpoint call this per request — split the
    # override list ONCE, not once per speech block.
    applied = [ov for ov in overrides if ov.get("status") != "proposed"]
    proposals = [ov for ov in overrides if ov.get("status") == "proposed" and ov.get("text")]
    for b in reading or []:
        if b.get("kind") != "speech":
            out.append(b)
            continue
        bs, be = float(b["t"]), float(b.get("end") or b["t"])
        best, best_ov = None, 0.0
        for ov in applied:
            o = _overlap(bs, be, float(ov["start_sec"]),
                         float(ov.get("end_sec") or ov["start_sec"]))
            if o > best_ov:
                best, best_ov = ov, o
        # A proposal for this block (never applied; editor-only payload).
        prop, prop_ov = None, 0.0
        for ov in proposals:
            o = _overlap(bs, be, float(ov["start_sec"]),
                         float(ov.get("end_sec") or ov["start_sec"]))
            if o > prop_ov:
                prop, prop_ov = ov, o
        if best is None:
            if prop is not None:
                b = {**b, "proposed_text": prop["text"], "override_key": float(prop["start_sec"])}
            out.append(b)
            continue
        if best["status"] == "rejected":
            continue
        b = dict(b)
        if best.get("text") is not None:
            b["text"] = best["text"]
        if best.get("start_override") is not None:
            b["t"] = float(best["start_override"])
        if best.get("end_override") is not None:
            b["end"] = float(best["end_override"])
        # The override row key (original machine start) so the studio re-edits the same row.
        b["override_key"] = float(best["start_sec"])
        b["overridden"] = True
        # Only carry the proposal when it keys to the SAME row the studio would PUT to —
        # otherwise accepting it would rewrite a human's edit under a different key.
        # (Today `(recording_id, start_sec)` is unique per block so they always agree;
        # this makes the guarantee structural rather than incidental.)
        if prop is not None and float(prop["start_sec"]) == float(best["start_sec"]):
            b["proposed_text"] = prop["text"]
        out.append(b)
    return out


def compose_reading(
    reading: list[dict],
    merged_tracks: list[dict],
    absorbed: dict,
    dropped: set | None = None,
) -> list[dict]:
    """Reconcile the stored reading markers with the merged tracklist: drop a music marker
    whose track was absorbed into another (L3) OR rejected by a moderator (L5), stretch a
    surviving marker's `end` to its merged span, and mirror the track's (possibly overridden)
    identity onto the marker so the reading timeline — the product, and the moderation surface —
    shows the SAME artist/title as the tracklist. Speech blocks (with their `segment_type` tag)
    pass through untouched — the frontend filters them by type (L4)."""
    dropped = dropped or set()
    track_by_id = {t["id"]: t for t in merged_tracks if t.get("id")}
    composed: list[dict] = []
    for b in reading or []:
        if b.get("kind") == "music":
            tid = b.get("track_id")
            if tid in absorbed or tid in dropped:
                continue
            t = track_by_id.get(tid)
            if t is not None:
                # Boundary follows a moderator move; identity follows the track override (L5).
                b = {
                    **b,
                    "t": t["start_sec"],
                    "end": t["end_sec"],
                    "artist": t.get("artist"),
                    "title": t.get("title"),
                    "album": t.get("album"),
                    "label": t.get("label"),
                    "overridden": bool(t.get("overridden")),
                }
        composed.append(b)
    return composed
