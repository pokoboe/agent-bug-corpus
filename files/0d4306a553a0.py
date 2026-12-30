"""Setlist fusion (ADR-0036 §1) — the extractor's music candidates become track proposals.

`entity_extraction` already produces grounded `(artist, title)` pairs over the CLEAN tier
reading — on the reference show a near-perfect setlist including every track Shazam missed.
This module fuses them onto the tracklist during the ENTITY_RESOLUTION job:

  1. locate each candidate's announcement instants in the timecoded reading (title hit with
     the artist within `setlist_pair_window_chars` — kills wrong LLM pairings like
     "Tenacious D — The Mark of Cain" whose halves are thousands of chars apart);
  2. candidates matching an ALREADY-recognized track become PINS (garble-tolerant duplicate
     check: title overlap + artist overlap OR time adjacency — catches "Didi Ramone" vs
     "Dee Dee King" where the artist tokens share nothing);
  3. MusicBrainz-resolve the survivors (canonicalizes ASR garbles; reuses announce.mb_resolve);
  4. assign identities to unrecognized tracks: directional (intro forward / recap backward),
     constrained to the pin interval implied by announcement ORDER (a song announced after a
     recognized one can only land after that track), MB-resolved candidates outrank fallbacks.

Output rides the EXISTING human-gated overlay (`track_overrides` proposals,
source='announcement', via announce.persist_proposals) — public only on confirmation.
PREFER UNPLACED TO MISPLACED: no confident slot -> no proposal. When the fusion yields
nothing, prior chunk-announce proposals are left untouched (fallback for LLM-less shows).

Pure core + a sync orchestrator (service-role client; runner calls it via to_thread).
"""

import re
import unicodedata

from app.core.config import get_settings
from app.pipeline.announce import (
    _JUNK_ARTIST,
    _norm,
    _title_ok,
    is_recap,
    mb_resolve,
    persist_proposals,
)

# Chars of context around a title hit scanned for intro/recap direction cues.
_CUE_WINDOW = 160


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").casefold().replace("ё", "е")
    return "".join(c for c in s if not unicodedata.combining(c))


def _clean_title(title: str) -> str:
    """Drop parenthetical decorations the LLM copies from the host ("(cover)", "(live)") —
    they never appear verbatim at the announcement site and poison MB queries."""
    return " ".join(re.sub(r"\([^)]*\)", " ", title or "").split())


def _tok_pat(name: str) -> re.Pattern | None:
    """Punctuation/whitespace-tolerant pattern for `name` over FOLDED text ("Ex-pollination"
    matches "ex pollination"; "T.V. Eye" matches "t v eye"). Tokens of 4+ chars tolerate a
    short tail ("UK Subs" matches "UK Sub's" / "UK sub"). None for empty names."""
    toks = re.findall(r"\w+", _fold(name))
    if not toks:
        return None
    parts = [
        re.escape(t) if len(t) < 4 else re.escape(t[:-1]) + r"\w{0,2}"
        for t in toks
    ]
    return re.compile(r"(?<!\w)" + r"\W+".join(parts))


def _artist_pats(artist: str) -> list[re.Pattern]:
    """Patterns for the artist: the full string, plus the first segment of a comma/&-joined
    multi-artist credit ("Didi Ramone, Debbie Harry" also matches on "Didi Ramone")."""
    pats = [_tok_pat(artist)]
    first = re.split(r",|&|\band\b", artist, maxsplit=1)[0].strip()
    if first and first != artist:
        pats.append(_tok_pat(first))
    return [p for p in pats if p is not None]


def speech_runs(blocks: list[dict]) -> list[dict]:
    """Reading -> announcement RUNS: consecutive speech blocks (no music marker between)
    concatenated, keeping per-block char spans for time interpolation. The host routinely
    names the artist in one paragraph and the title in the next — pairing must see across
    block boundaries but never across a song. Pure."""
    runs: list[dict] = []
    cur_text: list[str] = []
    cur_spans: list[tuple[int, int, float, float]] = []
    pos = 0

    def flush():
        nonlocal cur_text, cur_spans, pos
        if cur_spans:
            runs.append({"text": "\n".join(cur_text), "spans": cur_spans})
        cur_text, cur_spans, pos = [], [], 0

    for b in blocks or []:
        if b.get("kind") == "music":
            flush()
            continue
        # NEW-4: a news bulletin / promo is station furniture — its text must never feed
        # announcement->track pairing (a newsreader naming a band is not a setlist cue).
        if b.get("segment_type") in ("insert_news", "insert_promo"):
            flush()
            continue
        text = (b.get("text") or "").strip()
        if not text:
            continue
        t0 = float(b.get("t") or 0.0)
        t1 = max(float(b.get("end") or t0), t0)
        folded = _fold(text)
        cur_text.append(folded)
        cur_spans.append((pos, pos + len(folded), t0, t1))
        pos += len(folded) + 1  # the joining "\n"
    flush()
    return runs


def _time_at(run: dict, offset: int) -> float:
    for lo, hi, t0, t1 in run["spans"]:
        if lo <= offset <= hi:
            frac = (offset - lo) / max(hi - lo, 1)
            return t0 + frac * (t1 - t0)
    return run["spans"][-1][3]


def find_instants(artist: str, title: str, runs: list[dict], pair_window: int
                  ) -> list[tuple[float, bool]]:
    """All announcement instants of (artist, title): title occurrences whose artist occurs
    within +/-`pair_window` chars in the same RUN. Time = char-offset interpolation inside
    the owning block; `recap` = recap cue (and no intro cue) near the hit. Pure."""
    tp = _tok_pat(_clean_title(title))
    aps = _artist_pats(artist)
    if tp is None or not aps:
        return []
    instants: list[tuple[float, bool]] = []
    for run in runs:
        folded = run["text"]
        arts = [m.start() for ap in aps for m in ap.finditer(folded)]
        if not arts:
            continue
        for m in tp.finditer(folded):
            if min(abs(a - m.start()) for a in arts) > pair_window:
                continue
            around = folded[max(0, m.start() - _CUE_WINDOW): m.end() + _CUE_WINDOW]
            instants.append((_time_at(run, m.start()), is_recap(around)))
    return instants


def _artist_ok(a: str, b: str) -> bool:
    """Loose artist-string overlap (same rule as titles) — 'The Angelic Upstarts' matches
    'Angelic Upstarts'; 'Didi Ramone' does NOT match 'Dee Dee King' (adjacency covers that)."""
    return _title_ok(a, b)


def drop_duplicates(cands: list[dict], tracks: list[dict], adj_s: float) -> list[dict]:
    """Remove candidates that duplicate an already-recognized track. Duplicate = title
    overlap AND (artist overlap OR an instant within `adj_s` of the track window — the
    garble/alias case: "Didi Ramone" vs "Dee Dee King"). Pure."""
    recognized = [
        t for t in tracks
        if (t.get("artist") or "").strip() or (t.get("title") or "").strip()
    ]
    free: list[dict] = []
    for c in cands:
        dup = False
        for t in recognized:
            if not _title_ok(c["title"], t.get("title") or ""):
                continue
            ts, te = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
            adjacent = any(
                ts - adj_s <= inst <= te + adj_s for inst, _ in c["instants"]
            )
            if _artist_ok(c["artist"], t.get("artist") or "") or adjacent:
                dup = True
                break
        if not dup:
            free.append(c)
    return free


def track_pins(
    tracks: list[dict], runs: list[dict], pair_window: int, max_dist: float
) -> list[tuple[float, float]]:
    """PINS from the recognized tracks themselves: locate each track's own announcement in
    the reading (independent of LLM candidate coverage) and keep the LARGEST CONSISTENT
    chain — instants increasing with track order. Only INTRO instants pin (a recap points
    backward: "that was X" after the song would invert the ordering pins exist to enforce).
    Consistency (a small DP) rejects false co-occurrences like a show named after its
    opening song being mentioned mid-show. Pure."""
    options: list[tuple[float, list[float]]] = []
    for t in sorted(
        (t for t in tracks
         if (t.get("artist") or "").strip() and (t.get("title") or "").strip()),
        key=lambda t: float(t["start_sec"]),
    ):
        ts = float(t["start_sec"])
        te = float(t.get("end_sec") or t["start_sec"])
        instants = [
            inst for inst, recap in find_instants(t["artist"], t["title"], runs, pair_window)
            if not recap
            and (min(abs(inst - ts), abs(inst - te)) <= max_dist or ts <= inst <= te)
        ]
        if instants:
            options.append((ts, instants))
    # DP over tracks in time order: pick <=1 instant per track, instants strictly
    # increasing; maximize pin count, tie-break on total distance to the track.
    best_by_state: list[tuple[int, float, float, list[tuple[float, float]]]] = []
    for ts, instants in options:
        new_states = []
        for inst in instants:
            base = (0, 0.0, float("-inf"), [])
            for cnt, dist, last, chain in best_by_state:
                if last < inst and (cnt, -dist) > (base[0], -base[1]):
                    base = (cnt, dist, last, chain)
            new_states.append(
                (base[0] + 1, base[1] + abs(inst - ts), inst, base[3] + [(inst, ts)])
            )
        best_by_state.extend(new_states)
    if not best_by_state:
        return []
    _, _, _, chain = max(best_by_state, key=lambda st: (st[0], -st[1]))
    return chain


def _pin_interval(instant: float, pins: list[tuple[float, float]]) -> tuple[float, float]:
    """Track-time interval a candidate announced at `instant` may land in, from announcement
    ORDER: after the latest pin announced before it, before the earliest pin announced after."""
    lo = max((tr for inst, tr in pins if inst < instant), default=float("-inf"))
    hi = min((tr for inst, tr in pins if inst > instant), default=float("inf"))
    return lo, hi


def assign(
    free: list[dict],
    slots: list[dict],
    pins: list[tuple[float, float]],
    fwd_s: float,
    bwd_s: float,
) -> list[dict]:
    """One identity per unrecognized slot, slot-major in time order. An INTRO instant is
    eligible when the slot lies inside its pin interval (announcement order routes it) and
    starts within `fwd_s` after it; a RECAP instant anchors backward within `bwd_s` with NO
    pin constraint — hosts recap in arbitrary order ("that was X... first you heard Y").
    Preference: MB-resolved first, then earliest instant. Pure."""
    taken: set[int] = set()
    props: list[dict] = []
    for slot in sorted(slots, key=lambda t: float(t["start_sec"])):
        ss = float(slot["start_sec"])
        se = float(slot.get("end_sec") or slot["start_sec"])
        best_key: tuple | None = None
        best: dict | None = None
        for c in free:
            if id(c) in taken:
                continue
            for inst, recap in c["instants"]:
                if recap:
                    if not (0 <= inst - se <= bwd_s):
                        continue
                else:
                    lo, hi = _pin_interval(inst, pins)
                    if not (lo < ss < hi):
                        continue
                    if not (inst <= se and ss - inst <= fwd_s):
                        continue
                key = (0 if c.get("resolved") else 1, inst)
                if best_key is None or key < best_key:
                    best_key, best = key, c
        if best is not None:
            taken.add(id(best))
            # The raw fallback survives only for callers that opted INTO un-gated proposals
            # (announce_unresolved_fallback); fuse_setlist drops unresolved candidates before
            # reaching here when the catalog gate is on.
            ident = best.get("resolved") or {
                "artist": best["artist"], "title": best["title"], "mbid": None,
            }
            props.append({
                "start_sec": ss, "end_sec": se,
                "artist": ident["artist"], "title": ident["title"],
                "mbid": ident.get("mbid"), "album": ident.get("album"),
            })
    return props


def fuse_setlist(
    music: list[dict], blocks: list[dict], tracks: list[dict], s, *, resolve=None
) -> list[dict]:
    """The pure end-to-end fusion: candidates + reading + tracks -> proposal dicts.
    `resolve` is injectable for tests (defaults to MusicBrainz)."""
    runs = speech_runs(blocks)
    if not runs or not music:
        return []
    if resolve is None:
        def resolve(a, t):  # noqa: E306 — network default, injected away in tests
            return mb_resolve(a, t, s)
    cands = []
    for m in music:
        artist = " ".join((m.get("artist") or "").split())
        title = _clean_title(m.get("title") or "")
        if not artist or not title or _norm(artist) in _JUNK_ARTIST:
            continue
        instants = find_instants(artist, title, runs, s.setlist_pair_window_chars)
        if instants:
            cands.append({"artist": artist, "title": title, "instants": instants})
    if not cands:
        return []
    free = drop_duplicates(cands, tracks, s.setlist_dup_adjacent_s)
    pins = track_pins(tracks, runs, s.setlist_pair_window_chars, s.setlist_pin_max_dist_s)
    for c in free:
        try:
            c["resolved"] = resolve(c["artist"], c["title"])
        except Exception:  # noqa: BLE001 — MB is additive; a failure just loses canonization
            c["resolved"] = None
    # CATALOG GATE: the same rule the chunk recognizer applies (announce.resolve_and_anchor).
    # Both paths write to the SAME `track_overrides` overlay, so gating only one of them would
    # leave the other free to publish un-validated LLM text as a proposal.
    if not getattr(s, "announce_unresolved_fallback", False):
        free = [c for c in free if c.get("resolved")]
        if not free:
            return []
    slots = [
        t for t in tracks
        if not ((t.get("artist") or "").strip() or (t.get("title") or "").strip())
    ]
    return assign(free, slots, pins, s.setlist_fwd_margin_s, s.setlist_bwd_margin_s)


def fuse_setlist_sync(client, recording_id: str, music, s=None) -> dict:
    """Orchestrator (blocking; run via to_thread): fetch reading + tracks, fuse, persist.
    MERGES with the chunk recognizer's proposals rather than replacing them (`gap_fill`) — setlist
    only fills track slots the (now-stronger, #3B) recognizer left empty. Service-role client."""
    s = s or get_settings()
    counts = {"setlist_proposed": 0}
    if not s.setlist_enabled or not music:
        return counts
    row = (
        client.table("recordings").select("reading")
        .eq("id", recording_id).limit(1).execute().data or [{}]
    )[0]
    tracks = (
        client.table("tracks").select("start_sec,end_sec,artist,title")
        .eq("recording_id", recording_id).order("start_sec").execute().data or []
    )
    music_dicts = [m.model_dump() if hasattr(m, "model_dump") else dict(m) for m in music]
    proposals = fuse_setlist(music_dicts, row.get("reading") or [], tracks, s)
    if not proposals:
        return counts
    # The merge policy lives in `persist_proposals` (mode="gap_fill"), not here: it is a property
    # of the shared overlay, and every OTHER writer of it (runner._persist_announcements, the
    # tooling/recognize_announcements.py debug re-run) has to honour it too.
    counts["setlist_proposed"] = persist_proposals(
        client, recording_id, proposals, mode="gap_fill")
    return counts
