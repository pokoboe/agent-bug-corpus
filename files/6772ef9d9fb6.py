"""Announcement recognizer (Phase A) — recover track identity from the host's speech.

Validated in docs/announcement-recognizer-plan.md on real recordings: the DJ names ~85% of tracks;
an LLM extracts (artist, title); MusicBrainz scoped by the artist validates + cleans. This turns
that into PROPOSED identities for the UNRECOGNIZED tracks they overlap — written to the
`track_overrides` overlay (status='proposed', source='announcement'), surfaced to the moderator,
public ONLY on human confirmation (ADR-0007/0016). Reuses the overlay + fusion — no new path.

Pure core (`time_chunks` / `parse_tracks` / `anchor_proposals`) + injected LLM/MB for tests.
"""

import json
import math
import re
import threading
import time

import httpx

from app.core.config import get_settings
from app.llm import get_llm

_SYS = "You extract music-track announcements from a radio DJ's transcribed speech."
_PROMPT = (
    "From the DJ speech below, list EVERY track the DJ announces (just played, playing, or about "
    "to play). Use ONLY names the DJ actually says; do NOT invent. Return JSON of the exact form "
    '{"tracks": [{"artist": "...", "title": "..."}]}. Use "" for a field you are unsure of.\n\n'
    "Speech:\n"
)


# --- pure: chunk host speech by time -----------------------------------------
def time_chunks(segs: list[dict], window_s: float) -> list[tuple[float, float, str]]:
    """Group host segments (`[{start,end,content}]`, time-ordered) into ~`window_s` buckets, each
    `(t0, t1, text)`. Chunking by TIME (not words) gives every extracted name an approximate time
    so it can be anchored to a track, independent of the (often wrong) Shazam boundaries. Pure."""
    chunks: list[tuple[float, float, str]] = []
    cur: list | None = None
    for s in segs:
        txt = (s.get("content") or "").strip()
        if not txt:
            continue
        st, en = float(s["start"]), float(s.get("end") or s["start"])
        if cur is None or st - cur[0] > window_s:
            if cur:
                chunks.append((cur[0], cur[1], cur[2].strip()))
            cur = [st, en, txt]
        else:
            cur[1] = en
            cur[2] += " " + txt
    if cur:
        chunks.append((cur[0], cur[1], cur[2].strip()))
    return chunks


# --- pure: parse the LLM JSON ------------------------------------------------
def parse_tracks(text: str) -> list[tuple[str, str]]:
    """Robustly parse the LLM output into `[(artist, title)]` (handles array, {"tracks":[...]},
    a bare object, or JSON embedded in prose). Pure."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"[\[{].*[\]}]", text or "", re.S)
        try:
            data = json.loads(m.group(0)) if m else []
        except json.JSONDecodeError:
            data = []
    if isinstance(data, dict):
        data = [data] if ("artist" in data or "title" in data) else \
            next((v for v in data.values() if isinstance(v, list)), [])
    out: list[tuple[str, str]] = []
    for d in data:
        if isinstance(d, dict):
            a, t = (d.get("artist") or "").strip(), (d.get("title") or "").strip()
            if a or t:
                out.append((a, t))
    return out


# --- pure: anchor resolved identities to unrecognized tracks -----------------
def _anchor_one(t0: float, t1: float, recap: bool, unrec: list[dict],
                used: set[int], margin: float) -> dict | None:
    """Pick the UNRECOGNIZED track an announcement at `t0..t1` refers to, DIRECTIONALLY:
    a DJ names a track in the speech *between* songs, so the track it refers to is adjacent,
    not the one it most overlaps. Order of preference:
      1. overlap — the host talking OVER a track (announce + play) → that track;
      2. intro — the next free track starting just after the announcement (`<= margin`);
      3. recap — the previous free track ending just before it (`<= margin`).
    `recap=True` (the chunk reads like 'that was X') flips 2<->3 so a recap anchors BACKWARD
    instead of stealing the next song's window (the off-by-one defect). Pure."""
    free = [t for t in unrec if id(t) not in used]
    overlapped = [
        t for t in free
        if min(float(t.get("end_sec") or t["start_sec"]), t1) - max(float(t["start_sec"]), t0) > 0
    ]
    if overlapped:
        return max(overlapped, key=lambda t: min(float(t.get("end_sec") or t["start_sec"]), t1)
                   - max(float(t["start_sec"]), t0))
    fwd = [t for t in free if 0 <= float(t["start_sec"]) - t1 <= margin]
    bwd = [t for t in free if 0 <= t0 - float(t.get("end_sec") or t["start_sec"]) <= margin]
    fwd_best = min(fwd, key=lambda t: float(t["start_sec"])) if fwd else None
    bwd_best = max(bwd, key=lambda t: float(t.get("end_sec") or t["start_sec"])) if bwd else None
    if recap and bwd_best is not None:
        return bwd_best
    return fwd_best if fwd_best is not None else bwd_best


def anchor_proposals(items: list[tuple[float, float, dict]], tracks: list[dict],
                     margin: float) -> list[dict]:
    """Map each MB-resolved identity (carrying its announcement chunk time `t0..t1`, and optional
    `r["recap"]`) to the UNRECOGNIZED track it refers to via `_anchor_one` (directional, one
    identity per track). Earliest mention first, so an intro claims its track before its own
    recap. Returns proposal dicts keyed by the track's time window. Pure."""
    unrec = [
        t for t in tracks
        if not ((t.get("artist") or "").strip() or (t.get("title") or "").strip())
    ]
    used: set[int] = set()
    props: list[dict] = []
    for t0, t1, r in sorted(items, key=lambda x: x[0]):
        best = _anchor_one(t0, t1, bool(r.get("recap")), unrec, used, margin)
        if best is not None:
            used.add(id(best))
            props.append({
                "start_sec": float(best["start_sec"]),
                "end_sec": float(best.get("end_sec") or best["start_sec"]),
                "artist": r.get("artist"), "title": r.get("title"),
                "mbid": r.get("mbid"), "album": r.get("album"),
            })
    return props


# --- MusicBrainz resolve (artist -> arid -> recording), throttled ------------
_mb_lock = threading.Lock()
_mb_last = 0.0


def _mb_get(path: str, params: dict, s) -> dict:
    global _mb_last
    with _mb_lock:
        wait = s.musicbrainz_rate_s - (time.monotonic() - _mb_last)
        if wait > 0:
            time.sleep(wait)
        _mb_last = time.monotonic()
    try:
        r = httpx.get(
            f"{s.musicbrainz_base_url}/{path}", params={**params, "fmt": "json"},
            headers={"User-Agent": s.musicbrainz_user_agent},
            timeout=s.musicbrainz_timeout_s, trust_env=False,
        )
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001 — MB is additive; a failure just yields no resolution
        return {}


def _title_ok(want: str, got: str) -> bool:
    """Guard MB's fuzzy match: require real title-token overlap (kills 'Dez Cadena'->'Rise Above',
    keeps a noisy run-on that still shares the real words)."""
    wt = {t for t in re.sub(r"[^a-z0-9 ]", " ", want.lower()).split() if len(t) > 2}
    gt = {t for t in re.sub(r"[^a-z0-9 ]", " ", got.lower()).split() if len(t) > 2}
    if not wt or not gt:
        return False
    return len(wt & gt) / min(len(wt), len(gt)) >= 0.5


def mb_resolve(artist: str, title: str, s) -> dict | None:
    """Resolve (artist, title) to a canonical {artist, title, mbid} via artist -> arid ->
    recording, or None. Keeps ONLY matches that resolve AND whose title plausibly matches — this
    is the validator + cleaner that makes noisy LLM extractions safe (plan H4)."""
    if not (artist and title):
        return None
    arts = _mb_get("artist", {"query": artist, "limit": 1}, s).get("artists") or []
    if not arts:
        return None
    arid, aname = arts[0].get("id"), arts[0].get("name") or artist
    recs = _mb_get("recording", {"query": f"({title}) AND arid:{arid}", "limit": 1}, s).get("recordings") or []
    if not recs or not recs[0].get("id"):
        return None
    got = recs[0].get("title") or ""
    if not _title_ok(title, got):
        return None
    return {"artist": aname, "title": got, "mbid": recs[0]["id"]}


# Placeholder "artists" the LLM emits when it can't name one — never a real proposal.
_JUNK_ARTIST = {"unknown", "various", "various artists", "unidentified", "na", "none", "n a", "dj"}

# Direction cues (multilingual): a RECAP names a track that just FINISHED ("that was X"); an
# INTRO names one about to play. When a chunk reads as a pure recap, its identity anchors to the
# PREVIOUS track, not the next song's window (the off-by-one fix). Intro is the default.
_RECAP_CUE = re.compile(
    r"that was|you (?:just )?heard|в исполнении|прозвуч|это был|звучал[аио]?|играл[аи]?",
    re.IGNORECASE,
)
_INTRO_CUE = re.compile(
    r"here'?s|coming up|next up|let'?s (?:hear|play)|this is|послуша|на очеред|представля|"
    r"вашему вниманию|открыва|следующ",
    re.IGNORECASE,
)


def is_recap(text: str) -> bool:
    """True if the chunk reads like a recap (names a just-finished track) and NOT an intro —
    used to anchor the identity BACKWARD. A chunk with both cues defaults to intro (DJ radio
    announces before playing far more often than it recaps without then introducing). Pure."""
    return bool(_RECAP_CUE.search(text or "")) and not _INTRO_CUE.search(text or "")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def grounded(text_norm: str, name: str, frac: float = 0.6) -> bool:
    """Is `name` actually present in the host's words? Exact normalized substring, or >= frac of
    its significant tokens as whole words. Phase C: drops LLM hallucinations / '[unknown]' — we
    only ever propose what the DJ really said."""
    nn = _norm(name)
    if not nn:
        return False
    if nn in text_norm:
        return True
    toks = [t for t in nn.split() if len(t) > 2]
    if not toks:
        return False
    present = sum(1 for t in toks if re.search(r"\b" + re.escape(t) + r"\b", text_norm))
    return present >= max(1, math.ceil(frac * len(toks)))


async def extract_candidates(
    transcripts, s=None, *, llm=None
) -> list[tuple[float, float, str, str, bool]]:
    """LLM-ONLY phase: extract `(t0, t1, artist, title, recap)` from host speech, grounded in the
    source (artist + title must actually appear in the words); `recap` flags a recap chunk so the
    identity anchors backward. Run while the LLM is resident (inside the synthesis GPU window) —
    no network/MB work here."""
    s = s or get_settings()
    llm = llm or get_llm()
    host = [
        x for x in transcripts
        if x.get("segment_type") != "sung_lyrics" and (x.get("content") or "").strip()
    ]
    out: list[tuple[float, float, str, str, bool]] = []
    for t0, t1, text in time_chunks(host, s.announce_chunk_s):
        try:
            raw = await llm.generate(_PROMPT + text, system=_SYS, format="json",
                                     temperature=0, num_predict=512)
        except Exception:  # noqa: BLE001 — LLM down/slow: skip the chunk, never fail the job
            continue
        tn = _norm(text)
        recap = is_recap(text)
        for a, t in parse_tracks(raw):
            if not (a and t) or _norm(a) in _JUNK_ARTIST:
                continue
            if grounded(tn, a) and grounded(tn, t):  # Phase C: must be in the host's words
                out.append((t0, t1, a, t, recap))
    return out


def _dedup_key(r: dict) -> tuple[str, str]:
    # punctuation-insensitive (artist, title) — the same song can resolve to different MB
    # recording mbids / slightly different canonical titles across chunks ("Mum?" vs "Mum").
    norm = lambda x: re.sub(r"[^a-z0-9 ]", " ", (x or "").lower()).strip()  # noqa: E731
    return norm(r.get("artist")), re.sub(r"\s+", " ", norm(r.get("title")))


def matches_recognized(r: dict, recognized: list[tuple[str, str]]) -> bool:
    """Phase C cross-check: does this resolved identity match a track Shazam ALREADY recognized
    (artist AND title overlap)? If so the announcement is a mis-anchored duplicate of a song we
    already have — drop it instead of proposing it on an adjacent unrecognized track."""
    ra, rt = r.get("artist") or "", r.get("title") or ""
    return any(_title_ok(ra, na) and _title_ok(rt, nt) for na, nt in recognized if na and nt)


def resolve_and_anchor(candidates, tracks, s=None, *, resolve=None) -> list[dict]:
    """MB phase (network — run OFF the GPU lock): resolve each `(t0,t1,artist,title)` to a
    canonical identity, drop ones that duplicate a recognized track (Phase C cross-check), dedup
    repeated mentions, and anchor each to an unrecognized track."""
    s = s or get_settings()
    if resolve is None:
        def resolve(a, t):  # noqa: E306
            return mb_resolve(a, t, s)
    recognized = [
        (t.get("artist") or "", t.get("title") or "")
        for t in tracks if (t.get("artist") or "").strip() and (t.get("title") or "").strip()
    ]
    fallback = getattr(s, "announce_unresolved_fallback", True)
    items: list[tuple[float, float, dict]] = []
    seen: set = set()
    for cand in candidates:
        t0, t1, a, t = cand[0], cand[1], cand[2], cand[3]
        recap = cand[4] if len(cand) > 4 else False
        r = resolve(a, t)
        if r:
            ra = _norm(r.get("artist"))
            if not ra or ra in _JUNK_ARTIST or not (r.get("title") or "").strip():
                continue  # junk / placeholder resolution
        elif fallback and _norm(a) not in _JUNK_ARTIST and t.strip() and _norm(t) != _norm(a):
            # NEW-2: MB miss but the extraction is grounded in the host's words (Phase C) — keep it
            # as a low-confidence proposal (no mbid) rather than dropping the announcement. Skip the
            # degenerate case where the LLM just repeated the artist as the title (no real title).
            r = {"artist": a, "title": t, "mbid": None, "album": None}
        else:
            continue
        if matches_recognized(r, recognized):
            continue
        k = _dedup_key(r)
        if k in seen:
            continue
        seen.add(k)
        items.append((t0, t1, {**r, "recap": recap}))
    return anchor_proposals(items, tracks, s.announce_anchor_margin_s)


async def recognize_announcements(transcripts, tracks, s=None, *, llm=None, resolve=None) -> list[dict]:
    """Convenience (tool / tests): the LLM extract phase then the MB resolve+anchor phase."""
    s = s or get_settings()
    cands = await extract_candidates(transcripts, s, llm=llm)
    return resolve_and_anchor(cands, tracks, s, resolve=resolve)


def persist_proposals(client, recording_id: str, proposals: list[dict]) -> int:
    """Write proposed `track_overrides` (source='announcement'). Idempotent: clears this
    recording's prior unconfirmed announcement proposals first, and never clobbers a human
    confirmed/rejected override. Returns the number written. Service-role client."""
    client.table("track_overrides").delete().eq("recording_id", recording_id).eq(
        "source", "announcement").eq("status", "proposed").execute()
    existing = (
        client.table("track_overrides").select("start_sec,status")
        .eq("recording_id", recording_id).execute().data or []
    )
    locked = {float(o["start_sec"]) for o in existing if o["status"] in ("confirmed", "rejected")}
    rows = [
        {"recording_id": recording_id, "start_sec": p["start_sec"], "end_sec": p["end_sec"],
         "artist": p["artist"], "title": p["title"], "mbid": p.get("mbid"),
         "album": p.get("album"), "status": "proposed", "source": "announcement"}
        for p in proposals if p["start_sec"] not in locked
    ]
    if rows:
        client.table("track_overrides").upsert(rows, on_conflict="recording_id,start_sec").execute()
    return len(rows)
