"""Announcement recognizer (Phase A) — recover track identity from the host's speech.

Validated in docs/announcement-recognizer-plan.md on real recordings: the DJ names ~85% of tracks;
an LLM extracts (artist, title); MusicBrainz scoped by the artist validates + cleans. This turns
that into PROPOSED identities for the UNRECOGNIZED tracks they overlap — written to the
`track_overrides` overlay (status='proposed', source='announcement'), surfaced to the moderator,
public ONLY on human confirmation (ADR-0007/0016). Reuses the overlay + fusion — no new path.

Pure core (`time_chunks` / `parse_tracks` / `anchor_proposals`) + injected LLM/MB for tests.
"""

import difflib
import json
import math
import re

import httpx

from app.core.config import get_settings
from app.core.ratelimit import musicbrainz_wait
from app.llm import get_llm
from app.pipeline.namefix import MIN_SCORE, similarity, skeleton

_SYS = "You extract music-track announcements from a radio DJ's transcribed speech."
# The speech is often transcribed phonetically in Cyrillic ("Мэллоу", "Эйрплейн"); MusicBrainz
# indexes the real Latin spelling, and a naive transliteration ("mellou") doesn't resolve there.
# So we ask the LLM to ROMANIZE each name using its knowledge of the real act — the catalog gate
# (MB must confirm) rejects any wrong guess, and `grounded` still requires the name to phonetically
# match a word the DJ actually said, so this widens recall without inviting invention.
_PROMPT = (
    "From the DJ speech below, list EVERY track the DJ announces (just played, playing, or about "
    "to play). The speech may be transcribed phonetically in Cyrillic; give each artist and title "
    "in its STANDARD LATIN / ENGLISH spelling using your knowledge of the real act "
    "(e.g. «Мэллоу» -> Mellow, «Эйрплейн» -> Airplane, «Пичес» -> Peaches). Only acts the DJ "
    'actually names; do NOT invent. Return JSON of the exact form {"tracks": [{"artist": "...", '
    '"title": "..."}]}. Use "" for a field you are unsure of.\n\n'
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
def _mb_get(path: str, params: dict, s) -> dict:
    musicbrainz_wait(s.musicbrainz_rate_s)  # process-wide etiquette gate (core.ratelimit)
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
    # Primary: artist -> arid -> recording (precise when the artist name is searchable).
    arts = _mb_get("artist", {"query": artist, "limit": 1}, s).get("artists") or []
    if arts:
        arid, aname = arts[0].get("id"), arts[0].get("name") or artist
        recs = _mb_get(
            "recording", {"query": f"({title}) AND arid:{arid}", "limit": 1}, s
        ).get("recordings") or []
        if recs and recs[0].get("id") and _title_ok(title, recs[0].get("title") or ""):
            return {"artist": aname, "title": recs[0]["title"], "mbid": recs[0]["id"]}
    # Fallback: a combined artist+title recording search. The bare artist-name search is fragile —
    # a real band ("Mellow") returns nothing at rank 1 though the recording exists — so verify BOTH
    # sides of the combined hit (title tokens + phonetic artist match) to stay a validator.
    qa, qt = _lucene(artist), _lucene(title)
    if not qa or not qt:
        return None  # nothing left to query with — an all-punctuation name is not a lookup
    recs = _mb_get(
        "recording", {"query": f'artist:"{qa}" AND recording:"{qt}"', "limit": 1}, s
    ).get("recordings") or []
    if recs and recs[0].get("id"):
        got_t = recs[0].get("title") or ""
        got_a = ((recs[0].get("artist-credit") or [{}])[0].get("name")) or ""
        if _title_ok(title, got_t) and _artist_ok(artist, got_a):
            return {"artist": got_a, "title": got_t, "mbid": recs[0]["id"]}
    return None


# Placeholder "artists" the LLM emits when it can't name one — never a real proposal.
_LUCENE_BARE = re.compile(r'[+\-&|!(){}[\]^"~*?:\\/]+')


def _lucene_bare(q: str) -> str:
    """Neutralise Lucene metacharacters for an UNQUOTED query.

    `_lucene` is the QUOTED-phrase escaper: inside quotes only a backslash and a quote
    can break out, so it strips those two and nothing else. Unquoted, the whole
    metacharacter set is live — «Sunn O)))» has unbalanced parens, «AC/DC» opens a regex,
    «Godspeed You! Black Emperor» carries a `!`. Each is a 400 that `_mb_get` swallows
    into `{}`, which the retry loop below then reads as a transient failure and pays for
    three times, rate-gated, per candidate. `tooling/probe_mention_mbid.py` gained this
    escaper on 2026-09-12 and the production writer did not; found by /code-review.
    """
    return _LUCENE_BARE.sub(" ", q or "").strip()


def mb_resolve_artist(name: str, s) -> dict | None:
    """The MusicBrainz artist PHONETICALLY IDENTICAL to `name`, or None. SPEC-0005 (A8).

    `mb_resolve` needs an (artist, title) pair and resolves through a recording. A host who
    introduces an act and then TRANSLATES its name in the next breath defeats it: «Ле Солдат
    Инку Нью» — «Неизвестный солдат» extracts as `('Le Soldat Incu Nu', 'Неизвестный солдат')`,
    the gloss goes into the title slot, no recording matches, and the whole announcement is
    dropped. The act is in MusicBrainz and the host named it.

    The acceptance rule is skeleton IDENTITY — `similarity == 1.0` — not a threshold, so there
    is nothing to tune. That matters because every threshold tried on this archive had an
    INVERTED margin: at 0.82, «Шейка Ремити» scores *Eremiti* 0.824 ABOVE the true *Cheikha
    Rimitti* 0.800, and «Нилс Клайн» scores *Nils Nelleßen* — a German actor — 0.824 while the
    true *Nels Cline* is 0.941. Identity refuses all four. It also refuses the two true ones,
    and that is the trade: a miss costs a moderator an empty slot, a wrong link costs a public
    identity that `images.py` will give a portrait to.

    Measured: `Le Soldat Incu Nu` → *Le Soldat Inconnu* at 1.000, runner-up *Le Soldat Pony* at
    0.846.

    This is INSIDE the catalog gate, not a way round it. `announce_unresolved_fallback` is off
    because proposing raw LLM text made "a proposal that was not a catalog entity at all"; what
    this returns is an artist row with an MBID.
    """
    from app.pipeline.entities import _acts  # module-level would be a cycle-free import

    name = (name or "").strip()
    if not name or _norm(name) in _JUNK_ARTIST:
        return None
    q = _lucene_bare(name)
    if not q:
        return None  # «!!!» is non-empty until the metacharacters go, and an empty query asks
                     # MusicBrainz for everything
    # `_mb_get` swallows every exception into `{}`, which a caller cannot tell apart from "no
    # such artist" — and on a THROTTLED connection that made this resolver nondeterministic:
    # measured 1 proposal in 3 identical calls. For a measurement that is a wrong number; for a
    # pass that writes proposals it is a job that randomly does or does not propose.
    #
    # The discriminator is reliable: a genuine miss is `{"count": 0, "artists": [], ...}`, never
    # a bare `{}`. So a response with no "artists" key at all is a FAILURE, and failure is
    # retried rather than read as an answer. Persistent failure proposes nothing — the same
    # outcome as a miss, but reached honestly and not by accident.
    payload: dict = {}
    for _ in range(3):
        payload = _mb_get("artist", {"query": q, "limit": 25}, s)
        if "artists" in payload:
            break
    # No explicit "still failing -> None" branch: a failed payload has no rows, no row is an
    # identity, and the uniqueness test below returns None anyway. That branch was written and
    # then removed because no mutation could kill it — it produced the same answer as falling
    # through, which is this repo's own definition of a guard not worth keeping.
    rows = payload.get("artists") or []
    hits = {}
    for row in rows:
        got = (row.get("name") or "").strip()
        if not row.get("id") or not got or similarity(name, got) != 1.0:
            continue
        # ADR-0016 §5. The skeleton drops «& UA», so `similarity('Towa Tei', 'Towa Tei & UA')`
        # is 1.000 in BOTH directions — identity alone collapses a named act onto a duo credit
        # and a duo credit onto one member, and either is the error D4 refuses on the track
        # path. The first version of this guard was `>` and refused only the growing half:
        # «Towa Tei & UA» resolved to «Towa Tei» with an MBID, ready for one-click confirm and
        # a permanent portrait. Equality is the rule — the host named N acts, so the answer
        # names N.
        if _acts(got) != _acts(name):
            continue
        hits[row["id"]] = got
    if len(hits) != 1:
        return None  # 0 = not in MB under that spelling; >1 = a homonym set, never a coin toss
    # Uniqueness was judged inside a RELEVANCE-RANKED window. If MusicBrainz says there are more
    # matches than it returned, a second act with the identical name may be sitting outside it
    # and "unique" would be a coin toss — which this path WRITES, and `images.py` turns a
    # confirmed link into the act's permanent public portrait. The total is already in the
    # payload, so this costs no extra request.
    if int(payload.get("count") or 0) > len(rows):
        return None
    mbid, canonical = next(iter(hits.items()))
    # `title: None` on purpose — the gloss is NOT a track title, and `apply_track_overrides`
    # only assigns a title that is not None, so the machine's stays.
    # `artist_only` is what the junk guard keys off — NOT `title is None`. Keying on the title
    # meant any resolver that merely FORGOT the field produced a titleless public proposal
    # instead of being dropped as a placeholder. `anchor_proposals` picks named keys, so the
    # marker never reaches `track_overrides`.
    return {"artist": canonical, "title": None, "mbid": mbid, "album": None, "artist_only": True}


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


def _lucene(s: str) -> str:
    """Strip the two characters that break a quoted Lucene phrase. A trailing backslash escapes
    our own closing quote, so MB answers 400 and `_mb_get` swallows it — a resolvable track then
    silently resolves to nothing."""
    return (s or "").replace("\\", " ").replace('"', " ").strip()


def _artist_ok(want: str, got: str) -> bool:
    """Does MB's credited artist verify the name we asked about? `similarity` compares phonetic
    skeletons and returns 0.0 when either is under 4 chars, so short real acts ("Air", "CQ",
    "Mum") could never pass a similarity gate at all — an exact normalized match stands in for
    them. Otherwise require namefix's own MIN_SCORE (0.80): true pairs score 0.90-1.00 and
    unrelated names top out at 0.67, so it sits in the gap — the shipped 0.70 left only a 0.03
    margin over that false-match ceiling on a path that emits a proposal WITH an mbid.

    What this gate CANNOT do is separate near-homophones (measured: Mellow/Yellow 0.889,
    Peaches/Beaches 0.800) — no skeleton threshold can. `_title_ok` is what carries that weight:
    the fallback accepts only when the TITLE tokens also overlap."""
    if not want or not got:
        return False
    if _norm(want) == _norm(got):
        return True
    return similarity(want, got) >= MIN_SCORE


# A romanized name and the Cyrillic the DJ said reduce to SIMILAR (rarely identical) skeletons —
# measured 0.86-1.00 for real pairs (Mellow<-Мэллоу 0.89, Airplane<-Эйрплейн 0.92), vs namefix's
# false-match ceiling of 0.67. So ground by FUZZY skeleton ratio, not equality.
_GROUND_SKEL_SIM = 0.82


def skel_words(text: str) -> set[str]:
    """The phonetic skeletons of the DJ's spoken words (len >= 4). Lets a romanized name ("Mellow")
    ground against the Cyrillic the DJ actually said ("Мэллоу"). Short words are dropped so a brief
    lookalike can't match."""
    return {sk for w in re.findall(r"[^\W\d_]+", text or "") if len(sk := skeleton(w)) >= 4}


def grounded(text_norm: str, name: str, frac: float = 0.6, tskel: set[str] | None = None) -> bool:
    """Is `name` actually present in the host's words? Exact normalized substring, or >= frac of
    its significant tokens as whole words, or (cross-script, `tskel` = `skel_words(text)`) >= frac
    of its tokens FUZZY-matching a spoken word's skeleton. Phase C: drops LLM hallucinations — we
    only ever propose what the DJ really said; the cross-script path lets a romanized Latin name
    ground against Cyrillic speech ("Mellow" <- «Мэллоу») without accepting an invented one."""
    nn = _norm(name)
    if nn and nn in text_norm:
        return True
    toks = [t for t in nn.split() if len(t) > 2]
    if toks:
        present = sum(1 for t in toks if re.search(r"\b" + re.escape(t) + r"\b", text_norm))
        if present >= max(1, math.ceil(frac * len(toks))):
            return True
    if tskel:  # cross-script: the romanized name's skeletons phonetically match spoken words
        stoks = [sk for w in name.split() if len(sk := skeleton(w)) >= 4]
        if stoks:
            present = sum(
                1 for sk in stoks
                if any(difflib.SequenceMatcher(None, sk, ts).ratio() >= _GROUND_SKEL_SIM
                       for ts in tskel)
            )
            if present >= max(1, math.ceil(frac * len(stoks))):
                return True
    return False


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
        tskel = skel_words(text)  # for grounding a romanized name against Cyrillic speech
        recap = is_recap(text)
        for a, t in parse_tracks(raw):
            if not (a and t) or _norm(a) in _JUNK_ARTIST or _norm(t) in _JUNK_ARTIST:
                continue  # placeholder title too (the looser cross-script ground could match one)
            if grounded(tn, a, tskel=tskel) and grounded(tn, t, tskel=tskel):  # Phase C
                out.append((t0, t1, a, t, recap))
    return out


def _dedup_key(r: dict) -> tuple[str, str]:
    # punctuation-insensitive (artist, title) — the same song can resolve to different MB
    # recording mbids / slightly different canonical titles across chunks ("Mum?" vs "Mum").
    norm = lambda x: re.sub(r"[^a-z0-9 ]", " ", (x or "").lower()).strip()  # noqa: E731
    return norm(r.get("artist")), re.sub(r"\s+", " ", norm(r.get("title")))


def matches_recognized(r: dict, recognized: list[tuple[str, str]]) -> bool:
    """Phase C cross-check: does this resolved identity match a track Shazam ALREADY recognized?

    Two shapes, because SPEC-0005 introduced a proposal with NO title:

    * **artist AND title** overlap for a normal pair — the announcement is a mis-anchored
      duplicate of a song we already have, so drop it rather than propose it on a neighbour.
    * **artist alone** when `title` is None. The pair path has the title as corroboration; the
      artist-only path has none, so the artist matching a recognized track is the ONLY signal
      that the host was introducing that song rather than a new one. Until 2026-09-12 this
      returned False for every titleless proposal — `_title_ok("", got)` builds an empty token
      set and always fails — so the check was dead on the exact path that needed it most, and
      an already-recognized act could be proposed onto a neighbouring song with an MBID.
    """
    ra, rt = r.get("artist") or "", r.get("title") or ""
    if not rt:
        return any(_title_ok(ra, na) for na, _ in recognized if na)
    return any(_title_ok(ra, na) and _title_ok(rt, nt) for na, nt in recognized if na and nt)


def resolve_and_anchor(candidates, tracks, s=None, *, resolve=None,
                       resolve_artist=None) -> list[dict]:
    """MB phase (network — run OFF the GPU lock): resolve each `(t0,t1,artist,title)` to a
    canonical identity, drop ones that duplicate a recognized track (Phase C cross-check), dedup
    repeated mentions, and anchor each to an unrecognized track."""
    s = s or get_settings()
    injected = resolve is not None
    if resolve is None:
        def resolve(a, t):  # noqa: E306
            return mb_resolve(a, t, s)
    if resolve_artist is None and not injected:
        # Only default the artist-only fallback when the PAIR resolver is also ours. A caller
        # that injects `resolve` is controlling resolution — defaulting here would silently put
        # a network call into a path the caller had deliberately stubbed, which is exactly what
        # it did to this module's own unit suite the first time.
        def resolve_artist(a):  # noqa: E306
            return mb_resolve_artist(a, s)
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
        if r is None and resolve_artist is not None:
            # SPEC-0005 / A8: the pair failed, but the ARTIST may still be a catalog entity —
            # the host translated the name instead of naming a track. Artist-only, identity-
            # grounded, MBID or nothing.
            r = resolve_artist(a)
        if r:
            ra = _norm(r.get("artist"))
            # An artist-only resolution (SPEC-0005) legitimately has NO title — the gloss must
            # not become one — and it says so explicitly. Everything else must still carry a
            # title or it is a placeholder resolution, as before.
            if not ra or ra in _JUNK_ARTIST:
                continue
            if not r.get("artist_only") and not (r.get("title") or "").strip():
                continue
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


async def recognize_announcements(
    transcripts, tracks, s=None, *, llm=None, resolve=None
) -> list[dict]:
    """Convenience (tool / tests): the LLM extract phase then the MB resolve+anchor phase."""
    s = s or get_settings()
    cands = await extract_candidates(transcripts, s, llm=llm)
    return resolve_and_anchor(cands, tracks, s, resolve=resolve)


def gap_fill(existing: list[dict], proposals: list[dict]) -> list[dict]:
    """Pure merge policy for the shared announcement overlay: return only the proposals whose
    track slot nobody has claimed yet.

    Setlist fusion (setlist.py, entity_resolution) and the chunk recognizer (this module,
    transcribe synthesis) both write proposed `track_overrides(source='announcement')`. The
    recognizer runs first; setlist's later pass used to REPLACE its work — fine when setlist was
    the stronger source, but since #3B the recognizer is stronger (it romanizes Cyrillic-announced
    foreign acts and resolves them in MusicBrainz), so setlist was overwriting the richer result.
    Setlist may therefore only FILL slots the recognizer left empty."""
    covered = {round(float(o["start_sec"]), 2) for o in existing}
    return [p for p in proposals if round(float(p["start_sec"]), 2) not in covered]


def persist_proposals(client, recording_id: str, proposals: list[dict], *,
                      mode: str = "replace") -> int:
    """Write proposed `track_overrides` (source='announcement'). Never clobbers a human
    confirmed/rejected override. Returns the number of rows written. Service-role client.

    `mode` is the overlay's merge policy — it lives HERE because two producers share the overlay
    and every writer must honour it (the runner's synthesis pass, setlist fusion, and the
    `tooling/recognize_announcements.py` debug re-run all land in this one function):
      * "replace"  — the recognizer's own set replaces its previous one (idempotent re-run).
      * "gap_fill" — add only slots nobody has proposed yet; existing rows are left ALONE, so a
        moderator's edits on a proposed row survive and the recognizer's identities stand.

    Ordering is upsert-THEN-delete on purpose: the old clear-then-insert lost every proposal if
    the insert failed after the delete committed (recovering them needs a full re-synthesis, not
    a re-run of entity_resolution). Failing mid-way now leaves stale rows, never none.
    """
    current = (
        client.table("track_overrides").select("start_sec,status,source")
        .eq("recording_id", recording_id).execute().data or []
    )
    locked = {round(float(o["start_sec"]), 2)
              for o in current if o["status"] in ("confirmed", "rejected")}
    mine = [o for o in current
            if o["status"] == "proposed" and o.get("source") == "announcement"]
    if mode == "gap_fill":
        proposals = gap_fill(mine, proposals)
    rows = [
        {"recording_id": recording_id, "start_sec": p["start_sec"], "end_sec": p["end_sec"],
         "artist": p["artist"], "title": p["title"], "mbid": p.get("mbid"),
         "album": p.get("album"), "status": "proposed", "source": "announcement"}
        for p in proposals if round(float(p["start_sec"]), 2) not in locked
    ]
    if rows:
        client.table("track_overrides").upsert(rows, on_conflict="recording_id,start_sec").execute()
    if mode == "replace":
        keep = {round(float(r["start_sec"]), 2) for r in rows}
        stale = [float(o["start_sec"]) for o in mine
                 if round(float(o["start_sec"]), 2) not in keep]
        if stale:
            client.table("track_overrides").delete().eq("recording_id", recording_id).eq(
                "source", "announcement").eq("status", "proposed").in_("start_sec",
                                                                       stale).execute()
    return len(rows)
