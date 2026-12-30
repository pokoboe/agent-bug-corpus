"""The reading view — a timecoded, cleaned transcript (the product).

Turns raw ASR segments + diarization + the recognized tracklist into an ordered list
of **reading blocks**, each keeping its time anchor:

  * speech: {"t", "end", "kind": "speech", "speaker": <1-based ordinal|null>, "text"}
  * music : {"t", "end", "kind": "music", "track_id", "artist", "title"}

`build_reading_blocks` is pure + LLM-free, so the timecoded view exists even when the
LLM is down. `refine_blocks` then cleans each speech block's text in bounded chunks while
preserving its anchor (marker round-trip, synthesis.refine_marked_chunk), so cleaning
costs the same handful of LLM calls as the old whole-transcript refine.
"""

import asyncio
import re

from app.pipeline.synthesis import (
    _tail,
    prompts_for,
    reclassify_lyric_blocks,
    refine_marked_chunk,
)

# A station ident / call-sign at the head of a show (sung jingle), e.g. "KDLE … Indy 103.1
# FM" / "в эфире «Экзотика»". Conservative — paired with head-position + brevity so a host
# merely *saying* the station mid-show stays host_speech. The LLM (L2) refines this.
# The bare-frequency alternative is constrained to the FM broadcast band (87.0-107.9). It used
# to be any `\d{2,3}\.\d`, and this test runs BEFORE the host gate, so an ordinary opening line
# with a number in it ("сегодня у нас 15.5 минут музыки", <=16 words, t<30s) was tagged
# `station_id` — a NON_HOST_TYPE, so the show's first line dropped out of the article, the
# summary and entity extraction.
_STATION_RE = re.compile(
    r"\b(?:8[7-9]|9\d|10[0-7])\.\d\b|\bF\.?M\.?\b|\bА\.?М\.?\b|\bУКВ\b|в\s+эфире", re.IGNORECASE
)
# How far into the show classify_block_type's head-of-show ident check applies. Safe at 30s
# there because it only ever sees an already-merged, naturally pause-bounded BLOCK — a block
# that is both short and this early is inherently a distinct conversational unit.
_HEAD_IDENT_S = 30.0
# build_reading_blocks's OWN pre-merge scan (below) instead tests raw ASR SEGMENTS, which are
# far shorter than a natural utterance — Whisper breaks mid-sentence, so a 30s window there
# would catch any offhand mention of a frequency well into the host's live monologue (observed:
# "and the folks who run 103.1, they asked me," at 14.6s — ordinary narration, not a jingle).
# A true station ident is the literal top of the show, so this window is deliberately tight.
_HEAD_IDENT_SEGMENT_S = 6.0

# Segment types not woven into the article/summary (still rendered behind a toggle + searchable).
# insert_* = station furniture (news bulletins / promos, NEW-4) — excluding them here keeps
# newsreader names and trailer slogans out of people/topics/summary automatically.
NON_HOST_TYPES = {"sung_lyrics", "station_id", "ambient", "insert_news", "insert_promo"}


def dominant_speaker(pairs: list[tuple[float, object]]) -> object | None:
    """The host = the speaker with the most total talk-time. `pairs` = [(duration, speaker)].
    On single-DJ radio the host recurs across the whole show and dominates air-time; a singer
    is confined to one song. Returns None when there are no labelled turns."""
    by: dict = {}
    for dur, spk in pairs:
        if spk is None:
            continue
        by[spk] = by.get(spk, 0.0) + max(0.0, float(dur))
    return max(by, key=by.get) if by else None


def classify_block_type(
    block: dict,
    track_spans: list[tuple[float, float]],
    frac: float,
    host_speaker: object | None = None,
    head_s: float = _HEAD_IDENT_S,
) -> str:
    """ADR-0025 L2: host_speech | sung_lyrics | station_id. **WHO speaks decides, not the
    music overlap (ADR-0024 amend):** a block by the HOST (the dominant recurring speaker) is
    always host_speech — even talking over/inside a song (naming the track, reading the chart).
    Only a NON-host voice mostly inside a track (overlap >= frac) is sung lyrics / a played
    record; a short head-of-show block with a station call-sign is a sung ident. Non-destructive
    — the block is only TAGGED (the view filters by type), never dropped."""
    bs, be = float(block["t"]), float(block["end"])
    text = block.get("text") or ""
    # A head-of-show call-sign readout is station furniture regardless of WHO reads it — a
    # short announcer clip is exactly the case diarization folds into the nearest (host)
    # cluster (REC-ad3b4040: "KDLE... 103.1" at 0:00 landed on the host's speaker id), so
    # gating this on speaker identity would hide it. Checked BEFORE the host gate.
    if bs < head_s and len(text.split()) <= 16 and _STATION_RE.search(text):
        return "station_id"
    if (host_speaker is not None and block.get("speaker") is not None
            and block["speaker"] == host_speaker):
        return "host_speech"
    dur = max(be - bs, 1e-6)
    inside = sum(max(0.0, min(be, te) - max(bs, ts)) for ts, te in track_spans)
    if inside / dur >= frac:
        return "sung_lyrics"
    return "host_speech"


def classify_reading_blocks(
    blocks: list[dict], track_spans: list[tuple[float, float]], frac: float,
    host_speaker: object | None = None,
) -> list[dict]:
    """Tag every speech block with `segment_type` in place (ADR-0025); music markers untouched."""
    for b in blocks:
        if b.get("kind") == "speech":
            b["segment_type"] = classify_block_type(b, track_spans, frac, host_speaker)
    return blocks


def classify_segment_types(
    segments: list[dict], track_spans: list[tuple[float, float]], frac: float,
    speakers: list | None = None, host_speaker: object | None = None,
) -> list[str]:
    """Per-ASR-segment `segment_type` for the transcripts table (same rule as the reading
    blocks). `speakers` = parallel speaker ids so a host segment inside a song stays host_speech.
    Non-destructive — the rows are kept."""
    spks = speakers if speakers is not None else [None] * len(segments)
    return [
        classify_block_type(
            {"t": float(s["start"]), "end": float(s.get("end") or s["start"]),
             "text": s.get("text") or "", "speaker": spk},
            track_spans, frac, host_speaker,
        )
        for s, spk in zip(segments, spks)
    ]


def _is_fragment(item: dict) -> bool:
    """A sub-second unassigned sliver — Whisper strands one of these on almost every
    music boundary (the "It's" at the Dee Dee King region edge). It carries no speaker
    vote, so a bleed walk must step OVER it instead of treating it as a foreign voice
    and cutting the chain."""
    return (item.get("speaker") is None
            and float(item["end"]) - float(item["t"]) <= 1.5)


def performance_voices(
    items: list[dict],
    track_spans: list[tuple[float, float]],
    host: object | None,
    *,
    edge_s: float = 5.0,
    min_share: float = 0.9,
    min_items: int = 3,
) -> set:
    """Voices whose WHOLE presence in the show sits inside or flush against music.

    Diarization lumps sung vocals into their own cluster(s) (the accepted D1
    behaviour), so such a cluster is a performing voice, never a studio guest: a guest
    talks *between* songs, in the open. This gives NEW-6 an evidence source for the
    case where a region carries no transcribed vocals at all (the band drowns them
    out) — REC-4e4faa37, where the a-cappella intro was the only text near the song.
    Pure. `min_share` of the voice's items must be inside a region or within `edge_s`
    of one, over at least `min_items` items.
    """
    stats: dict = {}
    for it in items:
        spk = it.get("speaker")
        if spk is None or spk == host:
            continue
        t, end = float(it["t"]), float(it["end"])
        # OVERLAP with the region widened by edge_s — an a-cappella intro starts before
        # the region, so a containment test would wrongly call it "away from music".
        near = any(t <= b + edge_s and end >= a - edge_s for a, b in track_spans)
        total, hits = stats.get(spk, (0, 0))
        stats[spk] = (total + 1, hits + (1 if near else 0))
    return {
        spk for spk, (total, hits) in stats.items()
        if total >= min_items and hits / total >= min_share
    }


def performance_bleed_flips(
    items: list[dict],
    track_spans: list[tuple[float, float]],
    host: object | None,
    *,
    gap_s: float = 8.0,
    max_bleed_s: float = 45.0,
    min_inside: int = 2,
) -> set[int]:
    """NEW-6: an a-cappella intro / rap-over-nothing tail of a song lands OUTSIDE the
    detected music region (there is no music for the detector to see) and classifies
    as host_speech — with HIGH ASR confidence, so the low-conf lyric reclassifier
    misses it too (the Dee Dee King "Mash Potato Time" case, REC-ad3b4040).

    Rule: the non-host voice that DOMINATES inside a music region is the performing
    voice; contiguous same-voice items chained to either edge of that region (inter-
    gap <= gap_s, total bleed <= max_bleed_s per side) are part of the performance.
    An interview guest next to a song never fires it — guests don't sing inside the
    region (>= min_inside items required). Pure; `items` = time-ordered speech items
    [{t, end, speaker}] at any granularity (blocks or ASR segments). Returns the
    indexes to flip host_speech -> sung_lyrics.

    FALLBACK (REC-4e4faa37): a loud mix can leave a region with NO transcribed vocals
    at all, so there is nothing to vote with. Then any voice that `performance_voices`
    established as show-wide performance (never heard away from music) is accepted at
    that region's edges — the a-cappella intro is often the only text the song gets.
    """
    flips: set[int] = set()
    perf_voices = performance_voices(items, track_spans, host)
    for a, b in track_spans:
        by_spk: dict = {}
        for it in items:
            mid = (float(it["t"]) + float(it["end"])) / 2
            spk = it.get("speaker")
            if a <= mid <= b and spk is not None and spk != host:
                by_spk[spk] = by_spk.get(spk, 0) + 1
        performer = max(by_spk, key=by_spk.get) if by_spk else None
        if performer is not None and by_spk[performer] < min_inside:
            performer = None
        if performer is None and not perf_voices:
            continue

        def accepts(spk, _performer=performer) -> bool:
            """The performing voice for this region — the in-region vote when there is
            one, else any show-wide performance voice."""
            if spk is None or spk == host:
                return False
            return spk == _performer if _performer is not None else spk in perf_voices
        # left of the region: walk backwards from the edge
        edge = a
        pending: list[int] = []
        for i in range(len(items) - 1, -1, -1):
            it = items[i]
            if float(it["end"]) > a + 0.5:
                continue
            if _is_fragment(it):  # transparent: never breaks the chain
                pending.append(i)
                continue
            if (not accepts(it.get("speaker")) or edge - float(it["end"]) > gap_s
                    or a - float(it["t"]) > max_bleed_s):
                break
            flips.add(i)
            flips.update(pending)
            pending = []
            edge = float(it["t"])
        # right of the region: walk forwards
        edge = b
        pending = []
        for i, it in enumerate(items):
            if float(it["t"]) < b - 0.5:
                continue
            if _is_fragment(it):
                pending.append(i)
                continue
            if (not accepts(it.get("speaker")) or float(it["t"]) - edge > gap_s
                    or float(it["end"]) - b > max_bleed_s):
                break
            flips.add(i)
            flips.update(pending)
            pending = []
            edge = float(it["end"])
    return flips


def performance_bleed_ranges(
    items: list[dict], track_spans: list[tuple[float, float]], host: object | None
) -> list[tuple[float, float]]:
    """`performance_bleed_flips` as TIME RANGES, so a coarser layer can consume it.

    Reading blocks are merged runs — a block's midpoint often sits outside the short
    music region, so the performer vote can't be taken at block granularity (it comes
    out empty; observed on REC-ad3b4040). Always compute the vote on ASR segments and
    map the result onto blocks by time.
    """
    flips = performance_bleed_flips(items, track_spans, host)
    return [(float(items[i]["t"]), float(items[i]["end"])) for i in sorted(flips)]


def in_ranges(t: float, end: float, ranges: list[tuple[float, float]]) -> bool:
    """Does [t, end] overlap any range by more than half its own length?"""
    dur = max(end - t, 1e-6)
    covered = sum(max(0.0, min(end, b) - max(t, a)) for a, b in ranges)
    return covered / dur > 0.5


# A <=1-word speech block this short is a Whisper edge-fragment (it times a recap's first
# word at the pre-track boundary), not a real turn — fold it forward, never emit it alone.
_FRAGMENT_MAX_DUR = 0.8


def _fold_fragments(blocks: list[dict]) -> list[dict]:
    """Fold a degenerate speech block (<= _FRAGMENT_MAX_DUR and <= 1 word) into the NEXT
    speech block — Whisper times a recap's first word at the pre-track edge, which the
    music-flush would otherwise orphan as a ~0-duration block. Prepend (it's the start of
    that next utterance); if nothing follows, append to the previous block. `blocks` is the
    speech-only list (music markers are added afterwards)."""
    out: list[dict] = []
    pending = ""
    # A folded fragment's CLASS must survive the fold. A one-word ident ("KDLE" at 0:00) or a
    # short performance-bleed sliver is exactly the degenerate shape this folds, and dropping
    # the flag buried it in the next host block — the very failure NEW-4/NEW-6 exist to fix,
    # since the tagging pass downstream keys off `b["ident"]` / `b["bleed"]`.
    pending_flags: dict[str, bool] = {}
    for b in blocks:
        if (b["end"] - b["t"]) <= _FRAGMENT_MAX_DUR and len(b["text"].split()) <= 1:
            pending = f"{pending} {b['text']}".strip()
            for f in ("ident", "bleed"):
                if b.get(f):
                    pending_flags[f] = True
            continue
        if pending:
            b = {**b, "text": f"{pending} {b['text']}".strip(),
                 **{f: True for f in pending_flags}}
            pending, pending_flags = "", {}
        out.append(b)
    if pending:
        if out:
            out[-1]["text"] = f"{out[-1]['text']} {pending}".strip()
            for f in pending_flags:
                out[-1][f] = True
        else:  # the whole input was fragments — keep them as one block rather than vanish
            out.append({"t": blocks[0]["t"], "end": blocks[-1]["end"], "kind": "speech",
                        "speaker": blocks[0]["speaker"], "text": pending,
                        "conf": blocks[0].get("conf"), **pending_flags})
    return out


# Band/label names often open with an article ("The Good Life"). When the DJ names the act right
# before its track and the track cuts in before he finishes, Whisper strands the lone article at
# the tail of the pre-track block while the name resumes in the next one. Closed set of DEFINITE
# articles only (en/fr/es/de/it), matched Latin-only: a bare definite article is an unnatural way
# to END a sentence, so a trailing one is almost always a dangling name-start — whereas indefinite
# articles ("a"/"an"/"un") and ambiguous homographs ("i"=English "I") were dropped as false-
# positive risks. Paired with the same-speaker + before-a-track guards below.
_DANGLING_ARTICLES = {
    "the", "le", "la", "les", "el", "los", "las", "der", "die", "das", "il", "lo", "gli",
}
# The article must be the last thing the DJ got out before the track cut in, so the resumed name
# has to be the FIRST speech after that track — not any speech block later in the show.
_FOLD_MAX_GAP_S = 600.0


def _fold_dangling_articles(blocks: list[dict]) -> list[dict]:
    """Fold a lone trailing article at a speech block's end FORWARD past an interrupting track.

    REC-fa8b0fc9: the DJ says "…The" then the track cuts in and he finishes "Good Life…" after it,
    so the band name reads "«The" | [track] | "Good Life»" across two blocks. If a speech block
    ENDS with a lone Latin article and the very next block is a music marker, move the article to
    the start of the next speech block so the name reads whole. Text only — timings and the music
    marker are untouched; scoped to the across-a-track case (a bare article before ordinary
    following speech is left alone). Pure; mutates block text in place.
    """
    for i, b in enumerate(blocks):
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if b.get("kind") != "speech" or nxt is None or nxt.get("kind") != "music":
            continue
        toks = (b.get("text") or "").split()
        if len(toks) < 2:  # never empty a block down to nothing
            continue
        raw = toks[-1]
        if raw.rstrip("«»\"'").endswith((".", "!", "?", "…")):
            continue  # the justification is "an article is an unnatural way to END a sentence" —
            # a sentence-final "…Die." / "…La." is a finished sentence, not a dangling name-start
        bare = raw.strip("«»\"'.,!?…").lower()
        if not bare.isascii() or bare not in _DANGLING_ARTICLES:
            continue
        # Bound the reach: only across an uninterrupted MUSIC run, and only if the DJ resumes
        # within the gap cap. Unbounded, a show-closing "...the" was folded into the sign-off
        # fifteen minutes and three tracks later.
        j = i + 1
        while j < len(blocks) and blocks[j].get("kind") == "music":
            j += 1
        if j >= len(blocks) or blocks[j].get("kind") != "speech":
            continue
        if blocks[j].get("speaker") != b.get("speaker"):
            continue  # same DJ bracketing the track — never attribute the article to a guest
        gap = float(blocks[j].get("t") or 0) - float(b.get("end") or b.get("t") or 0)
        if gap > _FOLD_MAX_GAP_S:
            continue
        article = toks[-1].strip(".,!?…")  # keep casing / opening quote; drop trailing punctuation
        b["text"] = " ".join(toks[:-1]).rstrip()
        blocks[j]["text"] = f"{article} {blocks[j]['text']}".strip()
    return blocks


# Diarization (pyannote) sometimes emits one continuous utterance as two abutting same-speaker
# turns (observed a zero-gap split at 452.03 mid-announcement). Chain back across such a split so
# the recovered onset is the utterance's true start, not the split point — but only within this
# gap, so a genuine pause between two separate turns stays a real boundary.
_ONSET_CHAIN_GAP_S = 1.5


def backextend_speech_starts(
    blocks: list[dict], turns: list[dict], max_backextend_s: float,
    empty_spans: list | None = None,
) -> list[dict]:
    """Move a speech block's start back to the true voice onset (`reading_onset_backextend_max_s`).

    A block's start is its first TRANSCRIBED word. When the DJ talks over a track's outro,
    Whisper drops those over-music words, so the block starts late — pinned to the music-stop
    instant (observed: the block start equals the previous track's detected end, and the owner
    hand-pulled every one 1-9 s earlier). Diarization VAD (`turns`) hears the voice through the
    fading music, so snap the block start back to the onset of the turn that CONTAINS the block's
    first word, chaining across any contiguous same-speaker split (`_ONSET_CHAIN_GAP_S`) to reach
    the utterance's real start. The containment test, the same-speaker chain, the cap and the
    previous-speech-block bound together keep it from ever reaching into an earlier utterance or a
    song's sung vocals.

    **`empty_spans` are spans a decode of the audio found EMPTY** (SPEC-0012 part 2, defect
    A11). The diarizer hearing a voice is one opinion; when the onset recovery went back and
    decoded that span and no words came out, the anchor must not move into it. Without this the
    cap is the only bound left, and a diarization turn that begins inside a song drags the block
    start to exactly `max_backextend_s` before its first word — measured across five recordings
    as a cluster of nine blocks at +7.2 to +8.3 s, every one of them the cap firing, every one a
    block that opens where nobody is speaking.

    Pure; mutates `block['t']` in place (display anchor only — run AFTER classification/overrides
    so the moved start can never change a host_speech/sung_lyrics tag). Returns `blocks`.
    """
    empty = sorted((float(a), float(b)) for a, b in (empty_spans or []))
    if not turns or max_backextend_s <= 0:
        return blocks
    spans = sorted(
        (float(t["start"]), float(t.get("end") or t["start"]), t.get("speaker")) for t in turns
    )
    prev_speech_end = 0.0  # don't overlap the previous utterance's TEXT span
    prev_block_t = float("-inf")  # don't precede the previous block's start (keep `reading` sorted)
    for b in blocks:
        if b.get("kind") == "speech":
            fw = float(b["t"])  # first-word start = current block start
            # the immediate turn the first word sits in (the LATEST turn that still contains it)
            idx = None
            for i, (s, e, _spk) in enumerate(spans):
                if s <= fw <= e:
                    idx = i
            if idx is not None:
                onset, _, spk = spans[idx]
                j = idx
                while j - 1 >= 0:  # chain back over a contiguous same-speaker split
                    ps, pe, pspk = spans[j - 1]
                    if pspk == spk and ps < onset and onset - pe <= _ONSET_CHAIN_GAP_S:
                        onset, j = ps, j - 1
                    else:
                        break
                # A speech block MAY overlap a track marker's span (talk-over-outro), but its
                # start must never precede the preceding block's own `t` — a short jingle/ident
                # marker (>= music_min_block_s) can sit closer than the cap, and nothing
                # re-sorts `recordings.reading`, so an earlier start makes time run backward.
                new_t = max(onset, fw - max_backextend_s, prev_speech_end, prev_block_t)
                # Never into a span the audio says is empty: clamp to its end, which is the
                # block's own first word, i.e. do not move at all.
                for es, ee in empty:
                    if es - 0.05 <= new_t < ee - 0.05:
                        new_t = max(new_t, ee)
                if new_t < fw - 0.25:  # only when it meaningfully moves the start earlier
                    b["t"] = round(new_t, 2)
            prev_speech_end = max(prev_speech_end, float(b["end"]))
        prev_block_t = float(b["t"])
    return blocks


def build_reading_blocks(
    segments: list[dict], speakers: list, tracks: list[dict], settings,
    host_speaker: object | None = None,
    ident_idx: set[int] | None = None,
    bleed_ranges: list | None = None,
) -> list[dict]:
    """Time-ordered reading blocks (raw text).

    `segments` = [{start, end, text}] in time order; `speakers` = parallel 1-based
    speaker ordinals (int|None); `tracks` = [{start_sec, end_sec, track_id?, artist?,
    title?}]. A speech block ends on a speaker change, a gap > reading_block_gap_s, a
    word cap (navigation split), a track start (music interrupts the talk), or a
    performance-bleed boundary (NEW-6 — an a-cappella intro/tail must not share a block
    with host talk, else the block is a mix that can only be tagged one way).

    `ident_idx` (NEW-4, indexes into `segments`) marks standalone station-ident lines
    detected anywhere in the show (`inserts.detect_insert_spans`) — these never merge
    with neighbouring talk either, else a 2-second call-sign readout is swallowed whole
    into a multi-minute host_speech block and the tag becomes unrecoverable at block
    level (REC-ad3b4040: a mid-show re-ID landed inside a 72s block and was lost). A
    head-of-show call-sign (bare `_STATION_RE`, no `_IDENT` phrasing) gets the SAME
    isolation on its own, checked per raw segment here — the very first segment often
    runs straight into the host's live monologue with no gap at all (REC-ad3b4040's
    own "KDLE... 103.1" at 0:00), so by classify time the merged block is already
    50+ words and classify_block_type's own head_s/word-count gate can no longer see
    the ident buried at its start.
    """
    music_starts = sorted(float(t["start_sec"]) for t in tracks)

    def crosses_music(a: float, b: float) -> bool:
        return any(a <= ms <= b for ms in music_starts)

    _spans = [
        (float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])) for t in tracks
    ]
    _host = host_speaker if host_speaker is not None else dominant_speaker([
        (float(s.get("end") or 0.0) - float(s.get("start") or 0.0), spk)
        for s, spk in zip(segments, speakers)
    ])
    _seg_items = [
        {"t": float(s.get("start") or 0.0),
         "end": float(s.get("end") or s.get("start") or 0.0), "speaker": spk}
        for s, spk in zip(segments, speakers)
    ]
    # `bleed_ranges` lets the caller hand in what it already computed: finalize runs the same
    # O(regions x segments) vote for its segment-level flips, so it was paid twice per
    # recording on the dominant CPU cost of the finalizer.
    #
    # ONLY the ranges may cross that boundary, because they are TIMES. `performance_voices`
    # returns SPEAKER IDS, and the caller's ids are not ours: finalize votes in diarization
    # CLUSTER ints while this function's blocks are numbered by display ORDINAL (measured on
    # REC-0f9d2aa6: clusters [0,1] vs ordinals [1,2]). Handing that set across tagged the
    # wrong voice as a performer. It is cheap and it is local — always compute it here.
    if bleed_ranges is None:
        bleed_ranges = performance_bleed_ranges(_seg_items, _spans, _host)
    _perf_voices = performance_voices(_seg_items, _spans, _host)

    def is_bleed(t: float, end: float) -> bool:
        return bool(bleed_ranges) and in_ranges(t, end, bleed_ranges)

    def is_head_ident(start: float, text: str) -> bool:
        return (start < _HEAD_IDENT_SEGMENT_S and len(text.split()) <= 16
                and bool(_STATION_RE.search(text)))

    _ident_idx = ident_idx or set()

    blocks: list[dict] = []
    cur: dict | None = None

    def flush() -> None:
        nonlocal cur
        if cur and cur["text"].strip():
            # `conf` = mean ASR confidence of this block's segments (None when unknown). Used by
            # the LLM lyrics-reclassifier (ADR-0033 P2-C: low confidence flags sung vocals that
            # carry no recognized track); pipeline-internal — ResultsRepository.set_reading
            # strips it at persist time (not part of ReadingBlock).
            conf = (cur["conf_sum"] / cur["conf_n"]) if cur["conf_n"] else None
            block = {
                "t": round(cur["t"], 2), "end": round(cur["end"], 2),
                "kind": "speech", "speaker": cur["speaker"], "text": cur["text"].strip(),
                "conf": conf,
            }
            # NEW-6: mark performance content so the LLM Pass-1 reclassifier can't undo
            # the tag (rap/sermon reads like speech). Pipeline-internal — stripped at persist.
            if cur.get("bleed"):
                block["bleed"] = True
            # NEW-4: a standalone station-ident line, isolated so its tag survives to
            # classify time regardless of who diarization thinks is speaking. Pipeline-
            # internal — stripped at persist.
            if cur.get("ident"):
                block["ident"] = True
            blocks.append(block)
        cur = None

    for i, (seg, spk) in enumerate(zip(segments, speakers)):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        c = seg.get("confidence")
        seg_bleed = is_bleed(start, end)
        seg_ident = i in _ident_idx or is_head_ident(start, text)
        if cur is not None and (
            spk != cur["speaker"]
            or start - cur["end"] > settings.reading_block_gap_s
            or cur["words"] >= settings.reading_block_max_words
            or crosses_music(cur["end"], start)
            or seg_bleed != cur["bleed"]  # NEW-6: performance content gets its own block
            or seg_ident or cur.get("ident")  # NEW-4: an ident line never merges with talk
        ):
            flush()
        if cur is None:
            cur = {"t": start, "end": end, "speaker": spk, "text": text,
                   "words": len(text.split()), "bleed": seg_bleed, "ident": seg_ident,
                   "conf_sum": float(c) if c is not None else 0.0,
                   "conf_n": 1 if c is not None else 0}
        else:
            cur["text"] += " " + text
            cur["end"] = end
            cur["words"] += len(text.split())
            if c is not None:
                cur["conf_sum"] += float(c)
                cur["conf_n"] += 1
    flush()

    # 3b-i: fold Whisper edge-fragments (a recap's first word stranded at a track boundary)
    # forward so the reading view shows no 0-duration orphan blocks.
    blocks = _fold_fragments(blocks)

    # ADR-0025 L2: TAG speech blocks (host_speech / sung_lyrics / station_id) instead of
    # dropping them — the reading view filters by type, but the text stays. The HOST (dominant
    # speaker) is always host_speech even talking over a song (ADR-0024 amend), so a mid-track
    # announcement is never hidden as lyrics.
    # `_spans` / `_host` above already resolved the regions and the caller's host (or the
    # segment-level fallback) — reuse both so the split boundary and the tag boundary can
    # never disagree.
    blocks = classify_reading_blocks(
        blocks, _spans, settings.reading_suppress_frac, _host
    )
    # NEW-4: a block built from a detected standalone ident line (see the isolation above)
    # is station_id here with no geometry/speaker vote needed — it was already found by
    # inserts.detect_insert_spans (en/ru/es cues, any position) or the head-of-show scan.
    # Not the final word, though: the runner's later override_block_types(insert_spans) can
    # still re-tag it insert_news/insert_promo if a news bulletin or promo turns out to open
    # ON this exact line (e.g. the ident IS the bulletin's lead-in sting) — deliberately, since
    # that carries more information than a bare "it's furniture" tag.
    for b in blocks:
        if b.get("ident"):
            b["segment_type"] = "station_id"

    # NEW-6: a-cappella intros/tails — the performing voice bleeding past the detected
    # region edges is lyrics, not host speech. Voted on SEGMENTS (a merged block's
    # midpoint usually falls outside a short region), applied to blocks by time; the
    # blocks were already SPLIT on these same ranges, so coverage is all-or-nothing.
    for b in blocks:
        if b.get("bleed") and b.get("segment_type") == "host_speech":
            b["segment_type"] = "sung_lyrics"

    # NEW-6b (REC-f9cae424): an established PERFORMANCE voice inside a region is
    # performance too — mark it `bleed` so the Pass-1 text rescue can't undo geometry.
    # Whisper transcribing English singing into the show's language produces lines that
    # read exactly like speech ("Поехали, поехали"), and the model flips them every time.
    # Safe by construction: the HOST is never a performance voice (excluded there) and
    # never reaches `sung_lyrics` (classify_block_type returns host_speech for the host
    # regardless of geometry) — so ADR-0024 H1 talk-island preservation is untouched.
    # A voice also heard away from music stays eligible for the rescue (it may be the
    # host that diarization mislabeled over a song — the D1 case Pass 1 exists for).
    if _perf_voices:
        for b in blocks:
            if (b.get("segment_type") == "sung_lyrics"
                    and b.get("speaker") in _perf_voices):
                b["bleed"] = True

    for t in tracks:
        blocks.append({
            "t": round(float(t["start_sec"]), 2),
            "end": round(float(t.get("end_sec") or t["start_sec"]), 2),
            "kind": "music",
            "track_id": t.get("track_id"),
            "artist": t.get("artist"),
            "title": t.get("title"),
        })

    # Music sorts before a speech block at the same instant (the marker introduces the run).
    blocks.sort(key=lambda b: (b["t"], 0 if b["kind"] == "music" else 1))

    # A band name split by its own track ("«The" | [track] | "Good Life»") — reunite the article
    # with the name in the next block (needs the sorted, music-interleaved list).
    _fold_dangling_articles(blocks)

    # One voice -> no "Speaker 1" noise (honest empty: "Single speaker").
    voices = {b["speaker"] for b in blocks if b["kind"] == "speech" and b["speaker"] is not None}
    if len(voices) <= 1:
        for b in blocks:
            if b["kind"] == "speech":
                b["speaker"] = None
    return blocks


# A cleaned block never legitimately grows much (refine removes filler, fixes spelling); a
# big jump in content tokens means the marker absorbed a neighbour's body (append/merge).
_REFINE_MAX_GROWTH = 1.4


def _content_tokens(text: str) -> set[str]:
    """Lowercased word tokens of length >= 4 (drops function words / punctuation so the
    checks below key on distinctive content: names, nouns, titles)."""
    return {w for w in re.findall(r"\w+", (text or "").lower()) if len(w) >= 4}


def _refine_acceptable(cleaned: str, raw: str, min_overlap: float) -> bool:
    """Is a refined block trustworthy, or did the marker round-trip corrupt it (NEW-3)?
    Reject on EITHER failure mode of the small model's `[[N]]` remap:
      * low content overlap with its OWN raw text -> a shifted marker carrying another
        block's body (full replacement);
      * content ballooned (> _REFINE_MAX_GROWTH x) -> the marker absorbed a neighbour's
        body (append/merge), which duplicates that neighbour across two blocks.
    On reject the caller keeps the raw text (correct, just unpolished)."""
    tc, tr = _content_tokens(cleaned), _content_tokens(raw)
    if not tc and not tr:
        return True
    if not tc or not tr:
        return False
    overlap = len(tc & tr) / len(tc | tr)
    growth = len(tc) / len(tr)
    # Token SETS can't see self-duplication (the model echoing the body twice has an
    # identical set) — also cap raw word-count growth, with multiplicity (2026-07-02).
    word_growth = len(cleaned.split()) / max(1, len(raw.split()))
    return (overlap >= min_overlap and growth <= _REFINE_MAX_GROWTH
            and word_growth <= _REFINE_MAX_GROWTH)


def _chunk_indices(blocks: list[dict], max_words: int) -> list[list[int]]:
    """Group speech-block indices into chunks whose joined word count stays under cap."""
    chunks: list[list[int]] = []
    cur: list[int] = []
    words = 0
    for i, b in enumerate(blocks):
        if b["kind"] != "speech" or b.get("segment_type") in NON_HOST_TYPES:
            continue  # ADR-0025: sung lyrics / idents are tagged-but-excluded from the prose
        w = len(b["text"].split())
        if cur and words + w > max_words:
            chunks.append(cur)
            cur, words = [], 0
        cur.append(i)
        words += w
    if cur:
        chunks.append(cur)
    return chunks


def chunk_speech_texts(blocks: list[dict], max_words: int) -> list[str]:
    """Cleaned speech grouped into ~max_words parts (for summary + entity extraction —
    one LLM call per part, NOT one per block)."""
    return [
        "\n\n".join(blocks[i]["text"] for i in chunk)
        for chunk in _chunk_indices(blocks, max_words)
    ]


async def refine_blocks(
    blocks: list[dict], settings, language: str | None = None
) -> tuple[list[dict], str]:
    """Clean the speech blocks + build the article — dispatching by engine (ADR-0035).

    `synth_text_engine="tier"`: Tier 0/1 punctuation+truecase stack (CPU, seconds; no
    marker protocol to corrupt) with automatic fallback to the LLM path when no backend
    serves the language. `"llm"`: the legacy full-LLM marker-round-trip refine."""
    if settings.synth_text_engine == "tier":
        from app.text.stack import enrich_blocks, punctuator_supports

        if punctuator_supports(language):
            prompts = prompts_for(language)
            # Lyric tagging still needs the LLM's judgment (~2-4 calls) — best-effort:
            # a downed Ollama must not stop the tier stack from producing the article.
            try:
                await reclassify_lyric_blocks(blocks, prompts, settings)
            except Exception as exc:  # noqa: BLE001 — tagging is an enhancement here
                print(f"lyric reclassify skipped (tier mode): {type(exc).__name__}: {exc}")
            metrics = await asyncio.to_thread(enrich_blocks, blocks, language, settings)
            if metrics is not None:
                print(f"text-stack: {metrics}")
                chunks = _chunk_indices(blocks, settings.synth_chunk_words)
                article = "\n\n".join(blocks[i]["text"] for c in chunks for i in c)
                return blocks, article.strip()
        print(f"text-stack: no backend for language={language!r} — falling back to LLM refine")
    return await _refine_blocks_llm(blocks, settings, language)


async def _refine_blocks_llm(
    blocks: list[dict], settings, language: str | None = None
) -> tuple[list[dict], str]:
    """Legacy full-LLM refine: clean each speech block's text in place (marker
    round-trip) and return (blocks, article). A block whose marker the model dropped
    keeps its raw text."""
    prompts = prompts_for(language)
    # ADR-0025 L2: let the LLM rescue mid-track host announcements the heuristic tagged as
    # sung_lyrics (flips them to host_speech) BEFORE chunking, so they're cleaned + woven into
    # the article. Best-effort — a flaky LLM leaves the heuristic tag.
    await reclassify_lyric_blocks(blocks, prompts, settings)
    prev_tail = ""
    chunks = _chunk_indices(blocks, settings.synth_chunk_words)
    rejected: list[int] = []
    total = 0
    for chunk in chunks:
        marked = "\n\n".join(f"[[{i}]] {blocks[i]['text']}" for i in chunk)
        # ADR-0033: one chunk's LLM failure (a transient Ollama drop the client's retry couldn't
        # ride out) must NOT sink the whole article — keep this chunk's RAW text and continue, so
        # the stage completes and the reading (reclassify tags + the cleaned chunks) persists.
        try:
            cleaned = await refine_marked_chunk(marked, prev_tail, prompts, settings)
        except Exception as exc:  # noqa: BLE001 — additive; degrade to raw for this chunk
            print(f"refine chunk failed (kept raw): {type(exc).__name__}: {exc}")
            cleaned = {}
        for i in chunk:
            total += 1
            txt = cleaned.get(i)
            # NEW-3 guard: the small model can drop a `[[N]]` and shift / merge the surviving
            # markers' bodies, so a valid marker returns ANOTHER block's text (cross-block bleed
            # → duplicated reading blocks). Accept a cleaned body only if it still belongs to
            # THIS block (resembles its raw text and hasn't absorbed a neighbour); else keep raw.
            if txt and _refine_acceptable(
                txt, blocks[i]["text"], settings.synth_refine_min_overlap
            ):
                blocks[i]["text"] = txt
            else:
                rejected.append(i)
        if settings.synth_stitch_words > 0:
            prev_tail = _tail(blocks[chunk[-1]]["text"], settings.synth_stitch_words)
    # Solo-retry pass (2026-07-02): a rejection usually means the model mangled the marker
    # numbering INSIDE a many-block chunk — the same block alone can't cross-bleed, so one
    # standalone retry recovers most of them (the 6:58 Fugs-show block failed chronically this
    # way and shipped raw ASR capitals into the article). The guard still vets the retry; a
    # block that fails twice stays raw (correct > polished). Cost: one extra call per reject.
    fixed = 0
    for i in rejected:
        try:
            solo = await refine_marked_chunk(f"[[{i}]] {blocks[i]['text']}", "", prompts, settings)
        except Exception:  # noqa: BLE001 — additive; the block just stays raw
            continue
        txt = solo.get(i)
        if txt and _refine_acceptable(txt, blocks[i]["text"], settings.synth_refine_min_overlap):
            blocks[i]["text"] = txt
            fixed += 1
    if rejected:
        # Observability (arch review 2026-07-02): rejected blocks stayed INVISIBLY raw before —
        # the count makes chronic per-block refine failures diagnosable from the worker log.
        print(f"refine: {len(rejected)}/{total} block(s) guard-rejected, {fixed} recovered solo, "
              f"{len(rejected) - fixed} kept raw")
    article = "\n\n".join(blocks[i]["text"] for chunk in chunks for i in chunk)
    return blocks, article.strip()
