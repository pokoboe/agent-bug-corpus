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
_STATION_RE = re.compile(
    r"\b\d{2,3}\.\d\b|\bF\.?M\.?\b|\bА\.?М\.?\b|\bУКВ\b|в\s+эфире", re.IGNORECASE
)

# Segment types not woven into the article/summary (still rendered behind a toggle + searchable).
NON_HOST_TYPES = {"sung_lyrics", "station_id", "ambient"}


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
    head_s: float = 30.0,
) -> str:
    """ADR-0025 L2: host_speech | sung_lyrics | station_id. **WHO speaks decides, not the
    music overlap (ADR-0024 amend):** a block by the HOST (the dominant recurring speaker) is
    always host_speech — even talking over/inside a song (naming the track, reading the chart).
    Only a NON-host voice mostly inside a track (overlap >= frac) is sung lyrics / a played
    record; a short head-of-show block with a station call-sign is a sung ident. Non-destructive
    — the block is only TAGGED (the view filters by type), never dropped."""
    if host_speaker is not None and block.get("speaker") is not None and block["speaker"] == host_speaker:
        return "host_speech"
    bs, be = float(block["t"]), float(block["end"])
    dur = max(be - bs, 1e-6)
    inside = sum(max(0.0, min(be, te) - max(bs, ts)) for ts, te in track_spans)
    if inside / dur >= frac:
        return "sung_lyrics"
    text = block.get("text") or ""
    if bs < head_s and len(text.split()) <= 16 and _STATION_RE.search(text):
        return "station_id"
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
    for b in blocks:
        if (b["end"] - b["t"]) <= _FRAGMENT_MAX_DUR and len(b["text"].split()) <= 1:
            pending = f"{pending} {b['text']}".strip()
            continue
        if pending:
            b = {**b, "text": f"{pending} {b['text']}".strip()}
            pending = ""
        out.append(b)
    if pending:
        if out:
            out[-1]["text"] = f"{out[-1]['text']} {pending}".strip()
        else:  # the whole input was fragments — keep them as one block rather than vanish
            out.append({"t": blocks[0]["t"], "end": blocks[-1]["end"], "kind": "speech",
                        "speaker": blocks[0]["speaker"], "text": pending,
                        "conf": blocks[0].get("conf")})
    return out


def build_reading_blocks(
    segments: list[dict], speakers: list, tracks: list[dict], settings,
    host_speaker: object | None = None,
) -> list[dict]:
    """Time-ordered reading blocks (raw text).

    `segments` = [{start, end, text}] in time order; `speakers` = parallel 1-based
    speaker ordinals (int|None); `tracks` = [{start_sec, end_sec, track_id?, artist?,
    title?}]. A speech block ends on a speaker change, a gap > reading_block_gap_s, a
    word cap (navigation split), or a track start (music interrupts the talk).
    """
    music_starts = sorted(float(t["start_sec"]) for t in tracks)

    def crosses_music(a: float, b: float) -> bool:
        return any(a <= ms <= b for ms in music_starts)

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
            blocks.append({
                "t": round(cur["t"], 2), "end": round(cur["end"], 2),
                "kind": "speech", "speaker": cur["speaker"], "text": cur["text"].strip(),
                "conf": conf,
            })
        cur = None

    for seg, spk in zip(segments, speakers):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        c = seg.get("confidence")
        if cur is not None and (
            spk != cur["speaker"]
            or start - cur["end"] > settings.reading_block_gap_s
            or cur["words"] >= settings.reading_block_max_words
            or crosses_music(cur["end"], start)
        ):
            flush()
        if cur is None:
            cur = {"t": start, "end": end, "speaker": spk, "text": text,
                   "words": len(text.split()),
                   "conf_sum": float(c) if c is not None else 0.0, "conf_n": 1 if c is not None else 0}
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
    track_spans = [
        (float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])) for t in tracks
    ]
    # The caller (finalize) supplies the structurally-picked host ordinal; fall back to the
    # max-talk-time speaker for callers without it (resynthesize / direct tests).
    if host_speaker is None:
        host_speaker = dominant_speaker([(b["end"] - b["t"], b["speaker"]) for b in blocks])
    blocks = classify_reading_blocks(blocks, track_spans, settings.reading_suppress_frac, host_speaker)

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
    return overlap >= min_overlap and growth <= _REFINE_MAX_GROWTH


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
    """Clean each speech block's text in place (marker round-trip) and return
    (blocks, article) where article = the joined cleaned speech text (for summary +
    featured). A block whose marker the model dropped keeps its raw text."""
    prompts = prompts_for(language)
    # ADR-0025 L2: let the LLM rescue mid-track host announcements the heuristic tagged as
    # sung_lyrics (flips them to host_speech) BEFORE chunking, so they're cleaned + woven into
    # the article. Best-effort — a flaky LLM leaves the heuristic tag.
    await reclassify_lyric_blocks(blocks, prompts, settings)
    prev_tail = ""
    article_parts: list[str] = []
    for chunk in _chunk_indices(blocks, settings.synth_chunk_words):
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
            txt = cleaned.get(i)
            # NEW-3 guard: the small model can drop a `[[N]]` and shift / merge the surviving
            # markers' bodies, so a valid marker returns ANOTHER block's text (cross-block bleed
            # → duplicated reading blocks). Accept a cleaned body only if it still belongs to
            # THIS block (resembles its raw text and hasn't absorbed a neighbour); else keep raw.
            if txt and _refine_acceptable(txt, blocks[i]["text"], settings.synth_refine_min_overlap):
                blocks[i]["text"] = txt
            article_parts.append(blocks[i]["text"])
        if settings.synth_stitch_words > 0:
            prev_tail = _tail(blocks[chunk[-1]]["text"], settings.synth_stitch_words)
    return blocks, "\n\n".join(article_parts).strip()
