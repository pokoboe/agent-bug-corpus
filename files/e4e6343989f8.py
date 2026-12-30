"""The ONE ordering of the reading passes, shared by every caller that builds it.

Why this module exists. `finalize_transcribe` and `tooling/resynthesize.py` both turn ASR
segments + diarization turns + music regions into `recordings.reading`, and each had its own
hand-typed copy of the pass order. They drifted, silently, on a PUBLISHED artefact:

  * resynthesize skipped `backextend_speech_starts`, so the cheapest targeted re-run in the
    debug-recording skill re-pinned 13 hand-verified speech-block starts to the music-stop
    instant (found 2026-09-03, fixed by adding the call — to the copy);
  * it also skipped `drop_hallucinations`, `snap_head_track_start` and the segment-level
    performance-bleed override, and passed `host_speaker=None` so the host fell back to raw
    air-time (`dominant_speaker`) instead of the structural `pick_host` — every one of those
    changes `segment_type` tags on a published recording;
  * ADR-0038 states the insert logic "runs identically in `finalize_transcribe` and
    `tooling/resynthesize.py`". It did not.

Adding the missing call to the copy fixes today's drift and guarantees tomorrow's. So the
order lives here once, as pure functions, and both callers invoke it. Ordering rules the
passes encode, in dependency order:

  1. hallucination filter FIRST — before speakers, transcripts and blocks, so boilerplate
     can neither reach the page nor glue itself onto the next real utterance;
  2. region edges (NEW-5) and the head-of-show snap (NEW-7) before host picking, because the
     host score reads track spans;
  3. structural `pick_host` before classification — the host stays host_speech even over a
     song, so transcripts and reading agree (ADR-0024 amend);
  4. geometry classify -> performance-bleed flips -> insert overrides: inserts win on
     overlap, so they are applied last;
  5. blocks, then insert block tags, then onset back-extension LAST — it moves only the
     display anchor, never a classification or insert tag.
"""

from app.pipeline.host import pick_host
from app.pipeline.inserts import (
    detect_insert_spans,
    override_block_types,
    override_segment_types,
)
from app.pipeline.reading import (
    backextend_speech_starts,
    build_reading_blocks,
    classify_segment_types,
    dominant_speaker,
    performance_bleed_flips,
    performance_bleed_ranges,
)
from app.pipeline.structure import _cue_score
from app.pipeline.tracks import snap_head_track_start, snap_region_edges, timeline_track_edges
from app.pipeline.types import TimelineEdges


def classify_for_reading(
    asr_segments: list[dict],
    assigned: list,
    turns: list[dict],
    raw_track_spans: list[dict],
    settings,
    total_duration: float | None = None,
    no_host_ranges: list[tuple[float, float]] | None = None,
    timeline_edges: TimelineEdges | None = None,
) -> dict:
    """Passes 2-4: honest track edges, the structural host, and a segment_type per segment.

    `no_host_ranges` (SPEC-0020 step 2b, `pipeline_timeline = "v2"`; None = v1, unchanged):
    spans where the timeline says no host is speaking — deep inside a song. A segment mostly
    inside one is never `host_speech`, whoever the host election picked, and the ranges join
    the bleed ranges so the reading blocks and the LLM text pass honour the same verdict.

    Pure. `assigned[i]` is the speaker of `asr_segments[i]` (a diarization cluster int in
    finalize, a speaker ordinal in the retro tools — any hashable id works).

    Returns everything the caller needs downstream, including the bleed vote so the block
    builder does not have to repeat it:
    `{track_spans, span_tuples, host_int, host_pick, seg_types, insert_spans, ident_idx, bleed}`.
    """
    diar_host = dominant_speaker(
        [(float(t["end"]) - float(t["start"]), t.get("speaker")) for t in (turns or [])]
    )
    if timeline_edges is not None:
        # SPEC-0020 step 2c-1 (v2): the outer edges of each music region's tracks come from the
        # timeline — the region start, and the next talk span's voice onset — instead of being
        # re-derived from ASR text and diarization after the segmenter drew them.
        track_spans = timeline_track_edges(raw_track_spans, timeline_edges.regions,
                                           timeline_edges.talk_onsets)
    else:
        track_spans, _snapped = snap_region_edges(raw_track_spans, asr_segments)
        track_spans, _head_snapped = snap_head_track_start(track_spans, turns or [], diar_host)
    span_tuples = [
        (float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])) for t in track_spans
    ]

    host_pick = pick_host(
        [{"start": float(s.get("start") or 0), "end": float(s.get("end") or 0), "speaker": spk}
         for s, spk in zip(asr_segments, assigned)],
        total_dur=total_duration,
        track_spans=span_tuples,
        cue_scores=[_cue_score(s.get("text") or "") for s in asr_segments],
    )
    host_int = host_pick.speaker

    seg_types = classify_segment_types(
        asr_segments, span_tuples, settings.reading_suppress_frac,
        speakers=assigned, host_speaker=host_int,
    )
    seg_items = [
        {"t": float(s.get("start") or 0), "end": float(s.get("end") or 0), "speaker": spk}
        for s, spk in zip(asr_segments, assigned)
    ]
    for i in performance_bleed_flips(seg_items, span_tuples, host_int):
        if seg_types[i] == "host_speech":
            seg_types[i] = "sung_lyrics"
    n_no_host = 0
    if no_host_ranges:
        for i, s in enumerate(asr_segments):
            a, b = float(s.get("start") or 0), float(s.get("end") or 0)
            inside = sum(max(0.0, min(b, r1) - max(a, r0)) for r0, r1 in no_host_ranges)
            if seg_types[i] == "host_speech" and inside > 0.5 * max(1e-6, b - a):
                seg_types[i] = "sung_lyrics"
                n_no_host += 1
    insert_spans, ident_idx = detect_insert_spans(asr_segments, track_spans)
    seg_types = override_segment_types(asr_segments, seg_types, insert_spans, ident_idx)
    bleed = performance_bleed_ranges(seg_items, span_tuples, host_int)
    if no_host_ranges:
        bleed = sorted([*bleed, *no_host_ranges])

    return {
        "track_spans": track_spans,
        "span_tuples": span_tuples,
        "host_int": host_int,
        "host_pick": host_pick,
        "seg_types": seg_types,
        "insert_spans": insert_spans,
        "ident_idx": ident_idx,
        # Reused by `assemble_blocks` instead of being recomputed there (the vote is
        # O(regions x segments) and was the finalizer's dominant CPU cost, paid twice).
        # RANGES ONLY — they are times. The companion `performance_voices` returns speaker
        # IDS in THIS function's domain (diarization cluster ints), and the block builder
        # numbers speakers by display ordinal; passing that set across tagged the wrong
        # voice as a performer (REC-0f9d2aa6: clusters [0,1] vs ordinals [1,2]).
        "bleed_ranges": bleed,
        "n_no_host": n_no_host,  # step 2b: segments the timeline took off the host
    }


def assemble_blocks(
    asr_segments: list[dict],
    seg_ordinals: list,
    music_spans: list[dict],
    settings,
    host_ordinal,
    ident_idx,
    insert_spans: list[dict],
    turns: list[dict],
    bleed_ranges: list | None = None,
    empty_spans: list | None = None,
    backextend: bool = True,
) -> list[dict]:
    """Pass 5: build the reading blocks, tag inserts, then back-extend the onsets.

    The back-extension is LAST and is not optional: a speech block starts at its first
    TRANSCRIBED word, which lags the DJ talking over a track's fading outro because Whisper
    drops the over-music words. Only the diarization VAD hears that voice.
    """
    blocks = build_reading_blocks(
        asr_segments, seg_ordinals, music_spans, settings, host_ordinal, ident_idx,
        bleed_ranges=bleed_ranges,
    )
    override_block_types(blocks, insert_spans)
    if turns and backextend:
        backextend_speech_starts(blocks, turns, settings.reading_onset_backextend_max_s,
                                 empty_spans=empty_spans)
    return blocks
