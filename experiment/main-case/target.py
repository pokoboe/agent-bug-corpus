from __future__ import annotations



def music_regions(music_data) -> tuple[list[tuple[float, float]], str]:
    """The segmenter's music regions as `(start, end)`, plus the reason there are none. Pure.

    ONE reader of `data.segmentation`, because two of them would drift: `music_turn_stats`
    (SPEC-0008's counters, SPEC-0010's performer rule) and `restrand_gap_splits` (SPEC-0011)
    both need "where the songs are" and must agree about it — including about the cases where
    the answer is "we do not know", which is not the same as "there is no music".

    Every region in the payload IS a music region: `segmentation_payload` builds the list
    exclusively from `types.MusicRegion`, whose `as_dict` hardcodes `kind: "music"`. A
    `kind == "music"` filter here could never exclude anything and only looked like a guard.

    Gated to the `vad` engine. Under `segmentation_engine=structure` the regions come from
    energy plus ASR coverage minus a cue lexicon, and a host talking over a bed routinely falls
    inside one — so "inside music" would not mean what either caller needs it to mean.
    """
    seg = (music_data or {}).get("segmentation") or {}
    if not seg:
        return [], "no-segmentation-payload"
    if seg.get("engine") != "vad":
        return [], "engine-not-vad"
    # A malformed payload REPORTS, it does not raise. `restrand_gap_splits` made this the first
    # reader of `segmentation.regions` in the finalizer, and the finalizer's first act is
    # `clear_results` — so an exception here would leave a published recording with nothing at
    # all, where before it merely lost a measurement. Same threat model as the `utt_part` type
    # guard: a stage row a retro tool may also have written. (/code-review round 2, 2026-09-18.)
    try:
        regions = [(float(r["start"]), float(r["end"])) for r in (seg.get("regions") or [])]
    except (TypeError, ValueError, KeyError):
        return [], "malformed-regions"
    if not regions:
        return [], "no-music-regions"
    return regions, ""


def covers_region_start(start: float, end: float, regions) -> bool:
    """Does `[start, end)` STRADDLE the moment a music region begins? Pure.

    This is the signature of the `vad_filter` mis-mapping (SPEC-0011). A word decoded after a
    removed silence is mapped back onto the END of the previous speech region — and a music
    region begins exactly where a talk run ended, so the stranded word lands across that edge.
    Measured on every instance the archive holds, the head begins **0.15-0.36 s BEFORE** its
    region; rows that are genuinely inside a song sit 7.6, 83.8 and 138.7 s past that edge.
    Two populations, no overlap, and no threshold in between to tune.
    """
    return any(float(start) <= float(a) < float(end) for a, _b in regions)


def in_any_region(t: float, regions) -> bool:
    """Is the instant `t` inside one of `regions`? Pure. Half-open, so a row that begins
    exactly where a song ends is OUTSIDE it — a region's end is the first instant of talk."""
    return any(float(a) <= float(t) < float(b) for a, b in regions)


def inside_frac(start: float, end: float, regions) -> float:
    """Share of `[start, end]` that lies inside `regions`. Pure.

    The regions never overlap (they are the complement of the talk runs), so a plain sum is
    the covered length; a zero-length span is 0.0 rather than a division by zero.
    """
    dur = float(end) - float(start)
    if dur <= 0:
        return 0.0
    inside = sum(max(0.0, min(float(end), b) - max(float(start), a)) for a, b in regions)
    return inside / dur





def _is_part(v) -> bool:
    """A usable `utt_part`: a real integer. `bool` is an `int` in Python and must not pass —
    `utt_part: true` in a hand-written stage row would make `False + 1 == True` look adjacent."""
    return isinstance(v, int) and not isinstance(v, bool)


def restrand_gap_splits(segments: list[dict], music, settings) -> tuple[list[dict], dict]:
    """SPEC-0011 (defect A10): publish a word where it was spoken. Pure.

    `AsrTranscription` decodes with `vad_filter=True`, so faster-whisper hands Whisper the audio
    with the silences removed and maps the timestamps back. A word decoded immediately after a
    long removed silence can be mapped onto the END of the previous speech region — 18 seconds
    early on `79f9308a`. `_segment_rows` then splits the segment at that word gap, which is what
    stops the WHOLE sentence from being dated at the early time, and leaves its first word there:

        15.69 - 16.53  «Еще»                                  inside Deep Purple — Lazy
        34.48 - 37.94  «раз всю почтеннейшую публику приветствуем»

    One row of the host's sentence published inside a song and attributed to a singer, and a
    sentence that starts mid-phrase. **The stranded row is the product of that mitigation, not a
    failure of it** — and everything downstream is correct on a wrong input: the row sits in a
    track span so `classify_block_type` answers `sung_lyrics`, it overlaps the singing cluster so
    `_assign_speakers` gives it that speaker.

    The fact that makes this a RULE and not a guess: the two rows came from ONE Whisper segment.
    Re-decoded from the real audio with the production settings, segment [2] is 15.69-37.94 and
    reads «Еще раз всю почтеннейшую публику приветствуем» with a single 17.95 s word gap inside
    it (`tooling/probe_strand_origin.py`). Whisper believed they were one utterance and was right;
    only its timestamps were wrong. So `_segment_rows` records the cut (`utt`, `utt_part`) and
    this pass undoes it where the evidence says it hurt.

    A row moves onto its successor when ALL of these hold:

      * both came from the same Whisper segment and are ADJACENT within it (`utt_part` + 1) and
        adjacent in the list — a hallucination dropped between them breaks both, and rejoining
        across a deletion would glue text that was never adjacent;
      * they are in time order, and the earlier row is at most `asr_strand_max_words` words;
      * the earlier row STRADDLES the instant its music region begins. This is the condition
        /code-review added in 2026-09-18 and it is what separates a stranded head from a row
        that is genuinely singing — "inside a music region" does not mean "inside a song",
        because the regions are the COMPLEMENT of the talk runs over `segmentation_min_talk_s`;
      * and lies at least `asr_strand_min_inside_frac` inside it — the straddle alone would
        also admit a head mostly BEFORE the music, which is the host's last words, correctly
        placed;
      * the successor starts OUTSIDE every music region and is itself less than
        `asr_strand_min_inside_frac` inside one — two fragments inside the same song are a
        lyric being transcribed, not a sentence that lost its head.

    The text is prepended to the successor, which keeps its own start; the stranded row is
    dropped. **Words are only re-anchored, never invented or deleted** — the recording's word
    count is invariant, which `verify_text_properties` asserts over generated input.

    What it must refuse, and why each refusal is load-bearing:

      * **A3's case.** A DJ shouting over a track outro is real speech and belongs where it is.
        An independent utterance is its own Whisper segment, so it carries no pairing and this
        never sees it. A3 is about such text being LOST; this must not start deleting the cases
        where it survived.
      * **Real sung lyrics** (defect C2's territory). A lyric line is not the head of the next
        segment, so the pairing test excludes it.
      * **Acting blind.** No segmentation payload, a non-`vad` engine or no regions means the
        rule does not run, and `info["skipped"]` says which.

    Returns `(rows, info)` with `info = {n_restranded, restranded_words, near_miss, skipped}`.
    `near_miss` counts pairs that satisfied everything EXCEPT the straddle, so a show where the
    two VAD passes disagree about the boundary is distinguishable from a show with nothing to
    repair — both otherwise report zero, which is defect G4's shape. The input
    dicts are never mutated: the merged row is a copy, so the stage payload this reads stays
    exactly what the ASR stage produced and a second finalize of the same job is identical.
    """
    info = {"n_restranded": 0, "restranded_words": 0, "near_miss": 0, "skipped": ""}
    regions, why = music_regions(music)
    if why:
        info["skipped"] = why
        return list(segments), info
    frac = float(settings.asr_strand_min_inside_frac)
    max_words = int(settings.asr_strand_max_words)
    if frac <= 0 or max_words <= 0:
        # A threshold that means "do not look" must not act on everything. `music_turn_stats`
        # grew the same refusal after review found a 0 threshold reporting a whole show as
        # singing; here a frac of 0 would make EVERY row "inside music". The two settings are
        # named APART: collapsing them onto one string is the ambiguity the 2026-09-16 review
        # removed from `not_measured`, and an operator has to know which knob switched this off.
        info["skipped"] = "inside-frac-disabled" if frac <= 0 else "max-words-disabled"
        return list(segments), info

    out: list[dict] = []
    i = 0
    while i < len(segments):
        a = segments[i]
        b = segments[i + 1] if i + 1 < len(segments) else None
        text = (a.get("text") or "").strip()
        a0, a1 = float(a.get("start") or 0.0), float(a.get("end") or 0.0)
        # (1) Do these two rows come from ONE cut utterance, in order, with a short head?
        paired = (
            b is not None
            and a.get("utt") is not None
            and a.get("utt") == b.get("utt")
            # Typed, not merely present, and `bool` is not an integer here however much
            # Python says it is: these come back through JSON from a stage row a retro tool
            # may also have written. `"0" + 1` would raise AFTER `clear_results` has emptied
            # the recording, and `utt_part: true` would make `False + 1 == True` look adjacent.
            and _is_part(a.get("utt_part"))
            and _is_part(b.get("utt_part"))
            and b["utt_part"] == a["utt_part"] + 1
            and 0 < len(text.split()) <= max_words
            and a1 <= float(b.get("start") or 0.0)
        )
        # (2) Is the head sitting in a song while its own sentence resumes in the open?
        #     The successor must be where the host actually is: it must START outside every
        #     region, and the second clause only ever refuses more — a row beginning a hair
        #     before a region and then running ten seconds into it is a lyric, not a sentence
        #     missing its head, and prepending to that publishes the host's word as a song's.
        b0 = float((b or {}).get("start") or 0.0)
        b1 = float((b or {}).get("end") or 0.0)
        placed = paired and (
            inside_frac(a0, a1, regions) >= frac
            and not in_any_region(b0, regions)
            and inside_frac(b0, b1, regions) < frac
        )
        # (3) Does the head STRADDLE the moment the music starts? That is the mis-mapping's
        #     own signature and the one thing that separates this from a row that is genuinely
        #     singing. /code-review 2026-09-18: "inside a music region" alone is satisfied by
        #     real sung lyrics, because the regions are the COMPLEMENT of the talk runs over
        #     `segmentation_min_talk_s = 12.0`. Measured over every candidate row in the
        #     archive, the five real strandings begin 0.15-0.36 s BEFORE their region and the
        #     three real lyric rows 7.6, 83.8 and 138.7 s after it.
        #
        #     A head landing just AFTER the edge is refused rather than repaired — for a rule
        #     that rewrites the published archive a missed repair is the cheap error — but it
        #     is COUNTED, because the two VAD passes either side of this comparison are
        #     independent (`region.start` from the segmenter's Silero pass, `head.start` from
        #     faster-whisper's own) and nothing forces the sign of their disagreement. Without
        #     `near_miss`, a show where they disagree by +0.1 s would report exactly what a
        #     show with nothing to repair reports: zero. That is defect G4's shape.
        if placed and covers_region_start(a0, a1, regions):
            merged = dict(b)
            merged["text"] = f"{text} {(b.get('text') or '').strip()}".strip()
            info["n_restranded"] += 1
            info["restranded_words"] += len(text.split())
            out.append(merged)
            i += 2            # `a` is consumed INTO `b`; `b` starts outside the music, so it
            continue          # can never itself be a stranded head and needs no second look
        if placed:
            info["near_miss"] += 1
        out.append(a)
        i += 1
    return out, info
