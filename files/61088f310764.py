"""Named shapes for the segmentation passes.

Why this module exists. `docs/pipeline-architecture-review.md` §4: the pipeline moves five
different things between passes and spells all five `list[dict]` with `start`/`end` keys, so
nothing stops a music REGION being handed to a pass that wants a song BLOCK, or a span whose
time key is `t` reaching one that reads `start_sec`. That is not hypothetical — it is the
shape of several defects in the register, and it is why a change to one pass keeps surprising
another 20 minutes into a re-run.

There is no type checker in this project (ruff only), so annotations alone would be
decoration. Enforcement here is at RUNTIME and comes from three things:

1. **Attribute access.** `r.start` raises immediately where `r["start"]` on the wrong dict
   silently reads a different field, or `r.get("start")` silently returns None.
2. **Frozen.** A pass cannot edit its input in place. The bug that made `assemble.py`
   necessary was a pass mutating shared block dicts.
3. **`require()`**, called at the boundaries that matter, so passing a `MusicRegion` where a
   `SongBlock` belongs fails on the spot with both names in the message.

Persistence keeps `list[dict]`: these are worker-internal pass shapes, not DTOs. `as_dict()`
is the one conversion, at the edge.

Converted: region production -> block segmentation (`refine_music_regions`,
`vad_music_regions`, `subtract_talk_islands`, `segment_music_blocks`, `build_tracks`,
`_window_starts`), and the probe -> run boundary (`WindowMatch`).

Three of the review's six shapes are deliberately NOT converted, with reasons, because
mechanically converting them would cost more than the confusion they can cause:

* **`StructureSegment`** crosses `StageInput.structure`, a Pydantic field in `shared/`, so
  typing it means either changing a cross-layer contract or converting at two edges for a
  shape whose only confusable sibling — `MusicRegion` — is already guarded by `require()`.
* **`TrackRun`** is one `{**run, ...}` away from `Track`: `dedup_tracks` already emits the
  persistence shape, and `n_windows` (the field that had no home) now rides on it as data.
* **`Track`** is the persisted row. The review's own rule is that `list[dict]` stays at the
  persistence edge.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MusicRegion:
    """Music bounded by DJ speech: one or more songs, with no talk inside it.

    Produced by whichever segmenter is selected (`refine_music_regions` + `subtract_talk_islands`,
    or `vad_music_regions`) and consumed only by `segment_music_blocks`. A region is NOT a
    song — that is the distinction this type exists to hold.
    """

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        """For the persistence and scoring edges, which still speak `list[dict]`."""
        return {"start": self.start, "end": self.end, "kind": "music"}


@dataclass(frozen=True)
class TimelineEdges:
    """SPEC-0020 step 2c-1: what bounds a music region's outer tracks under the v2 timeline.

    The segmenter's regions, and the voice onsets of the talk spans the diarizer hears. Named
    because the two travel together through `finalize_transcribe` -> `classify_for_reading` ->
    `timeline_track_edges`, and a bare `(list, list)` tuple was one swap away from a plausible
    wrong answer (/code-review, 2026-10-06).
    """

    regions: tuple[MusicRegion, ...]
    talk_onsets: tuple[float, ...]


@dataclass(frozen=True)
class SongBlock:
    """One song CANDIDATE: a region cut at its energy gaps (ADR-0023).

    Blocks are hard boundaries — probing, tiling and dedup happen per block, so a recognized
    match never smears across a real song boundary. One block is one track candidate, which
    is exactly what a `MusicRegion` is not.
    """

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "kind": "music"}


@dataclass(frozen=True)
class WindowMatch:
    """What Shazam said about ONE probe window.

    This is the shape the `start_sec` vs `start` confusion lives in: a window match and a
    track row both carry a span, spell it differently, and were both `dict`. `dedup_tracks`
    turns a run of these into one track — reading `m["start"]` from a match and writing
    `start_sec` on the result, three lines apart.

    `raw` is Shazam's own response, kept because the finalizer promotes cover art out of it.
    """

    start: float
    end: float
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    isrc: str | None = None
    # Excluded from __eq__/__hash__: `frozen=True` generates a hash over every field, and
    # a dict field makes that hash raise. `MusicRegion` and `SongBlock` in this module ARE
    # hashable, so a `set(matches)` or a match used as a dict key would work in tests
    # (raw=None) and blow up in production on exactly the windows that recognised
    # something. Two matches of the same span and identity are the same match; Shazam's
    # payload is baggage, not identity.
    raw: dict | None = field(default=None, compare=False)

    def as_dict(self) -> dict:
        """The stage persists matches on its row (`StageOutput.data`), which is the DTO edge
        the architecture review says stays `list[dict]`."""
        return {"start": self.start, "end": self.end, "title": self.title,
                "artist": self.artist, "album": self.album, "isrc": self.isrc,
                "raw": self.raw}

    @classmethod
    def from_dict(cls, d: dict) -> "WindowMatch":
        """Coming back across that edge — the finalizer re-derives tracks from stored
        matches when a stage produced none."""
        return cls(
            start=float(d.get("start") or 0.0), end=float(d.get("end") or 0.0),
            title=d.get("title"), artist=d.get("artist"), album=d.get("album"),
            isrc=d.get("isrc"), raw=d.get("raw"),
        )


def require(kind: type, items, where: str):
    """Fail loudly when a pass is handed the wrong shape.

    Both shapes are `(start, end)` floats, so a mix-up runs happily and produces a plausible
    wrong answer — the failure mode this project keeps paying for. Cheap: one `type()` per
    element, on lists of tens.
    """
    for x in items or ():
        if type(x) is not kind:
            got = type(x).__name__
            raise TypeError(
                f"{where}: expected {kind.__name__}, got {got}"
                + (f" — {x}" if got in ("dict", "tuple", "list") else "")
            )
    return items


def chunked_music_row(music_data, merged_metrics) -> tuple[dict, dict]:
    """`(data, metrics)` for the MUSIC_RECOGNITION row on the CHUNKED path.

    Pure, and separated on purpose — the row it builds is what a reader consults to learn how a
    recording was segmented, and for a year it carried neither.

    The chunked path ran the music stage ONCE over the whole file, exactly like the single-pass
    path, and then the runner threw its output away: `data={}` and `metrics={"track_count": n}`.
    So `pipeline_stages.data.segmentation` — the payload architecture review #2 item 3 exists to
    persist — was empty, and every metric describing the segmentation (`engine`, `n_regions`,
    `n_islands`, `segmentation_discriminator`, `n_talk_scored`, `recognition_skipped`) was gone.

    **On the path every real recording takes.** `chunk_engage_s` is 2700 s; the three hand-split
    fixtures this project measures everything on are 2673, 2692 and 2696 s — under it by 4, 8 and
    27 seconds — while the five shows processed on 2026-09-15 run 2837 to 6694 s. Every
    measurement had been made on the only path a real show does not take, and the observability
    built for a best-effort ML pass was invisible precisely where that pass runs.

    `track_count` is kept last so it wins: it is the merged count and is what the progress UI
    and `_finish_transcribe` have always read.
    """
    m = merged_metrics or {}
    return dict(music_data or {}), {**(m.get("music_metrics") or {}),
                                    "track_count": m.get("track_count", 0)}


def segmentation_payload(regions, blocks, islands, *, engine: str) -> dict:
    """The boundaries the music stage FOUND, in the shape the stage row persists.

    Why this exists. Until now the music stage computed regions, blocks and talk islands, put
    their CARDINALITY in `metrics` (`n_regions`, `n_blocks`, `n_islands`) and threw the
    boundaries themselves away. Nothing downstream could read where the songs were, so
    everything that needed a boundary re-derived one — nine passes across three modules, from
    three different evidence sources, at two points in the job (architecture review #2 §1).
    A pass cannot be given ownership of something no one can read.

    `StageOutput.data` is the right home and the contract says so in as many words: "small
    structured output persisted directly on the `pipeline_stages.data` JSONB column (e.g. VAD
    segments…)". `stage_artifacts` is for the BINARY output (`vocals.wav`) and is empty because
    no stage has ever written a file — Demucs keeps its stem in memory.

    This records what the segmenter produced, NOT what later passes do to it: `snap_region_edges`
    and `snap_head_track_start` run in `assemble.py` minutes later and move track spans again.
    Those are the passes a future step can make read this instead of recomputing, and the
    difference between the two is the measurement that step needs.
    """
    return {
        "engine": engine,
        "regions": [r.as_dict() for r in require(MusicRegion, regions, "segmentation_payload")],
        "blocks": [b.as_dict() for b in require(SongBlock, blocks, "segmentation_payload")],
        "islands": [
            {"start": float(i["start"]), "end": float(i["end"])} for i in (islands or ())
        ],
    }


# --- how much of a diarization turn list sits inside the music regions -------------------
# Pure, and HERE rather than in `chunked.py` because `finalize` needs it too: a module that
# orchestrates chunk-parallel ASR is not something the finalizer should import to get a
# pure measurement. (SPEC-0010.)


def _covered_s(spans) -> float:
    """Wall-clock seconds covered by `spans`, counting overlap once. Pure."""
    out = 0.0
    end = None
    for a, b in sorted(spans):
        if end is None or a > end:
            out += b - a
            end = b
        elif b > end:
            out += b - end
            end = b
    return out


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


def straddled_region_start(start: float, end: float, regions):
    """The start of the music region that `[start, end)` STRADDLES, or None. Pure.

    This is the signature of the `vad_filter` mis-mapping (SPEC-0011). A word decoded after a
    removed silence is mapped back onto the END of the previous speech region — and a music
    region begins exactly where a talk run ended, so the stranded word lands across that edge.
    Measured on every instance the archive holds, the head begins **0.15-0.36 s BEFORE** its
    region; rows that are genuinely inside a song sit 7.6, 83.8 and 138.7 s past that edge.
    Two populations, no overlap, and no threshold in between to tune.

    Returns the EDGE rather than a yes/no so the caller can also bound how far before it the
    head begins — the same quantity, and the one that turned out to matter (SPEC-0011, the
    owner's «Just You and Me Dancing» on 2026-09-20).
    """
    return next((float(a) for a, _b in regions if float(start) <= float(a) < float(end)), None)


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


def music_turn_stats(turns, music_data, settings) -> dict:
    """How much of the turn list sits INSIDE the segmenter's music regions. Pure. MEASURES ONLY.

    SPEC-0008 originally REMOVED these turns before clustering, so that singing could not choose
    the speaker count. Three rounds of /code-review took that apart and the last one found the
    removal was never scoped to the count at all: `merged_turns` is published as `diar["turns"]`,
    and three other passes read that list.

      * `backextend_speech_starts` exists BECAUSE diarization hears the DJ through a fading
        track — its input is exactly the turns this filter called music. Removing them re-pins
        13 block starts the owner had hand-pulled 1-9 s earlier.
      * `snap_head_track_start` refuses to act with fewer than 2 clusters; on a solo-DJ show the
        sung cluster was the second one, so removing it silently disables NEW-7.
      * `_assign_speakers` returns None for a segment whose turn is gone, and
        `classify_block_type` with `speaker=None` skips the host gate and tags the block
        `sung_lyrics`. `segmentation_min_talk_s = 12.0` drops talk runs under 12 s and the music
        regions are their COMPLEMENT, so a short back-announce is inside a region BY
        CONSTRUCTION — real host speech published as song lyrics, the mirror image of the defect
        the removal was written to fix.

    And the premise did not survive measurement either. On the three shows the owner reported,
    the extra cluster is 4 segments / 2 s (96d9e5d1), a genuine-looking guest carrying some
    singing (b0d9210b) and 2 segments (cdfd5b10) — singing is not what inflates the published
    speaker count on this archive. The real defect there is the opposite one: on 96d9e5d1 two
    hosts collapse into ONE cluster holding 4119 of 4121 s.

    So the removal is withdrawn and the counters stay, because no run has ever recorded them:
    per show, how many turns are music-dominated and what share of the air-time they carry.
    `docs/speech-text-defects-plan.md` G2.

    The threshold is `reading_suppress_frac`, the one `classify_block_type` already uses to call
    a block sung lyrics; no new number is introduced.

    **It reads the SEGMENTER's regions, never the audio** — so every number here inherits
    SPEC-0007's mistakes, which is precisely why they are counted rather than acted on. It is
    gated to the `vad` engine: under `segmentation_engine=structure` the regions come from energy
    plus ASR coverage minus a cue lexicon, and a host talking over a bed routinely falls inside
    one, so the count would not mean what its name says.
    """
    frac = float(settings.reading_suppress_frac)
    regions, region_why = music_regions(music_data)
    # Every reason is DISTINCT. "the segmenter ran and found no music", "the music stage produced
    # no segmentation at all" (the ADR-0031 reuse branch and the best-effort failure path both
    # do) and "a different engine" were collapsing onto one string or onto the empty one — so a
    # stage row could read `n_music_turns: 0` and an operator would conclude the segmenter found
    # no singing on a job where nothing ever looked. (/code-review, 2026-09-16.)
    if not turns:
        why = "no-turns"
    elif region_why:
        why = region_why
    elif frac <= 0:
        # `inside / dur >= 0.0` is true for EVERY turn, overlap or not, so without this branch a
        # threshold of 0 — which means "do not look" — would positively report that the segmenter
        # found the whole show to be singing. That is the false all-clear `not_measured` exists
        # to prevent, arriving through the one input that switches the feature off.
        # (/code-review, 2026-09-16.)
        why = "threshold-disabled"
    else:
        why = ""
    # `frac` travels WITH the counts. It is `reading_suppress_frac`, whose other use is a
    # reading BLOCK against a recognized TRACK SPAN while this is a diarization TURN against a
    # segmenter MUSIC REGION — same number, different units on both sides. Someone retuning the
    # read layer moves these counts silently, so the row records which threshold produced it
    # rather than leaving two jobs' numbers quietly incomparable. (/code-review, 2026-09-16.)
    info = {"n_turns": len(turns), "n_music_turns": 0, "music_turns_s": 0.0,
            "music_turns_frac": 0.0, "total_s": 0.0, "frac": frac, "not_measured": why}
    if why:
        return info

    # BOTH SIDES WALL-CLOCK. sherpa emits overlapping turns when two voices share a window; the
    # first version measured the denominator with `_covered_s` and the numerator as a plain sum
    # of durations, so the ratio could exceed 1.0 — with the comment directly above it explaining
    # why a sum double-counts. (/code-review, 2026-09-16.)
    music_spans: list[tuple[float, float]] = []
    for t in turns:
        a, b = float(t["start"]), float(t["end"])
        if inside_frac(a, b, regions) >= frac:
            info["n_music_turns"] += 1
            music_spans.append((a, b))
    total = _covered_s([(float(t["start"]), float(t["end"])) for t in turns])
    covered = _covered_s(music_spans)
    info["music_turns_s"] = round(covered, 1)
    info["total_s"] = round(total, 1)
    info["music_turns_frac"] = round(covered / total, 3) if total > 0 else 0.0
    return info


# --------------------------------------------------------------------------------------
# The diarization TURN LIST — a shared input with a written contract (defect G6)
# --------------------------------------------------------------------------------------
TURNS_CONTRACT = """\
`diar["turns"]` = [{"start": float, "end": float, "speaker": int}, ...]

Produced by `stages/diarization._diarize` (linear) and `chunked.run_chunked` (merged chunks).
Guarantees every producer must keep, because each consumer below silently breaks without it:

- sorted by `start`
    <- `asr._rows_by_speaker` bisects over the starts; unsorted, a word gets the wrong speaker.
- `end >= start`, both numbers
    <- `asr.voice_cover`, `asr._talky_turns`, `deep_music_ranges`: negative voiced time.
- `speaker` an int, never None
    <- `finalize._assign_speakers`, `asr._talky_turns`, `host.pick_host`: a row whose speaker
       is None is classified `sung_lyrics` and hidden.
- one show, ONE speaker-id space (chunks are re-clustered together)
    <- `asr._talky_turns` (a speaker's share of time in the gaps): a host split across chunk
       ids is half-talky twice.
- over-music turns are KEPT (nothing filters them out)
    <- `talk_spans` straddle / inner rules, v1 `backextend_speech_starts`: the voice over an
       outro becomes invisible.

Changing what a producer emits, or what a consumer assumes, is a change to this table first.
"""


def check_turns(turns) -> list[str]:
    """What in this turn list breaks `TURNS_CONTRACT` (empty = it holds). Pure. Producers
    record the result instead of raising: a contract breach must be seen, and a job must not
    fail for a diarizer quirk the consumers survive."""
    bad: list[str] = []
    prev = float("-inf")
    for i, t in enumerate(turns or []):
        try:
            a, b = float(t["start"]), float(t["end"])
        except (KeyError, TypeError, ValueError):
            bad.append(f"turn {i}: start/end missing or not a number")
            continue
        if b < a:
            bad.append(f"turn {i}: end {b} < start {a}")
        if a < prev:
            bad.append(f"turn {i}: not sorted by start ({a} after {prev})")
        prev = max(prev, a)
        spk = t.get("speaker")
        if spk is None or isinstance(spk, bool) or not isinstance(spk, int):
            bad.append(f"turn {i}: speaker {spk!r} is not an int")
    return bad
