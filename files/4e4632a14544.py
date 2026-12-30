"""Music-recognition stage (P6) — real tracklist via shazamio (Shazam).

Replaces the P3–P5 `MusicRecognitionStub`. Recognizes the music in a recording using
**shazamio** — an unofficial, free, no-API-key wrapper around Shazam (see ADR-0012).
The audio is chunked into fixed windows; each is recognized via Shazam and the
finalizer dedups consecutive identical matches into timecoded `tracks`.

**Best-effort + failure-isolated:** any Shazam / network / rate-limit error is
swallowed (that window simply yields no match) so a flaky unofficial API can never
fail the whole transcribe job. Pure — no DB/Storage; the external Shazam HTTP call is
the stage's computation (the runner downloaded the audio; the finalizer persists).
"""

import asyncio
import io
import time
import wave

import numpy as np

from app.core.config import get_settings
from app.core.ratelimit import shazam_bucket
from app.pipeline.base import Stage
from app.pipeline.host import pick_host
from app.pipeline.structure import (
    detect_talk_islands,
    panns_status,
    refine_music_regions,
    subtract_talk_islands,
    vad_segmentation,
)
from app.pipeline.tracks import (
    assign_boundary_confidence,
    build_tracks,
    contested_blocks,
    next_segue_probe,
    same_song,
    segment_music_blocks,
    segue_gaps,
    settle_block,
)
from app.pipeline.types import MusicRegion, SongBlock, WindowMatch, segmentation_payload
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

_SAMPLE_RATE = 16000

# Cached Shazam client — reuses its aiohttp session across jobs (single arq loop).
_shazam = None


def _get_shazam():
    global _shazam
    if _shazam is None:
        from shazamio import Shazam  # imported lazily (pulls aiohttp + rust core)

        _shazam = Shazam()
    return _shazam


def _audio_segment(wav: bytes):
    """A pydub AudioSegment built straight from our own 16-bit PCM — no decoder, no subprocess.

    `_to_wav_bytes` wrote this buffer, so its parameters are known and `wave` (stdlib) reads the
    frames back without touching ffmpeg.
    """
    from pydub import AudioSegment

    with wave.open(io.BytesIO(wav), "rb") as r:
        frames = r.readframes(r.getnframes())
        return AudioSegment(
            data=frames,
            sample_width=r.getsampwidth(),
            frame_rate=r.getframerate(),
            channels=r.getnchannels(),
        )


async def recognize_window(shazam, wav: bytes, engine: str = "python") -> dict:
    """One Shazam lookup for a WAV window, via the chosen SIGNATURE generator.

    shazamio ships two independent implementations of Shazam's fingerprint: the modern Rust
    core (`recognize`) and a legacy pure-Python one (`recognize_song`). They are not
    equivalent on broadcast audio. Measured on REC-0f9d2aa6 — a show the owner had already
    matched 11/13 by hand, playing this same 32 kbps file through laptop speakers into a phone:

        rust    0 of 39 production windows matched
        python  Towa Tei, El Tangao, Moloko and Earthlings? matched immediately

    The python path also misses exactly the track the owner's phone missed (#11 Ladytron),
    which is about as good a corroboration as this gets. Every audio-side explanation was
    eliminated by experiment BEFORE looking at the client (format degraded to the broadcast's
    real 11.025 kHz + 32 kbps still matches controls; level, speed +-6%, channel selection,
    window length 5-120 s, `segment_duration_seconds` 5-30, bypassing our own decoder, and
    simulating the speaker/room/microphone path all changed nothing).

    `recognize_song` is deprecated upstream, so shazamio is pinned and this is the one call
    site; if it is ever removed, `music_signature_engine=rust` is the fallback and the
    tracklist quality drops back to what it was.
    """
    if (engine or "python").lower() == "rust":
        return await shazam.recognize(wav)
    # Hand `recognize_song` a ready AudioSegment, never the WAV bytes. Given bytes it calls
    # `pydub.AudioSegment.from_file(BytesIO(...))` with no format, which cannot recognise a
    # headerless buffer and falls through to an ffprobe + ffmpeg SUBPROCESS PER WINDOW. This
    # archive decodes with PyAV precisely so no ffmpeg is required (ROADMAP), and the music
    # stage is `best_effort`, so on a worker without ffmpeg every window would raise, be
    # swallowed, and the recording would land with ZERO tracks and no error — the exact silent
    # failure this whole investigation was about. Building the segment from the PCM we already
    # have skips the probe entirely and is measurably the same answer (Moloko, verified).
    seg = _audio_segment(wav)
    return await shazam.recognize_song(seg)


def reuse_tracks_from_db(rows) -> list[dict]:
    """Reshape persisted `tracks` rows into the music-stage track shape (ADR-0031 cache-on-rerun),
    so a re-transcribe reuses them instead of re-calling Shazam. Pure."""
    return [
        {
            "start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"]),
            "title": r.get("title"), "artist": r.get("artist"), "album": r.get("album"),
            "isrc": r.get("isrc"), "raw": r.get("provider_payload"),
            "boundary_confidence": r.get("boundary_confidence"),
        }
        for r in (rows or [])
    ]


def recognition_degraded(metrics: dict | None) -> bool:
    """Did a music stage row's recognition lose Shazam calls to errors (SPEC-0032)? Pure.

    Reads the three error counters a recognizing run writes; rows from before 2026-11-18 have
    only `n_errors`, which is still the main sweep's and still enough to say so."""
    m = metrics or {}

    def failed(v) -> bool:
        try:
            return float(v or 0) > 0
        except (TypeError, ValueError):  # a counter that is not a number: assume the worst
            return True

    return any(failed(m.get(k)) for k in ("n_errors", "contested_errors", "segue_errors"))


def last_recognition_degraded(metric_rows: list[dict | None]) -> bool:
    """Was the newest music stage row that actually RECOGNIZED degraded? Pure.

    `metric_rows` newest first. A row without `n_calls` did not call Shazam — the ADR-0031 reuse
    branch (`reused_tracks`), music disabled, a decode error — so it says nothing about the
    tracks it passed on, and the row before it is the one that made them."""
    for m in metric_rows:
        if m and "n_calls" in m:
            return recognition_degraded(m)
    return False


def _recognize_backoff_s(attempt: int, base: float, cap: float) -> float:
    """Exponential backoff before re-trying a Shazam recognize (ADR-0031): base·2^attempt, capped.
    Connection aborts (WinError 10053) are how Shazam's throttle manifests; spacing the retry
    lets a transient throttle clear instead of burning all attempts in a second. Pure."""
    return float(min(base * (2 ** max(0, attempt)), cap))


def _to_wav_bytes(samples, sr: int = _SAMPLE_RATE) -> bytes:
    """16-bit PCM mono WAV bytes from a float32 [-1, 1] sample array."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def _parse_match(out: dict, start: float, end: float) -> WindowMatch | None:
    """A Shazam response -> a track match dict, or None if nothing was recognized."""
    track = (out or {}).get("track")
    if not track:
        return None
    album = None
    for section in track.get("sections", []) or []:
        for md in section.get("metadata", []) or []:
            if md.get("title") == "Album":
                album = md.get("text")
                break
    return WindowMatch(
        start=round(start, 3),
        end=round(end, 3),
        title=track.get("title"),
        artist=track.get("subtitle"),
        album=album,
        isrc=track.get("isrc"),
        raw=track,
    )


def _host_turns(upstream) -> list[dict]:
    """Diarization turns of the HOST (ADR-0025 L0 acoustic anchor). The host is picked by
    STRUCTURAL score (recurrence + temporal span, not raw air-time — `pipeline.host.pick_host`),
    so a long song's vocal can't masquerade as the host. Returns `[{start,end}]` (empty when no
    diarization is upstream — the cue lexicon then carries detection alone)."""
    turns = ((upstream or {}).get(StageName.DIARIZATION) or {}).get("turns") or []
    if not turns:
        return []
    host = pick_host(turns).speaker
    return [
        {"start": float(t["start"]), "end": float(t["end"])}
        for t in turns if t["speaker"] == host
    ]


def _window_starts(samples, s, blocks: list[SongBlock] | None) -> list[int]:
    """Recognition-window start positions (in samples).

    Block-driven (ADR-0014/0023): place windows INSIDE each song block (every
    `music_block_stride_s`, skipping the intro talk-over) so the whole sample budget lands on
    music — far better tracklist coverage. Falls back to a blind adaptive stride across the
    whole file when there are no blocks.

    The parameter was called `structure`; it has always received `segment_music_blocks`
    output, never a structure map.
    """
    sr = _SAMPLE_RATE
    sample_len = max(1, int(s.music_window_seconds * sr))
    total = len(samples)

    music = [b for b in (blocks or []) if b.duration >= s.music_min_block_s]
    if music:
        stride = max(1.0, s.music_block_stride_s)
        skip = s.music_block_intro_skip_s

        def block_starts(seg: SongBlock) -> list[int]:
            out: list[int] = []
            t = seg.start + skip
            first = True
            while t < seg.end - 3 or (first and seg.duration >= 3):
                begin = int(min(t, max(seg.start, seg.end - sample_len / sr)) * sr)
                out.append(max(0, min(begin, total - 1)))
                t += stride
                first = False
                if t >= seg.end:
                    break
            # A block that can hold two non-overlapping windows must get two (defect F1).
            # At stride 60 s a 48-second block was probed exactly ONCE, and that single probe
            # named *Kohei Tanaka — Tatakainokizuato* — a Japanese game-soundtrack composer —
            # inside El Tangao on a 2000 broadcast, which then became a 48-second track row and
            # put `kohei-tanaka` in the artist canon as `active`. Measured afterwards: NINE
            # probes spread over that song all return El Tangao, and both probes of that very
            # block do too. One window is not evidence; the second one is nearly free and it is
            # what lets `dedup_tracks`' outlier smoothing and the region vote see a majority.
            # The first probe sits at `start + intro_skip`, so two NON-OVERLAPPING
            # windows need 2*window + skip, not 2*window. At the old bar a 40 s block
            # produced probes at +8 s and +20 s sharing 40% of their audio — weak
            # corroboration exactly where this fix is aimed.
            if len(out) < 2 and seg.duration >= 2 * sample_len / sr + skip:
                tail = int(max(seg.start, seg.end - sample_len / sr) * sr)
                tail = max(0, min(tail, total - 1))
                if not out or tail != out[-1]:
                    out.append(tail)
            return sorted(set(out))

        per_block = [(seg, bs) for seg in music if (bs := block_starts(seg))]
        flat = [b for _, bs in per_block for b in bs]
        budget = s.music_max_windows
        if len(flat) <= budget:
            return sorted(set(flat))
        # Over budget: GUARANTEE one probe (the block's middle) per song-block before any
        # extra strides, prioritising the LONGEST blocks (ADR-0024). Talk-island splitting
        # makes many tighter regions; plain even-subsampling would starve some of their only
        # probe and lose a recognisable song — guaranteeing the middle probe prevents that.
        def _dur(i):
            return per_block[i][0].duration

        order = sorted(range(len(per_block)), key=_dur, reverse=True)
        chosen: set[int] = {per_block[i][1][len(per_block[i][1]) // 2] for i in order[:budget]}
        rest = [b for _, bs in per_block for b in bs if b not in chosen]
        remaining = budget - len(chosen)
        if remaining > 0 and rest:
            stepf = len(rest) / remaining
            chosen.update(rest[int(i * stepf)] for i in range(remaining))
        return sorted(chosen)

    # Fallback: blind adaptive stride across the whole file.
    stride = max(sample_len, -(-total // max(1, s.music_max_windows)))
    planned = min(s.music_max_windows, -(-total // stride))
    return [i * stride for i in range(planned)]


class MusicRecognition(Stage):
    name = StageName.MUSIC_RECOGNITION
    requires_gpu = False
    # Enhancement, not core: a Shazam/network failure must never lose the transcript (P1/ADR-0030).
    best_effort = True

    async def run(self, stage_input: StageInput) -> StageOutput:
        s = get_settings()
        # Cache-on-rerun (ADR-0031): the runner supplies `reuse_tracks` when this recording was
        # already recognized — return them WITHOUT touching Shazam (a re-transcribe otherwise
        # re-hammers the IP rate-limit). Pure: the reuse list came from the runner's DB read.
        reuse = (stage_input.params or {}).get("reuse_tracks")
        if reuse:
            return StageOutput(
                data={"matches": [], "tracks": reuse, "engine": "reused"},
                metrics={"reused_tracks": len(reuse)},
            )
        have_audio = stage_input.audio_samples is not None or bool(stage_input.audio_path)
        if not s.music_enabled or not have_audio:
            return StageOutput(
                data={"matches": [], "engine": "shazam"},
                metrics={"enabled": s.music_enabled},
            )
        if stage_input.audio_samples is not None:
            samples = stage_input.audio_samples  # reused from the runner (no re-decode)
            decode_s = 0.0
        else:
            t0 = time.perf_counter()
            try:
                from faster_whisper.audio import decode_audio

                samples = await asyncio.to_thread(
                    decode_audio, stage_input.audio_path, _SAMPLE_RATE
                )
            except Exception:  # noqa: BLE001 — decode failure -> no tracks (best-effort)
                return StageOutput(
                    data={"matches": [], "engine": "shazam"},
                    metrics={"decode_error": True},
                )
            decode_s = round(time.perf_counter() - t0, 3)

        # ADR-0022: refine music regions with ASR coverage (catches vocal rock / live
        # concerts the spectral discriminator mislabels as speech). DJ speech bounds the
        # regions, so music before/after talk are already different songs.
        asr_segments = (
            (stage_input.upstream or {}).get(StageName.ASR_TRANSCRIPTION) or {}
        ).get("segments") or []
        # Read the engine ONCE. It selects three separate branches below and a stale repeat of
        # the expression is how they could ever disagree about which engine ran.
        _engine = (s.segmentation_engine or "structure").lower()
        # Bound on BOTH branches: `metrics` is built unconditionally and reads it, and the
        # version that set it only inside the `vad` branch is what made that branch raise.
        # Three distinct values on purpose: "n/a" = the structure chain ran and the concept
        # does not apply; "margin-0" = the vad branch ran with the discriminator disabled;
        # anything else is `panns_status()`. Collapsing the first two into "off" would leave
        # someone auditing a bad split unable to tell "look at detect_talk_islands" from
        # "the margin got reverted".
        _seg_discriminator = "n/a"
        _talk_runs: list[dict] = []
        if _engine == "vad":
            # Breaks the dependency cycle: this branch reads AUDIO ONLY. The `structure`
            # branch below consults the ASR transcript, while `plan_chunks` decides what ASR
            # sees from the structure map — a loop, and the reason an ASR-only change moved
            # DJ-break recall by two (architecture review §6).
            # OFF the event loop. Silero is ONNX on CPU and takes ~9 s per 45 min, and the
            # heavy stages run CONCURRENTLY inside `run_chunked` — blocking here starves the
            # in-flight Shazam sockets of every other chunk. First VAD run in this stage did
            # exactly that: 42 windows, 42 errors, 0 calls, 126 retries, 891 s spent.
            regions, _talk_runs = await asyncio.to_thread(
                vad_segmentation, samples, _SAMPLE_RATE,
                s.segmentation_merge_gap_s, s.music_min_block_s, s.segmentation_min_talk_s,
                s.segmentation_max_talk_pulse, s.segmentation_min_talk_zcr_var,
                s.segmentation_talk_music_margin, s)
            # Record WHICH discriminator actually ran, as a fact about THIS job. Without it a
            # stage row cannot tell "the model judged every run and dropped none" from "the
            # weights were never fetched on this worker", and the second is the likely state
            # anywhere the model was not provisioned.
            #
            # TWO fields, because this is two facts and one string cannot carry both.
            # `panns_status()` is PROCESS-global and sticky — `tried` flips True on the first
            # run any job scores and never resets — so it answers "is this worker provisioned",
            # never "did the model judge THIS job". A first attempt translated `not-loaded` to
            # `nothing-to-judge`, which swapped a false alarm for a false ALL-CLEAR on the
            # machine that actually lacks the weights; a second took a DELTA over a global
            # counter, which spans an `await` with `worker_max_jobs = 4` and so counted a
            # neighbouring job's runs. `n_talk_scored` is now counted from THIS call's own
            # returned runs, and the status is reported unmodified beside it.
            _seg_discriminator = ("margin-0" if s.segmentation_talk_music_margin <= 0
                                  else panns_status())
        else:
            regions = refine_music_regions(stage_input.structure, asr_segments, s)
        if not regions and _engine != "vad" and stage_input.structure is None:
            # No structure map (eval harness / direct tests): treat the file as one region.
            # NOT for the `vad` engine, where an empty list is a VERDICT rather than a
            # missing input: SPEC-0007 counter-example 4 is a show with no music at all, and
            # `_analyze_structure` is best-effort (runner.py: "structure is advisory; never
            # fail the job"), so one librosa exception on a talk-only broadcast would have
            # relabelled the WHOLE recording as a single music region — every host segment
            # inside a track span, re-tagged `sung_lyrics`, and a Shazam sweep over pure
            # speech. The guard has to ask which branch produced `regions`, not whether a
            # structure map happens to exist.
            regions = [MusicRegion(0.0, round(len(samples) / _SAMPLE_RATE, 2))]

        # ADR-0024/0025 L0: DJ talk is a hard boundary the energy split misses on FM rips.
        # Detect it from the ASR text (cue lexicon) fused with the diarization HOST anchor
        # (the dominant speaker), then subtract it from the regions — splitting [song A][DJ
        # break][song B] and trimming intro/outro talk off the edges.
        if _engine == "vad":
            # EMPTY, and that is a decision with a measurement behind it rather than an
            # oversight. `subtract_talk_islands` has nothing to do here — VAD already excluded
            # the talk. The other consumer, `assign_boundary_confidence`, adds +0.6 where an
            # island ends on a track start, which stops `fusion._should_merge` rejoining two
            # SAME-TITLE tracks across a DJ break (defect F6).
            #
            # Feeding it the surviving talk runs was tried across three review rounds and
            # withdrawn. It cost a per-run vetting gate (because +0.6 is a boundary the read
            # layer can NEVER repair, and raw VAD is 69.5 % precise on N176, so claiming it on
            # an unvetted run publishes one song as two tracks forever), and every round found
            # a new defect in that gate rather than in the thing it guarded. What it buys was
            # then measured: **zero** same-title adjacent track pairs exist in the archive, so
            # it defends against nothing that occurs. F6 stays open and belongs in the read
            # layer, where the fix does not depend on the segmenter guessing right.
            islands = []
        else:
            host_turns = _host_turns(stage_input.upstream)
            islands = detect_talk_islands(asr_segments, s, host_turns)
            regions = subtract_talk_islands(regions, islands, s.music_min_block_s)

        # ADR-0023 event-driven sampling: split each region into per-song blocks at energy
        # gaps (HARD boundaries — speech + silence), probe each block at a stride (dense
        # enough to catch every Shazam-able song, even where the energy split under-cut a
        # crossfaded mix), tile/dedup PER BLOCK so a match never smears across a real
        # boundary, then merge same-title splits. No cross-block collapse -> distinct
        # unmatched songs stay distinct (a gapless concert is one block -> one track).
        blocks = segment_music_blocks(regions, samples, _SAMPLE_RATE, s)
        # `_window_starts` falls back to a BLIND stride across the whole file when it is given
        # no blocks, which is right when blocks are missing and wrong when they are absent on
        # purpose: a talk-only broadcast otherwise gets `music_max_windows` Shazam probes over
        # pure speech, and any spurious match reaches `build_tracks(matches, [], ...)`, which
        # with no blocks returns coarse window-granular rows that become track spans and can
        # tag a non-host voice `sung_lyrics`.
        #
        # Keyed on BLOCKS, not regions. A first attempt tested `not regions` and missed the
        # case that actually triggers the fallback — `segment_music_blocks` drops every piece
        # shorter than `music_min_block_s`, so a non-empty region list can still yield zero
        # blocks. It is also RECORDED: `best_effort = True` means an empty tracklist finishes
        # the job green, and a recording that silently got no recognition at all must be
        # visible in the stage row rather than inferred from `n_tracks == 0`.
        _skip_recognition = _engine == "vad" and not blocks
        starts = [] if _skip_recognition else _window_starts(samples, s, blocks)
        matches, stats = await self._recognize(samples, s, starts)
        # SPEC-0020 step 2c-2 (v2 only): a block whose windows named different records is
        # probed again, densely, and one artist holding a clear majority becomes the block's
        # identity — the phantom first windows (F4) go. No majority (a montage) changes nothing.
        settle = {"n_contested": 0, "n_settled": 0, "n_dense_calls": 0, "n_errors": 0}
        timeline = (stage_input.params or {}).get("pipeline_timeline") or s.pipeline_timeline
        if timeline == "v2" and blocks:
            matches, settle = await self._settle_contested(samples, s, blocks, matches)
        # SPEC-0030 C: two songs sharing a block are cut where Shazam stops hearing one and
        # starts hearing the other, not at the midpoint of windows 60+ s apart. The probes it
        # adds are ordinary matches, so the tiling below reads them like any other window.
        segue = {"n_segues": 0, "n_calls": 0, "n_errors": 0}
        if blocks:
            matches, segue = await self._refine_segues(samples, s, blocks, matches)
        # ADR-0025 L1: persist RAW per-block tracks (no destructive cross-region same-title
        # merge — that is now a confidence-aware READ-layer decision). L3: score each track's
        # start boundary so the read merge can rejoin a quiet-passage split but keep a
        # talk-break split.
        tracks = assign_boundary_confidence(
            build_tracks(matches, blocks, samples, _SAMPLE_RATE, s), islands, s
        )

        audio_s = round(len(samples) / _SAMPLE_RATE, 3)
        metrics = {
            "audio_s": audio_s,
            "decode_s": decode_s,
            "recognize_s": stats["recognize_s"],
            "n_islands": len(islands),
            # Counted from THIS call's own returned runs, so `segmentation_discriminator`
            # (a provisioning fact) can be read beside a per-job one.
            # EVERY VAD hit. This changed meaning on 2026-09-16 — it used to count the runs that
            # reached the discriminator, i.e. after `segmentation_min_talk_s = 12.0` had already
            # thinned them — so rows written before and after that date are NOT comparable and
            # `n_talk_kept` is what the old number was closest to. (/code-review, 2026-09-16.)
            "n_talk_runs": len(_talk_runs),
            "n_talk_kept": sum(1 for r in _talk_runs if r.get("kept", True)),
            "n_talk_scored": sum(1 for r in _talk_runs if r["scored"]),
            # EVERY drop reason, counted by name — `n_talk_drop_short` / `_pulse` / `_zcr` /
            # `_music`. Hand-picking two of the four left runs dropped by `pulse` or `zcr`
            # counted nowhere: absent from `n_talk_kept`, absent from both named counters, and
            # the row read `runs 12, kept 8, dropped 0` with three runs unaccounted for. The sum
            # of these plus `n_talk_kept` is `n_talk_runs`, by construction rather than by
            # remembering to add a field. (/code-review, 2026-09-16.)
            **{f"n_talk_drop_{why}": sum(1 for r in _talk_runs if r.get("drop") == why)
               for why in ("short", "pulse", "zcr", "music")},
            "recognition_skipped": _skip_recognition,
            # SPEC-0020 2c-2: contested blocks found, settled by a dense majority, extra calls.
            **{f"contested_{k[2:]}": v for k, v in settle.items()},
            # SPEC-0030 C: segue gaps found and the bisection calls spent on them.
            "segue_gaps": segue["n_segues"],
            "segue_calls": segue["n_calls"],
            "segue_errors": segue["n_errors"],
            # SPEC-0032: ANY probe of the three passes that raised after its retries. The job
            # still finishes (best-effort), but its tracks are not what a working network gives,
            # and `runner._reuse_music_tracks` reads this to recognize fresh next time instead
            # of freezing the outage in (ADR-0031).
            "recognition_degraded": recognition_degraded(
                {"n_errors": stats["n_errors"], "contested_errors": settle["n_errors"],
                 "segue_errors": segue["n_errors"]}),
            # WHICH discriminator ran, not whether the feature is configured: "ready" vs
            # "missing-weights" is the difference between "the model judged every run and
            # dropped none" and "the weights were never fetched on this worker", and the
            # second is the likely state anywhere the model was not provisioned. It was
            # written into `metrics` fifty lines before `metrics` existed, so the `vad`
            # branch raised UnboundLocalError on EVERY job — invisible until SPEC-0007
            # made that branch the default, and caught by `verify_music_resilience_unit`
            # in the same run that flipped it.
            "segmentation_discriminator": _seg_discriminator,
            "n_regions": len(regions),
            "n_blocks": len(blocks),
            "n_windows": stats["n_windows"],
            "n_calls": stats["n_calls"],
            "n_matches": stats["n_matches"],
            "n_errors": stats["n_errors"],
            "last_error": stats.get("last_error"),
            "n_retries": stats["n_retries"],
            "n_tracks": len(tracks),
            "n_unrecognized": sum(1 for t in tracks if not t.get("title")),
            "rtf": round(stats["recognize_s"] / audio_s, 3) if audio_s else None,
            "engine": "shazam",
        }
        return StageOutput(
            # `data` is persisted on the stage row — the DTO edge stays `list[dict]`.
            # `segmentation` is the boundaries this stage FOUND. Until 2026-09-10 only their
            # counts survived (in `metrics`), so nothing downstream could read where the songs
            # were and every pass that needed a boundary re-derived one. The branches above
            # (disabled, no audio, reuse-from-db) return WITHOUT this key on purpose: they ran
            # no segmenter, and "absent" must stay distinguishable from "found nothing".
            data={"matches": [m.as_dict() for m in matches], "tracks": tracks,
                  "engine": "shazam",
                  "segmentation": segmentation_payload(
                      regions, blocks, islands,
                      engine=_engine)},
            metrics=metrics,
        )

    async def _settle_contested(self, samples, s, blocks, matches):
        """Dense re-probe of each contested block; a clear majority replaces its windows.

        Through `_recognize`, so the dense calls take the same global throttle, timeout and
        retries as the production ones. Only contested blocks pay: 0-1 per show on the corpus,
        6-12 calls each. A block's edges are never moved — only its identity is decided.
        """
        sr = _SAMPLE_RATE
        # `n_errors`: probes that raised after their retries. Without it a block whose every
        # dense probe failed (music_only 2026-10-12, DNS down) read `dense_calls 0` — the same
        # row as "nothing to settle" — and kept its phantom silently (SPEC-0032).
        info = {"n_contested": 0, "n_settled": 0, "n_dense_calls": 0, "n_errors": 0}
        step = float(s.music_contested_step_s)
        win = float(s.music_window_seconds)
        out = list(matches)
        for b in contested_blocks(matches, blocks, float(s.music_contested_max_s)):
            info["n_contested"] += 1
            t, starts = b.start, []
            while t + win <= b.end + 1.0:
                starts.append(int(t * sr))
                t += step
            # One slot per probe, in time order, gaps kept: the segue veto reads runs, and a
            # no-match breaks one (/code-review: rebuilding the order from rounded start times
            # would silently turn every probe into a gap if the rounding ever changed).
            dense, st = await self._probe_slots(samples, s, starts)
            info["n_dense_calls"] += st["n_calls"]
            info["n_errors"] += st["n_errors"]
            verdict = settle_block(dense, float(s.music_contested_majority),
                                   int(s.music_contested_min_votes),
                                   int(s.music_contested_veto_run),
                                   float(s.music_contested_min_heard))
            if verdict is None:
                continue
            info["n_settled"] += 1
            out = [m for m in out if not (b.start - 1.0 <= m.start < b.end)] + verdict
        return sorted(out, key=lambda m: m.start), info

    async def _refine_segues(
        self, samples, s, blocks: list[SongBlock], matches: list[WindowMatch]
    ) -> tuple[list[WindowMatch], dict[str, int]]:
        """Bisect each segue gap (`tracks.segue_gaps`) with single Shazam probes.

        Sequential on purpose: each probe's answer decides where the next one goes. A probe
        that names A becomes A's new last window, one that names B becomes B's new first window,
        and both are kept as matches — evidence the tiling then cuts between. No match, or a
        third song, stops that gap where it is: the cut falls at the middle of what is left,
        which is never wider than the midpoint it replaces. Capped per gap and per show.
        Measured with real calls on all 12 corpus shows before this was written (SPEC-0030).
        """
        info = {"n_segues": 0, "n_calls": 0, "n_errors": 0}
        if int(s.music_boundary_max_probes) <= 0:
            return matches, info
        win = float(s.music_window_seconds)
        added: list[WindowMatch] = []
        min_gap = float(s.music_boundary_min_gap_s)
        for gap in segue_gaps(matches, blocks, win, min_gap):
            info["n_segues"] += 1
            a, b = gap.a, gap.b
            for _ in range(int(s.music_boundary_max_probes)):
                t = next_segue_probe(a, b, win, min_gap)
                if t is None or info["n_calls"] >= int(s.music_boundary_max_calls):
                    break
                slots, st = await self._probe_slots(samples, s, [int(t * _SAMPLE_RATE)])
                info["n_calls"] += 1
                info["n_errors"] += st["n_errors"]
                m = slots[0] if slots else None
                if m is not None and same_song(m.title, m.artist, *gap.a_song):
                    a = t
                elif m is not None and same_song(m.title, m.artist, *gap.b_song):
                    b = t
                else:
                    break
                added.append(m)
        return sorted([*matches, *added], key=lambda m: m.start), info

    async def _recognize(self, samples, s, starts) -> tuple[list[WindowMatch], dict]:
        """The matches of the probes at `starts`, time-sorted (unmatched probes dropped)."""
        slots, stat = await self._probe_slots(samples, s, starts)
        return sorted((m for m in slots if m), key=lambda m: m.start), stat

    async def _probe_slots(self, samples, s, starts
                           ) -> tuple[list[WindowMatch | None], dict]:
        """One result per probe, in the order of `starts` (None = no match / no call)."""
        sr = _SAMPLE_RATE
        sample_len = max(1, int(s.music_window_seconds * sr))
        total = len(samples)
        total_sec = total / sr
        shazam = _get_shazam()
        sem = asyncio.Semaphore(max(1, s.music_concurrency))
        stat = {"n_windows": 0, "n_calls": 0, "n_matches": 0, "n_errors": 0,
                "n_retries": 0, "last_error": None}

        async def probe(begin: int):
            chunk = samples[begin : begin + sample_len]
            if len(chunk) < sr * 3:  # too short to recognize reliably (trailing window)
                return None
            stat["n_windows"] += 1
            end_sec = min((begin + sample_len) / sr, total_sec)
            wav = _to_wav_bytes(chunk, sr)
            async with sem:  # serialized by default (music_concurrency=1) — avoids burst throttle
                for attempt in range(max(1, s.music_recognize_max_attempts)):
                    try:
                        # Global cross-job throttle (ADR-0018): every Shazam call in
                        # the process draws one token, so K parallel backfill jobs
                        # can't multiply the request rate.
                        await shazam_bucket().acquire()
                        # Hard per-call timeout: a hung Shazam socket (no error, no
                        # response) otherwise blocks this await FOREVER and wedges the
                        # whole job at the chunked gather (observed live, 2026-06-10).
                        out = await asyncio.wait_for(
                            recognize_window(shazam, wav, s.music_signature_engine),
                            timeout=s.music_recognize_timeout_s,
                        )
                        stat["n_calls"] += 1
                        m = _parse_match(out, begin / sr, end_sec)
                        if m:
                            stat["n_matches"] += 1
                        return m
                    except Exception as exc:  # noqa: BLE001 — incl. connection aborts (10053)
                        # shazamio doesn't retry those; back off exponentially so a transient
                        # throttle clears. RECORD WHAT IT WAS: this except swallowed every
                        # failure silently, and a run where all 42 windows raised reported only
                        # `n_errors: 42` with no clue why — the same "0 tracks and no error"
                        # shape this stage's own `best_effort` flag is meant to survive, not to
                        # hide. One sample is enough to tell a timeout from a broken import.
                        stat["last_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
                        if attempt + 1 < s.music_recognize_max_attempts:
                            stat["n_retries"] += 1
                            await asyncio.sleep(_recognize_backoff_s(
                                attempt, s.music_request_delay, s.music_retry_backoff_cap_s))
                stat["n_errors"] += 1
                return None

        t0 = time.perf_counter()
        results = await asyncio.gather(*(probe(b) for b in starts))
        stat["recognize_s"] = round(time.perf_counter() - t0, 3)  # wall (concurrent)
        return list(results), stat
