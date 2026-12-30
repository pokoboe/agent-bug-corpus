"""Chunk-parallel transcribe orchestrator (ADR-0014, scale to 1-2 h archives).

Splits a long recording at structure seams and processes chunks with RESOURCE OVERLAP:
  * ASR (GPU)        — serialized by the process-wide GPU single-flight lock
                       (held inside AsrTranscription.run; ADR-0016 §1)
  * diarization+voice (CPU) — bounded-concurrent across cores
  * music (network)  — once over the whole file (already structure-driven + bounded)
running concurrently, so the GPU transcribes chunk i while the CPU diarizes chunk j and
Shazam runs over the network. Wall-time ≈ max(ΣASR, Σdiar, music) instead of the sum.

Then MERGE: offset each chunk's timecodes, concatenate, and reconcile speaker labels
ACROSS chunks by globally clustering the per-chunk speaker centroids (silhouette K-est,
reused from diarization) so chunk-A's "SPEAKER_00" and chunk-B's "SPEAKER_00" unify
correctly. Returns merged asr/diar/music/voice dicts for the existing finalizer — and is
why long files no longer blow up the O(n^3) re-clustering (per-chunk turn counts stay small).

Pure (no DB/Storage); the runner persists. Single-GPU today; the same chunk unit becomes
a sub-job for horizontal scale + per-chunk retry in phase 2 (job fan-out).
"""

import asyncio
import time
from collections import Counter, defaultdict

import numpy as np

from app.core.retry import retry_transient
from app.pipeline.stages.asr import AsrTranscription
from app.pipeline.stages.diarization import Diarization, _estimate_labels, embed_turns
from app.pipeline.stages.music import MusicRecognition
from shared.contracts.pipeline import StageInput
from shared.enums import StageName

_SR = 16000


def _slice(samples, a: float, b: float):
    return samples[int(a * _SR):int(b * _SR)]


async def _persist_chunk(resume, job_id, index: int, kind: str, a: float, b: float, data: dict):
    """Save one chunk result off the event loop, retrying transient Supabase I/O. NEVER fatal:
    chunk-resume is an optimization — if the save ultimately fails, that chunk simply re-runs on
    the next job attempt. This is what stops a lone Kong keep-alive ReadError from sinking an
    otherwise-complete transcribe (the per-chunk saves are the hot-path I/O during the ASR
    phase)."""
    if not resume:
        return
    try:
        await asyncio.to_thread(retry_transient, resume.save, str(job_id), index, kind, a, b, data)
    except Exception:  # noqa: BLE001 — resume is best-effort; never let a save failure fail the job
        pass


def _rtf_metrics(rtfs: list, threshold: float) -> dict:
    """Aggregate per-chunk ASR realtime factors into stage metrics (ADR-0034). Pure.
    `asr_degraded` marks a run where ANY chunk exceeded the healthy-RTF threshold —
    the queryable trace of a GPU-paging/throttled run (healthy ~0.2, degraded ~1.3)."""
    vals = [float(r) for r in rtfs if r is not None]
    if not vals:
        return {}
    return {
        "asr_rtf_mean": round(sum(vals) / len(vals), 3),
        "asr_rtf_max": round(max(vals), 3),
        "asr_degraded": any(v > threshold for v in vals),
    }


def _majority_language(asr_out) -> str | None:
    """The show's language from per-chunk auto-detect, weighted by transcribed CONTENT
    (segment count × detection probability) so a long correctly-detected stretch outvotes a
    short mis-detected one. Used to repair the rare chunk that drifts to the wrong language when
    no language was forced upfront (e.g. a music-heavy intro that Whisper translates to English).
    Pure. None when nothing was transcribed."""
    weights: dict[str, float] = {}
    for d in asr_out:
        if not d or not d.get("language"):
            continue
        w = len(d.get("segments") or []) * float(d.get("language_probability") or 1.0)
        if w > 0:
            weights[d["language"]] = weights.get(d["language"], 0.0) + w
    return max(weights, key=weights.get) if weights else None


async def run_chunked(samples, structure, job_id, recording_id, settings, chunks,
                      resume=None, language=None,
                      reuse_tracks=None) -> tuple[dict, dict, dict, dict, dict]:
    """Returns (asr_data, diar_data, music_data, voice_data, metrics).

    `resume` (optional ChunkResultsRepository): persists each chunk's ASR/diar result as it
    completes and skips chunks already done on a retry, so a re-run resumes from where it
    failed instead of redoing the whole file."""
    asr_stage, diar_stage = AsrTranscription(), Diarization()
    # ASR needs no local guard: AsrTranscription.run holds the global GPU lock.
    cpu = asyncio.Semaphore(max(1, settings.chunk_cpu_concurrency))
    existing = resume.load(str(job_id)) if resume else {}
    resumed = 0

    def _input(stage, a, b, upstream=None, params=None):
        return StageInput(
            job_id=job_id, recording_id=recording_id, stage=stage,
            audio_samples=_slice(samples, a, b), upstream=upstream or {},
            params=params or {},
        )

    asr_out: list = [None] * len(chunks)
    diar_out: list = [None] * len(chunks)
    asr_rtfs: list = []  # per-chunk realtime factors (degradation trace, ADR-0034)

    async def do_asr(i, a, b):
        nonlocal resumed
        if (i, "asr") in existing:  # chunk-resume: already done on a prior run
            asr_out[i] = existing[(i, "asr")]
            resumed += 1
            return
        out = await asr_stage.run(
            _input(StageName.ASR_TRANSCRIPTION, a, b, params={"language": language})
        )
        asr_rtfs.append(out.metrics.get("rtf"))
        for seg in out.data.get("segments", []):  # offset to absolute time
            seg["start"] = round(seg["start"] + a, 3)
            seg["end"] = round(seg["end"] + a, 3)
        asr_out[i] = out.data
        await _persist_chunk(resume, job_id, i, "asr", a, b, out.data)

    async def do_diar(i, a, b):
        nonlocal resumed
        if (i, "diar") in existing:
            diar_out[i] = existing[(i, "diar")]
            resumed += 1
            return
        # bounded CPU concurrency; per-chunk turns (speakers relabeled globally in merge)
        async with cpu:
            d = await diar_stage.run(_input(StageName.DIARIZATION, a, b))
        for t in d.data.get("turns", []):
            t["start"] = round(t["start"] + a, 3)
            t["end"] = round(t["end"] + a, 3)
        diar_out[i] = d.data
        await _persist_chunk(resume, job_id, i, "diar", a, b, d.data)

    music_stage = MusicRecognition()
    timings: dict[str, float] = {}

    async def _timed(name, coro):
        a = time.perf_counter()
        r = await coro
        timings[name] = round(time.perf_counter() - a, 1)
        return r

    t0 = time.perf_counter()
    await asyncio.gather(
        _timed("asr_pipeline_s",
               asyncio.gather(*(do_asr(i, a, b) for i, (a, b) in enumerate(chunks)))),
        _timed("diar_pipeline_s",
               asyncio.gather(*(do_diar(i, a, b) for i, (a, b) in enumerate(chunks)))),
    )
    # Language-consistency repair: when NO language was forced upfront (the one-shot detect
    # failed, e.g. under GPU contention), chunks auto-detect independently and a music-heavy
    # intro can drift — Whisper then *translates* that chunk to English on otherwise-Russian
    # audio. Re-transcribe any chunk whose language disagrees with the content-weighted majority,
    # forcing that majority, so one show = one language (the same guarantee the upfront
    # force gives).
    reconciled = 0
    if language is None:
        majority = _majority_language(asr_out)
        if majority:
            for i, (a, b) in enumerate(chunks):
                d = asr_out[i]
                if not d or not d.get("language") or d["language"] == majority:
                    continue
                out = await asr_stage.run(
                    _input(StageName.ASR_TRANSCRIPTION, a, b, params={"language": majority})
                )
                for seg in out.data.get("segments", []):
                    seg["start"] = round(seg["start"] + a, 3)
                    seg["end"] = round(seg["end"] + a, 3)
                asr_out[i] = out.data
                await _persist_chunk(resume, job_id, i, "asr", a, b, out.data)
                reconciled += 1
    # Music runs AFTER ASR (ADR-0022): it refines music regions from the transcript coverage
    # (a vocal-rock / concert region the structure mislabels as speech has ~no ASR coverage),
    # so it needs the merged segments. Costs the music wall-time; correctness > the overlap.
    asr_segments = sorted(
        (sg for d in asr_out if d for sg in d.get("segments", [])), key=lambda x: x["start"]
    )
    music_input = StageInput(
        job_id=job_id, recording_id=recording_id, stage=StageName.MUSIC_RECOGNITION,
        audio_samples=samples, structure=structure,
        upstream={StageName.ASR_TRANSCRIPTION: {"segments": asr_segments}},
        params={"reuse_tracks": reuse_tracks} if reuse_tracks else {},
    )
    # Music is BEST-EFFORT (P1 / `MusicRecognition.best_effort`): a Shazam/network failure must NOT
    # sink the whole transcribe job — the transcript + diarization still persist. Tolerate it here
    # (the chunked path runs music inside run_chunked, not via the runner's best-effort stage loop).
    music_failed = None
    music_metrics: dict = {}
    try:
        music_res = await _timed("music_s", music_stage.run(music_input))
        music_data = music_res.data
        # The stage's OWN metrics, carried out rather than dropped. Music runs once here over
        # the whole file (not per chunk), so these are the same numbers the single-pass path
        # records — `engine`, `n_regions`, `n_islands`, `segmentation_discriminator`,
        # `n_talk_scored`, `recognition_skipped`. The runner used to replace all of them with
        # `{"track_count": n}`, and `data` with `{}`, so for any recording over
        # `chunk_engage_s` (45 min) the stage row said nothing about how it was segmented and
        # `pipeline_stages.data.segmentation` was empty. Every real show in this archive is
        # over that threshold; the three hand-split fixtures are 4, 8 and 27 seconds UNDER it.
        music_metrics = dict(music_res.metrics or {})
    except Exception as exc:  # noqa: BLE001 — enhancement; never fatal
        music_failed = f"{type(exc).__name__}: {exc}"
        music_data = {"matches": [], "tracks": [], "engine": "shazam"}
        timings.setdefault("music_s", round(time.perf_counter() - t0, 1))
        print(f"music_recognition failed (best-effort, tolerated): {music_failed}")
    wall_s = round(time.perf_counter() - t0, 3)

    t_merge = time.perf_counter()
    merged = await asyncio.to_thread(_merge, asr_out, diar_out, music_data, samples, settings)
    merged[4]["music_metrics"] = music_metrics
    merged[4]["chunk_count"] = len(chunks)
    merged[4]["resumed_parts"] = resumed
    merged[4]["music_failed"] = music_failed
    merged[4]["language_reconciled"] = reconciled
    merged[4]["chunk_wall_s"] = wall_s
    merged[4]["merge_s"] = round(time.perf_counter() - t_merge, 1)
    merged[4].update(timings)  # asr_pipeline_s / diar_pipeline_s / music_s (overlap profile)
    merged[4].update(_rtf_metrics(asr_rtfs, settings.asr_degraded_rtf))
    return merged


def speech_turn_indices(turns, music_data, settings) -> tuple[list[int], dict]:
    """Which turns may choose the SPEAKER COUNT — SPEC-0008. Pure.

    A turn at least `reading_suppress_frac` inside a music REGION is singing, and singing is not
    a person. On 96d9e5d1 about 17 % of turns are, and removing them takes the margin between
    the winning K and the runner-up from **0.012 to 0.093** — the count had been decided on
    noise. The fraction is the one `classify_block_type` already uses to call a block sung
    lyrics; no new number is introduced.

    **It reads the SEGMENTER's regions, never the audio.** That is the whole safety argument and
    also the whole inherited risk, and the owner stated it better than the first draft of the
    spec did: `vad_music_regions` builds regions as the COMPLEMENT of the talk runs that survived
    SPEC-0006's discriminator, so a DJ talking over a bed is already outside a region and is
    never filtered. But if the segmenter MISSES such a break and swallows it into a region, this
    silently removes a real host from the count. SPEC-0008 does not solve speech-vs-music; it
    inherits SPEC-0007's answer, including its mistakes. Hence the counters in the returned info
    — a loss that cannot be seen is the one that goes unnoticed for a month.

    Two refusals. Fewer than two survivors, or more than `speaker_music_filter_max_frac` of the
    air-time removed, abandons the filter entirely: a show that is nearly all music (John Peel
    has 160 s of speech in 48 minutes) must not collapse to one speaker because nothing was left
    to separate.
    """
    seg = (music_data or {}).get("segmentation") or {}
    # ENGINE-GATED. The docstring's safety argument — "a DJ over a bed is outside a region by
    # construction" — is a property of `vad_music_regions`, which builds regions as the
    # COMPLEMENT of the talk runs that survived the discriminator. Under `segmentation_engine=
    # structure` the regions come from energy plus ASR coverage minus a cue lexicon, and a host
    # talking over a bed routinely falls INSIDE one; filtering there would remove real hosts
    # from the count while the docstring asserted it could not. (/code-review, 2026-09-16.)
    regions = [
        (float(r["start"]), float(r["end"]))
        for r in (seg.get("regions") or [])
        if (r.get("kind") or "music") == "music"
    ] if seg.get("engine") == "vad" else []
    total = sum(float(t["end"]) - float(t["start"]) for t in turns)
    info = {"n_turns": len(turns), "n_music_turns": 0, "music_turns_s": 0.0,
            "filter_applied": False,
            "filter_skipped": "" if regions else (
                "engine-not-vad" if seg.get("engine") not in (None, "vad")
                else "no-music-regions")}
    if not regions or settings.reading_suppress_frac <= 0:
        return list(range(len(turns))), info

    keep: list[int] = []
    dropped_s = 0.0
    for i, t in enumerate(turns):
        a, b = float(t["start"]), float(t["end"])
        dur = max(b - a, 1e-9)
        inside = sum(max(0.0, min(b, y) - max(a, x)) for x, y in regions)
        if inside / dur >= settings.reading_suppress_frac:
            info["n_music_turns"] += 1
            dropped_s += b - a
        else:
            keep.append(i)
    info["music_turns_s"] = round(dropped_s, 1)

    # THREE, not two. `_estimate_labels` returns `[0]*n, k=1` for `n <= 2`
    # (`diarization.py:179`), so exactly two survivors force the single-speaker collapse this
    # hatch exists to prevent — and would record `filter_applied: True, k: 1` as if a decision
    # had been made. (/code-review, 2026-09-16.)
    if len(keep) < 3:
        info["filter_skipped"] = "fewer-than-three-speech-turns"
        return list(range(len(turns))), info
    if total > 0 and dropped_s / total > settings.speaker_music_filter_max_frac:
        info["filter_skipped"] = "most-of-the-air-time-is-music"
        return list(range(len(turns))), info
    info["filter_applied"] = True
    return keep, info


def label_non_speech(turns, keep, labels) -> list[int]:
    """Kept turns get their cluster; filtered ones get ONE label of their own. Pure.

    The filtered turns must still carry a label — `_assign_speakers` scans the whole turn list
    by time overlap, and a hole in it would hand their span to whichever speaker reaches across.
    The first version gave them their NEAREST KEPT NEIGHBOUR's label, which was wrong in a way
    that reintroduced the defect this project exists to fix (found by /code-review, 2026-09-16):

      * the nearest kept turn is almost always the DJ's announcement either side of the song, so
        sung turns were stamped with the HOST's label;
      * `reading.classify_block_type` returns `host_speech` UNCONDITIONALLY for a block whose
        speaker is the host — the check sits BEFORE the `inside/dur >= frac` test and cannot be
        reached past it. So the song's lyrics published as the host speaking. That is defect C2,
        recreated by its own fix;
      * and `_merge` builds one voice centroid per label from every turn, so those sung
        embeddings were averaged into the host's published voiceprint — which then feeds
        `match_speaker_hosts` and `merge_similar_speakers(host_merge_sim=0.85)`, where a
        centroid pulled toward a backing vocal can cross the threshold and merge two real hosts.

    One dedicated label fixes all three: the block is not the host, so the frac test runs and
    tags it `sung_lyrics`; the centroid is built from sung turns only; and it cannot become the
    host, because `pick_host` scores air-time OUTSIDE the track spans and this label is inside
    them by construction.
    """
    if len(keep) == len(turns):
        return [int(x) for x in labels]
    by_idx = {i: int(lb) for i, lb in zip(keep, labels)}
    spare = (max(by_idx.values()) + 1) if by_idx else 0
    return [by_idx.get(i, spare) for i in range(len(turns))]


def _merge(asr_out, diar_out, music_data, samples, settings):
    # --- ASR: concat offset segments ---
    segments = [s for d in asr_out if d for s in d.get("segments", [])]
    segments.sort(key=lambda s: s["start"])
    langs = [d.get("language") for d in asr_out if d and d.get("language")]
    asr_data = {
        "language": Counter(langs).most_common(1)[0][0] if langs else "und",
        "duration": round(len(samples) / _SR, 3),
        "segments": segments,
    }

    # --- Speakers: GLOBAL labeling (identical to the single-file path). Gather every
    # turn from all chunks (timecodes already absolute), re-embed against the full file,
    # and cluster ONCE by silhouette — so one host across chunks unifies to one label
    # instead of fragmenting (clustering pre-aggregated chunk centroids loses the global
    # view). ---
    merged_turns = [t for dd in diar_out if dd for t in dd.get("turns", [])]
    merged_turns.sort(key=lambda t: t["start"])
    voice_embeddings: list[dict] = []
    spk_info: dict = {}
    if merged_turns:
        embs = embed_turns(merged_turns, samples)
        keep, spk_info = speech_turn_indices(merged_turns, music_data, settings)
        labels, _info = _estimate_labels(
            [embs[i] for i in keep], settings.diarization_max_speakers,
            settings.diarization_min_silhouette
        )
        labels = label_non_speech(merged_turns, keep, labels)
        spk_info.update({"k": _info.get("k"), "silhouette": _info.get("silhouette")})
        for t, lb in zip(merged_turns, labels):
            t["speaker"] = int(lb)
        by_global: dict[int, list] = defaultdict(list)
        for emb, lb in zip(embs, labels):
            by_global[int(lb)].append(emb)
        for g, vs in sorted(by_global.items()):
            mean = np.mean(vs, axis=0)
            mn = np.linalg.norm(mean)
            mean = mean / mn if mn else mean
            voice_embeddings.append({
                "speaker": g,
                "vector": [round(float(x), 6) for x in mean],
                "dim": int(mean.shape[0]),
            })
    diar_data = {"turns": merged_turns,
                 "speaker_count": len({t["speaker"] for t in merged_turns}),
                 "speaker_clustering": spk_info}
    voice_data = {"embeddings": voice_embeddings,
                  "dim": voice_embeddings[0]["dim"] if voice_embeddings else 0}

    metrics = {
        "segment_count": len(segments),
        "speaker_count": diar_data["speaker_count"],
        "speaker_clustering": spk_info,
        "track_count": len(music_data.get("tracks") or []),
    }
    return asr_data, diar_data, music_data, voice_data, metrics
