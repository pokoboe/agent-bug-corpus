"""ASR transcription stage (P4) — real local Whisper via faster-whisper.

Replaces the P3 stub. Loads a CTranslate2 Whisper model **once** (module-level
cache) and transcribes the runner-provided local audio file, returning segments +
detected language + duration as structured `data`. No DB/storage access — the
runner downloads the audio and the finalizer persists the result (stages stay
pure). Voices (diarization, P5) and music (P6) remain stubs.
"""

import asyncio
import gc
import math
import os
import time

from app.core.config import get_settings
from app.core.gpu import gpu_lock, vram_free_mb, vram_holders, vram_used_mb
from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

# Cached WhisperModel — loading is expensive (weights + VRAM); reuse across jobs.
_model = None


def _register_cuda_dlls() -> None:
    """Windows (>=3.8) won't load DLLs from PATH — register the nvidia-*-cu12
    wheels' bin dirs so CTranslate2 can find cuBLAS / cuDNN / nvrtc."""
    if os.name != "nt":
        return
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc", "nvidia.cuda_runtime"):
        try:
            mod = __import__(pkg, fromlist=["__file__"])
            bin_dir = os.path.join(os.path.dirname(mod.__file__), "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
        except Exception:  # noqa: BLE001 — best-effort; CPU path needs none of this
            pass


def _get_model():
    global _model
    if _model is None:
        _register_cuda_dlls()
        from faster_whisper import WhisperModel  # imported lazily (loads CUDA libs)

        s = get_settings()
        _warn_if_vram_short(s)
        _model = WhisperModel(
            s.whisper_model,
            device=s.whisper_device,
            compute_type=s.whisper_compute_type,
        )
    return _model


def _warn_if_vram_short(s) -> None:
    """Shout BEFORE loading Whisper into a short-headroom GPU (ADR-0034). WDDM lets the
    load succeed by paging weights to system RAM, after which the ENTIRE ASR stage runs
    ~6x slower with no error anywhere (the 2026-06-28 3-hour runs). Warning only — the
    job still runs — but the cause and the holders are now in the log at t=0, not
    discovered after 3 hours."""
    if s.whisper_device != "cuda":
        return
    free = vram_free_mb()
    if free is not None and free < s.whisper_min_free_vram_mb:
        print(
            f"WARNING gpu-degradation-risk: {free} MiB free < "
            f"{s.whisper_min_free_vram_mb} MiB needed for Whisper — weights will spill "
            f"to system RAM and ASR will run ~6x slower. VRAM holders: {vram_holders()}"
        )


def warm_model() -> None:
    """(Re-)load the cached Whisper model (blocking; run via asyncio.to_thread)."""
    _get_model()


def unload_model() -> None:
    """Free the cached Whisper model's VRAM (model-lifecycle, ADR-0016 §1).

    faster-whisper is CTranslate2, NOT torch — `torch.cuda.empty_cache()` frees
    nothing here; VRAM is released only when the model object is destroyed. Caller
    must hold the GPU single-flight lock; the next `_get_model()` reloads.
    """
    global _model
    _model = None
    gc.collect()


def _confidence(avg_logprob: float | None) -> float | None:
    if avg_logprob is None:
        return None
    return round(min(1.0, max(0.0, math.exp(avg_logprob))), 4)


def _words_row(words: list, conf: float | None, nsp: float) -> dict:
    return {
        "start": round(words[0].start, 3),
        "end": round(words[-1].end, 3),
        "text": "".join(w.word for w in words).strip(),
        "confidence": conf,
        "no_speech_prob": round(nsp, 4),
    }


def _segment_rows(segments, gap_s: float, max_no_speech: float, utt_prefix: str = "") -> list[dict]:
    """Transcript rows from Whisper segments. asr_error_correction: drop segments whose
    `no_speech_prob` >= max_no_speech (music / silence that the VAD let through and
    Whisper hallucinated text over). Also split a segment wherever the word-gap exceeds
    `gap_s` (a music/silence bridge) so text isn't anchored at the wrong early time;
    falls back to the segment span when word timestamps are unavailable.

    **A row produced by such a split records where it was cut from** (SPEC-0011): `utt` names
    the Whisper segment and `utt_part` its position within it. The split is a mitigation with a
    residue — it stops the whole sentence being dated at the early time and leaves its first
    word there, inside the previous song — and `finalize.restrand_gap_splits` can only repair
    that if it can tell "one utterance Whisper cut" from "two separate utterances". Nothing else
    in the transcript carries that, and it cannot be recovered afterwards.

    Only the rows of a segment that was ACTUALLY cut carry the fields: a segment that produced
    one row can never be a stranded head, so the common case costs no bytes in the stage row.

    `utt_prefix` namespaces the id. It is unique per DECODE, and a caller that concatenates the
    output of several decodes (the chunked path, the per-region path) must make it unique across
    them — otherwise two unrelated rows could look like two halves of one utterance.
    """
    rows: list[dict] = []
    for ix, seg in enumerate(segments):
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if nsp >= max_no_speech:  # hallucination over non-speech — drop
            continue
        conf = _confidence(seg.avg_logprob)
        words = getattr(seg, "words", None) or []
        if not words:
            text = seg.text.strip()
            if text:
                rows.append(
                    {"start": round(seg.start, 3), "end": round(seg.end, 3),
                     "text": text, "confidence": conf, "no_speech_prob": round(nsp, 4)}
                )
            continue
        runs = [[words[0]]]
        for w in words[1:]:
            if w.start - runs[-1][-1].end > gap_s:
                runs.append([w])
            else:
                runs[-1].append(w)
        cut = len(runs) > 1
        for part, run in enumerate(runs):
            row = _words_row(run, conf, nsp)
            if cut:
                row["utt"] = f"{utt_prefix}{ix}"
                row["utt_part"] = part
            rows.append(row)
    return [r for r in rows if r["text"]]


def _vad_speech_windows(samples, n: int, sr: int, max_s: float) -> list:
    """The `n` longest SPEECH spans according to Silero VAD, as raw windows.

    Silero is not a new dependency: faster-whisper already runs it on every transcribe
    (`vad_filter=True`). It is here because the spectral structure map is not trustworthy as
    a speech FINDER on this archive. Measured against the owner's hand-made split of
    N175 (2026-09-03, 14 speech regions / 13 tracks, 21% speech):

        spectral map   speech recall  0.7%   — 1 of 14 regions touched, 3 of its 4 "speech"
                                              windows were false positives on music
        Silero VAD     speech recall 94.6%   precision 91.4%  — 14 of 14 regions touched

    That gap is the whole REC-0f9d2aa6 failure: the map's only qualifying region was 5.0 s of
    MUSIC, it said 'es' at p=0.956, and a Russian show was decoded as Spanish end to end.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        samples,
        VadOptions(
            min_speech_duration_ms=500,
            # 2000 ms (Silero's own default) measured best on N175: recall 95.1% vs 94.6% at
            # 1000 ms and 93.7% at 500 ms. Shorter values SPLIT one utterance at its natural
            # pauses, and each half can fall under the 5 s floor below — which is how a real
            # speech region becomes invisible. Longer buys nothing and costs precision.
            min_silence_duration_ms=2000,
            max_speech_duration_s=max_s,
            speech_pad_ms=200,
        ),
        sampling_rate=sr,
    )
    long = [t for t in spans if (t["end"] - t["start"]) / sr >= 5.0]
    long.sort(key=lambda t: t["end"] - t["start"], reverse=True)
    return [samples[t["start"]:t["end"]] for t in long[: max(1, n)]]


def _language_windows(samples, structure, n: int, sr: int = 16000, max_s: float = 30.0):
    """Up to `n` representative SPEECH windows for language detection. One window can land on
    a passage dense with foreign band names or vocal bleed and mis-detect a whole show, so we
    sample several.

    Silero VAD picks them (see `_vad_speech_windows` for the measurement that put it here).
    The structure map is the FALLBACK, not the primary: it is advisory by design (ADR-0014)
    and on 32 kbps FM rips it under-detects speech by 2-30x. Last resort is windows spread
    evenly across the file."""
    if samples is None or len(samples) == 0:
        return []
    win = int(max_s * sr)
    out: list = []
    try:
        out = _vad_speech_windows(samples, n, sr, max_s)
    except Exception:  # noqa: BLE001 — VAD is best-effort; fall through to the old path
        out = []
    if not out and structure:
        speech = [
            seg for seg in structure
            if seg.get("kind") == "speech" and (seg["end"] - seg["start"]) >= 5.0
        ]
        speech.sort(key=lambda x: x["end"] - x["start"], reverse=True)
        for seg in speech[: max(1, n)]:
            a = int(float(seg["start"]) * sr)
            b = int(min(float(seg["start"]) + max_s, float(seg["end"])) * sr)
            if b > a:
                out.append(samples[a:b])
    if not out:  # no structure -> spread the windows evenly across the file
        total = len(samples)
        if total <= win:
            return [samples]
        slots = max(1, n)
        for i in range(slots):
            a = (total - win) * i // (slots - 1) if slots > 1 else 0
            out.append(samples[a : a + win])
    return out


def _detect(window) -> tuple[str, float] | None:
    lang, prob, _all = _get_model().detect_language(window)
    return (lang, float(prob)) if lang else None


def _detect_all(windows) -> list[tuple[str, float]]:
    """Per-window (lang, prob) detections; one bad window must not sink the vote (run as a
    single blocking batch so the GPU lock is taken once, not per window)."""
    out: list[tuple[str, float]] = []
    for w in windows:
        try:
            d = _detect(w)
        except Exception:  # noqa: BLE001 — skip a window that fails to detect
            d = None
        if d is not None:
            out.append(d)
    return out


def _vote_language(detections: list[tuple[str, float]]) -> str | None:
    """Probability-weighted majority vote over per-window (lang, prob) detections."""
    votes: dict[str, float] = {}
    for lang, prob in detections:
        if lang:
            votes[lang] = votes.get(lang, 0.0) + max(0.0, float(prob))
    if not votes:
        return None
    return max(votes, key=lambda k: votes[k])


async def detect_language(samples, structure) -> str | None:
    """Detect the spoken language ONCE for the whole show, by VOTING across several speech
    windows so every chunk transcribes in the same correct language. A single window is
    fragile (a Russian show detected as 'en' forces garbled English everywhere); a
    probability-weighted majority over multiple host-talk windows is robust. Best-effort:
    falls back to Whisper's per-chunk auto-detect (None) on any error."""
    s = get_settings()
    # OFF the event loop: this now runs Silero over the WHOLE recording (~9 s per 45 min,
    # so ~30 s on a 2-3 h show). Every other whole-file pass in the runner is dispatched
    # the same way, and blocking here would stall the ADR-0017 lease heartbeat and freeze
    # any co-running job.
    windows = await asyncio.to_thread(
        _language_windows, samples, structure, s.whisper_lang_detect_windows)
    # A vote needs voters. With one window this is not a vote, it is a single 30 s sample
    # deciding a whole show — and on a music-heavy programme that sample lands on sung
    # vocals (REC-0f9d2aa6: the only qualifying region was 5.0 s at the tail of an
    # 8-minute unrecognized music region; it said 'es' at p=0.956 and a Russian show was
    # transcribed as Spanish end to end). Below the floor, force NOTHING: Whisper then
    # auto-detects per chunk, so a miss costs one chunk instead of the recording.
    if len(windows) < s.whisper_lang_detect_min_windows:
        print(
            f"language detect: only {len(windows)} usable speech window(s) "
            f"(need {s.whisper_lang_detect_min_windows}) — NOT forcing a language; "
            "Whisper will auto-detect per chunk. Pass `language_hint` on upload to be sure."
        )
        return None
    try:
        async with gpu_lock():
            detections = await asyncio.to_thread(_detect_all, windows)
    except Exception:  # noqa: BLE001 — detection is best-effort; fall back to auto-detect
        return None
    winner = _vote_language(detections)
    # Say what was decided and on what: this run left no trace at all, so the diagnosis
    # afterwards had to reconstruct it by re-running the detector on the stored audio.
    print(f"language detect: {winner!r} from {len(windows)} window(s) "
          f"{[(lang, round(p, 3)) for lang, p in detections]}")
    return winner


def speech_regions(samples, sr: int, merge_gap_s: float, pad_s: float) -> list[tuple[float, float]]:
    """Padded, merged VAD speech spans — the units the ASR decodes one at a time (RC-2).

    Pure. Spans closer than `merge_gap_s` chain into one region (a host pausing mid-sentence
    is one utterance, not two), then each is padded by `pad_s` so an onset that begins over a
    track's outro is inside the clip rather than clipped off its front.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    total = len(samples) / sr
    spans = get_speech_timestamps(
        samples,
        VadOptions(min_speech_duration_ms=500, min_silence_duration_ms=2000,
                   max_speech_duration_s=30.0, speech_pad_ms=200),
        sampling_rate=sr,
    )
    merged: list[list[float]] = []
    for t in spans:
        a, b = t["start"] / sr, t["end"] / sr
        if merged and a - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(max(0.0, a - pad_s), min(total, b + pad_s)) for a, b in merged]


def _transcribe_by_region(samples, language, s) -> tuple[list[dict], float]:
    """Decode each speech region separately and return rows at ABSOLUTE times.

    RC-2. Whisper prompts each 30 s window from the previous one's audio context, and over an
    eight-minute chunk that loses whole sentences: «Жестокий роман с Lee Hazlewood» — the only
    mention of that artist in the show — was never emitted, while the SAME audio and settings
    return it verbatim from a short clip. Measured on N175, one 499 s chunk vs per-region:
    speech #1 WER 31.5% -> 20.5%, #2 38.3% -> 21.3%, #3 60.0% -> 54.3%, and #3 recovers the
    lost sentence. #1 is the counter-example — text that already worked — and it improved too.

    Casing and punctuation are weaker per region (a short clip gives Whisper less context), but
    this archive re-punctuates and re-cases in the XLM-R text pass, so that cost is already
    paid downstream.
    """
    model = _get_model()
    sr = 16000
    rows: list[dict] = []
    regions = speech_regions(samples, sr, s.whisper_region_merge_gap_s, s.whisper_region_pad_s)
    spoken = 0.0
    for region_ix, (a, b) in enumerate(regions):
        clip = samples[int(a * sr):int(b * sr)]
        if len(clip) < sr:  # under a second — nothing to decode
            continue
        segments, _info = model.transcribe(
            clip,
            language=language,
            vad_filter=True,
            vad_parameters={"max_speech_duration_s": s.whisper_max_speech_s},
            word_timestamps=s.whisper_word_timestamps,
            condition_on_previous_text=s.whisper_condition_on_previous_text,
            beam_size=s.whisper_beam_size,
        )
        # Each region is its own decode, so its segment indexes restart at 0 — namespace them
        # or two regions' rows could look like two halves of one utterance (SPEC-0011).
        for r in _segment_rows(segments, s.whisper_split_gap_s, s.whisper_max_no_speech,
                               utt_prefix=f"r{region_ix}:"):
            r["start"] = round(r["start"] + a, 3)
            r["end"] = round(r["end"] + a, 3)
            rows.append(r)
        spoken += b - a
    rows.sort(key=lambda r: r["start"])
    return rows, spoken


def _transcribe(audio, language: str | None = None) -> tuple[dict, dict]:
    """Blocking transcription (run off the event loop via asyncio.to_thread).

    `audio` is a path OR a pre-decoded 16 kHz mono numpy array (faster-whisper
    accepts both; the array skips its internal decode). `language` forces the
    transcription language (None = Whisper auto-detects). Returns `(data, metrics)`.
    """
    s = get_settings()
    t0 = time.perf_counter()
    model = _get_model()
    model_load_s = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    # RC-2: decode SPEECH REGIONS one at a time when we hold the samples. `duration` below
    # must stay the FULL audio length whatever path runs — the finalizer writes it to
    # `recordings.duration_sec`, so returning the sum of the speech regions would shrink the
    # recording. Falls back to one call for a path input, or when VAD finds nothing.
    if s.whisper_speech_region_split and not isinstance(audio, (str, bytes)):
        try:
            rows, _spoken = _transcribe_by_region(audio, language, s)
        except Exception as exc:  # noqa: BLE001 — never lose a transcript to this path
            print(f"per-region ASR failed ({type(exc).__name__}) — one-shot fallback")
            rows = None
        if rows:
            transcribe_s = round(time.perf_counter() - t1, 3)
            audio_s = round(len(audio) / 16000, 3)
            data = {"language": language, "language_probability": None,
                    "duration": audio_s, "segments": rows}
            rtf = round(transcribe_s / audio_s, 3) if audio_s else None
            metrics = {"audio_s": audio_s, "transcribe_s": transcribe_s,
                       "model_load_s": model_load_s, "rtf": rtf,
                       "segment_count": len(rows), "device": s.whisper_device,
                       "model": s.whisper_model, "asr_regions": True}
            if rtf is not None and rtf > s.asr_degraded_rtf:
                metrics["degraded"] = True
            return data, metrics

    segments, info = model.transcribe(
        audio,
        language=language,
        vad_filter=True,
        vad_parameters={"max_speech_duration_s": s.whisper_max_speech_s},
        word_timestamps=s.whisper_word_timestamps,
        condition_on_previous_text=s.whisper_condition_on_previous_text,
        beam_size=s.whisper_beam_size,
    )
    rows = _segment_rows(segments, s.whisper_split_gap_s, s.whisper_max_no_speech)
    transcribe_s = round(time.perf_counter() - t1, 3)
    audio_s = round(info.duration, 3)
    data = {
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration": audio_s,
        "segments": rows,
    }
    rtf = round(transcribe_s / audio_s, 3) if audio_s else None
    metrics = {
        "audio_s": audio_s,
        "transcribe_s": transcribe_s,
        "model_load_s": model_load_s,
        "rtf": rtf,
        "segment_count": len(rows),
        "device": s.whisper_device,
        "model": s.whisper_model,
    }
    # Degradation watchdog (ADR-0034): a healthy GPU transcribes at RTF ~0.2; above the
    # threshold the GPU is almost certainly paging (oversubscribed VRAM) or throttled.
    # Flag + shout per call so a degraded run is visible within one chunk (~2 min), not
    # after the whole show has ground through at 6x cost.
    if rtf is not None and rtf > s.asr_degraded_rtf:
        metrics["degraded"] = True
        print(
            f"WARNING asr-degraded: rtf={rtf} > {s.asr_degraded_rtf} "
            f"({transcribe_s:.0f}s for {audio_s:.0f}s audio). GPU is likely paging or "
            f"throttled. vram_used={vram_used_mb()} MiB; holders: {vram_holders()}"
        )
    return data, metrics


class AsrTranscription(Stage):
    name = StageName.ASR_TRANSCRIPTION
    requires_gpu = True

    async def run(self, stage_input: StageInput) -> StageOutput:
        # Purity note (ADR-0034): this stage additionally reads GPU telemetry via
        # nvidia-smi (VRAM gate at model load, RTF degradation watchdog). That is a
        # DOCUMENTED exception to stage purity — OS state only, best-effort, never
        # gates behavior, no DB/Storage access. Everything else stays pure.
        audio = stage_input.audio_samples
        if audio is None:
            audio = stage_input.audio_path
        if audio is None:
            raise ValueError("asr_transcription: runner provided no audio")
        # Forced language (the runner detects it ONCE up front, or the upload's hint) so
        # every chunk transcribes in the same correct language; None = Whisper auto-detect.
        language = (stage_input.params or {}).get("language")
        # GPU single-flight (ADR-0016 §1): serializes Whisper across concurrent jobs
        # AND excludes transcribing while synthesis holds the GPU (model torn down).
        async with gpu_lock():
            data, metrics = await asyncio.to_thread(_transcribe, audio, language)
        return StageOutput(data=data, metrics=metrics)
