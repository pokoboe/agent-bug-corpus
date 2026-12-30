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
        async with gpu_lock() as hold:
            data, metrics = await asyncio.to_thread(_transcribe, audio, language)
        metrics["gpu_wait_s"] = hold.waited_s  # SPEC-0019 §6: time queued, not transcribing
        return StageOutput(data=data, metrics=metrics)

# --- SPEC-0012: the words spoken over the outgoing track -----------------------------------


def onset_gaps(segments, turns, settings) -> list[dict]:
    """Spans where the DIARIZER heard a voice and the transcript has no words. Pure.

    Defect A3. `_transcribe` decodes with `vad_filter=True`, so a host talking over a track's
    fading outro is voice mixed into music and faster-whisper's VAD drops it — those words are
    never decoded at all, and the block opens mid-phrase. Measured against the audio on the two
    hand-split shows (`tooling/eval_block_starts.py`, 2026-09-20): **fourteen of twenty-nine
    speech blocks** open with words the archive holds nowhere.

    The pipeline already LOCATES them. Diarization hears the voice through the fading music, so
    the turn starts before the first transcribed word inside it; `reading.backextend_speech_starts`
    has been using exactly that to move the block's display anchor since NEW-7, and adds no text.
    This returns the same spans so the decoder can go back for the words.

    A gap qualifies when the turn's own start precedes the first transcript row inside it by at
    least `asr_onset_recover_min_gap_s`, nothing else is transcribed in between, and the span is
    shorter than `asr_onset_recover_max_s` — the cap that keeps a 20-second diarization turn
    beginning inside a song from becoming a 20-second decode of that song (defect A11).
    """
    rows = sorted(({"start": float(r.get("start") or 0.0), "end": float(r.get("end") or 0.0)}
                   for r in segments or []), key=lambda r: r["start"])
    min_gap = float(settings.asr_onset_recover_min_gap_s)
    max_gap = float(settings.asr_onset_recover_max_s)
    out: list[dict] = []
    seen: set = set()
    for t in sorted(turns or [], key=lambda x: float(x["start"])):
        t0, t1 = float(t["start"]), float(t.get("end") or t["start"])
        nxt = next((r for r in rows if r["start"] >= t0 - 0.2 and r["start"] < t1), None)
        if nxt is None:
            continue
        gap = nxt["start"] - t0
        if gap < min_gap or gap > max_gap:
            continue
        # nothing may already be transcribed inside the span — otherwise this is not a hole,
        # and recovering into it would duplicate published text
        if any(r["end"] > t0 + 0.05 and r["start"] < nxt["start"] - 0.05 for r in rows):
            continue
        key = round(nxt["start"], 2)
        if key in seen:
            continue
        seen.add(key)
        out.append({"start": round(t0, 3), "until": round(nxt["start"], 3)})
    return out


def _same_stem(a: str, b: str) -> bool:
    """Two decodes of the same word. A 20 s clip and a full chunk inflect and split words
    differently — «кислоты» against «кислотный» — and the seam between recovered text and
    published text is exactly where that shows."""
    import re as _re
    x = _re.sub(r"[^\w]", "", (a or "").lower())
    y = _re.sub(r"[^\w]", "", (b or "").lower())
    if not x or not y:
        return False
    if x == y or x.startswith(y) or y.startswith(x):
        return True
    n = min(len(x), len(y))
    return n >= 5 and x[:5] == y[:5]


def keep_recovered(words, gap, settings, next_text: str = "", floor: float = 0.0) -> list:
    """Which decoded words of a recovered clip may be published. Pure.

    `words` are `(text, start, end)` at ABSOLUTE time. A word is kept when it falls inside the
    gap — at or after the turn's onset, and strictly before the first word the main pass already
    published, which is the only duplication test that cannot be fooled by the clip decoding a
    word differently. The run must then REACH that first word: its last word ends within
    `whisper_split_gap_s` of it, because this pass exists to restore the opening of the sentence
    that continues into the block, not to attach whatever else was audible a few seconds earlier.
    """
    # The window opens BEFORE the diarization onset, because the onset is where the diarizer
    # first heard the voice and the utterance can start a word earlier. Measured on the re-run:
    # «Группа» «Неизвестный солдат»…, «Тетра» «Эйде из Франции»… — the recovery returned all of
    # it except the first word, every time, and the audit still called the block lost.
    # `floor` is the previous published row's end: this may reach back, never into someone
    # else's text.
    lead = float(getattr(settings, "asr_onset_recover_lead_s", 0.3))
    lo = max(float(gap["start"]) - lead, float(floor) + 0.02)
    hi = float(gap["until"]) - 0.05
    inside = [w for w in words if lo <= float(w[1]) < hi]
    if not inside:
        return []
    # ...and only as one run. A word separated from the rest by a real pause belongs to the
    # utterance before it, not to this one.
    keep_from = 0
    for i in range(len(inside) - 1, 0, -1):
        if float(inside[i][1]) - float(inside[i - 1][2]) > 1.0:
            keep_from = i
            break
    inside = inside[keep_from:]
    if float(gap["until"]) - float(inside[-1][2]) > float(settings.whisper_split_gap_s):
        return []
    # Drop a trailing word that is the published head decoded again. The clip and the chunk
    # cut the boundary word differently, so «Фламандский кислотный джазок» came back as
    # «Фламандские кислоты,» and the archive published «Фламандские кислоты, кислотный
    # джазок» — the repair introducing the duplication the time test cannot see, because the
    # two decodes put the same word at different seconds. (Measured on the re-run, 2026-09-21.)
    head = (next_text or "").split()
    while inside and head and _same_stem(inside[-1][0], head[0]):
        inside = inside[:-1]
    return inside


def _control_agrees(words, gap, next_text: str, need: int = 3) -> bool:
    """Does this clip reproduce the text the main pass already published just after the gap?

    Pure. `words` are `(text, start, end)` at absolute time; the ones at or after the gap's end
    are the CONTROL, because the archive already knows what is said there. Compared as a
    character stream so a differently-hyphenated or differently-punctuated decode still counts,
    and only the first few words are required — the clip is short and its tail drifts.
    """
    import re as _re

    def _letters(xs) -> str:
        return _re.sub(r"[^\w]", "", "".join(xs).lower())

    known = _letters((next_text or "").split()[:need])
    if len(known) < 6:          # too little to control against — do not block the repair
        return True
    after = _letters([w[0] for w in words if float(w[1]) >= float(gap["until"]) - 0.05][:need + 6])
    if not after:
        return False
    # SIMILAR, and ANYWHERE in the tail. Two earlier versions of this test refused correct
    # repairs for reasons that say nothing about the clip's trustworthiness:
    #   * exact letters — the clip heard «Нелс Клайн» where the archive has «Нилс Клайн» and
    #     «Jamming Me» where it has «Jiving Me», two decodes of the same audio;
    #   * alignment at the seam — the clip also heard «Хейзлвудом», a word the MAIN pass had
    #     dropped as well, so the published text began one word later in the clip than the
    #     gap's end suggested.
    # What this control is for is a clip that is talking about something else entirely, and
    # that scores far below the longest-common-run bar below.
    # A window of the known text's own length, slid along the tail, scored for similarity. The
    # two properties have to hold together and each earlier version had only one: a ratio over
    # the whole tail is defeated by the offset, a longest-common-run is defeated by one letter.
    from difflib import SequenceMatcher
    n = len(known)
    best = max((SequenceMatcher(None, known, after[i:i + n + 2]).ratio()
                for i in range(0, max(1, len(after) - n + 3))), default=0.0)
    return best >= 0.6


def _is_credit(text: str) -> bool:
    """Subtitle-credit boilerplate, including the variants `is_hallucination` does not know.

    A short clip decoded alone invents these over music far more readily than a full chunk does:
    the block-start audit met «Редактор субтитров А.Семкин Корректор А.Егорова» and «Субтитры
    подогнал «Симон»» on five of its thirty-three clips. The production filter owns the patterns
    it owns; this pass must not publish a credit line because that filter has not met this one.
    """
    low = (text or "").lower()
    return any(w in low for w in ("субтитр", "корректор", "subtitle", "amara.org", "dimatorzok"))


def is_decoder_loop(text: str, min_run: int) -> bool:
    """B4: one token repeated `min_run` times in a row. Pure.

    `hallucinations._is_degenerate_loop` catches a repeated single CHARACTER only, on purpose:
    «нет, нет» is speech. A run of six of one token is not — N540's calm spoken opening came
    back as «Экс-экс-экс-…» for 30 s, rock120 ended a sentence «термин термин термин термин
    термин термин». Tokens are split on non-word characters, so a hyphen-glued run counts.
    """
    import re as _re

    toks = [t for t in _re.split(r"[^\w]+", (text or "").lower()) if t]
    run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        if run >= min_run:
            return True
    return False


def strip_decoder_loop(text: str, min_run: int) -> str:
    """Remove ONLY the looped run from `text`, keeping the speech around it. Pure.

    A filter may only remove what it recognises (CLAUDE.md): the first version of B4 dropped
    the whole row, so rock120's «…доброй ночи, Лев Термен, термин термин термин термин термин
    термин» lost «Лев Термен» with the loop (/code-review, 2026-10-04). Words are compared
    case- and punctuation-free; a whitespace token goes only when EVERY word in it belongs to
    a run of `min_run` or more of one word (so «Экс-экс-экс-…», one hyphen-glued token, goes
    whole). Returns the text unchanged when there is no such run.
    """
    import re as _re

    toks = (text or "").split()
    words: list[tuple[int, str]] = []  # (token index, normalised word)
    for i, t in enumerate(toks):
        for w in _re.split(r"[^\w]+", t.lower()):
            if w:
                words.append((i, w))
    marked = [False] * len(words)
    j = 0
    while j < len(words):
        k = j
        while k + 1 < len(words) and words[k + 1][1] == words[j][1]:
            k += 1
        if k - j + 1 >= min_run:
            for m in range(j, k + 1):
                marked[m] = True
        j = k + 1
    if not any(marked):
        return text
    gone = {i for i in range(len(toks))
            if all(mk for (ti, _w), mk in zip(words, marked) if ti == i)
            and any(ti == i for ti, _w in words)}
    return " ".join(t for i, t in enumerate(toks) if i not in gone).strip()


def talk_spans(music_data: dict, turns: list[dict], duration: float, settings) -> list[dict]:
    """SPEC-0020 step 2a: the talk spans of a recording, each with its voice onset. Pure.

    A talk span is the gap between two of the segmenter's music regions (the classification is
    the segmenter's: 63 of 63 DJ breaks on the hand splits). Its START is not: the host begins
    over the fading track, where Phase 1 measured the segmenter's edge 0.6-2.1 s late and the
    diarizer 0.1-0.5 s from the hand mark. So the onset is the earliest diarization turn that
    starts within `timeline_onset_lead_s` before the edge or `timeline_onset_after_s` after it,
    and the edge itself when there is none.

    Two further cases, both read off a TALKY speaker's turns (one who speaks mostly outside the
    music — never a singer), both measured on fmd2005 (REC-0bfb5676) and on no other show of
    the corpus (2026-10-07, every instance checked against the audio):
      * a turn that STRADDLES the edge — begins up to `timeline_onset_straddle_max_s` before it
        and runs on past it — is the host already talking over the outro, beyond the 10-s lead:
        five spans there, 13-21 s each, every one holding speech the archive lacked («…хранили
        положенную долю безумия…», «…венгерская цыганская группа Романо Дромс…»);
      * a turn of at least `timeline_inner_turn_min_s` lying wholly inside a music region is a
        DJ break the segmenter missed (talk over a bed). It becomes an `inner` span: decoded like
        any other and kept off the no-host ranges, but NOT a track edge (the region goes on).
        fmd2005 2715-2743 s: «…песня, открывающая последний альбом Sonic Youth…» was missing
        and the rest («Группа Perlina, то есть одноименный альбом…») published as `sung_lyrics`.

    Returns `[{"start": onset, "edge": music_end, "end": next_music_start}]` (an inner span also
    carries `"inner": True`), time-ordered. Empty when the segmentation is absent (a non-`vad`
    engine): no classification, no spans.
    """
    seg = (music_data or {}).get("segmentation") or {}
    if (seg.get("engine") or "vad") != "vad" or "regions" not in seg:
        return []
    regions = sorted((float(r["start"]), float(r["end"])) for r in seg.get("regions") or [])
    lead = float(settings.timeline_onset_lead_s)
    after = float(settings.timeline_onset_after_s)
    gaps: list[tuple[float, float]] = []
    floors: list[float] = []  # where the music before each gap began
    cursor, prev_r0 = 0.0, 0.0
    for r0, r1 in [*regions, (duration, duration)]:
        a, b = cursor, min(r0, duration)
        if b - a >= 1.0:
            gaps.append((a, b))
            floors.append(prev_r0)
        cursor, prev_r0 = max(cursor, r1), r0
    talky = _talky_turns(turns, gaps)
    starts = sorted(t0 for t0, _t1 in talky)
    reach = float(settings.timeline_onset_straddle_max_s)
    out: list[dict] = []
    for (a, b), floor in zip(gaps, floors):
        # Never earlier than the music before this span BEGAN. A region shorter than the lead
        # (a jingle, an ident) would otherwise let the onset reach into the previous talk span,
        # and both span decodes would publish the overlap (/code-review, 2026-10-04).
        lo = max(a - lead, floor)
        near = [t for t in starts if lo <= t <= a + after] if a > 0.0 else []
        straddle = [t0 for t0, t1 in talky
                    if max(a - reach, floor) <= t0 < a and t1 > a + _STRADDLE_PAST_S
                    ] if a > 0.0 else []
        onset = max(0.0, min(near + straddle)) if near or straddle else a
        if a == 0.0:
            # The show's HEAD: no music region before it, but often a station jingle the
            # segmenter did not call music. Whisper decoding from 0 s lets the jingle derail
            # the clip — fmd2005 (REC-0bfb5676) 0-20 s came back «Субтитры сделал DimaTorzok»
            # with VAD on and «Снег» with it off, while the same audio from 4 s is «Добрый
            # вечер, граждане… Начнём её с сезонной пьесы Snowblind… Свайзак…» — the whole
            # opening, lost in every run since July. So the head span starts a beat before
            # the first talky voice in it.
            head = [t0 for t0, _t1 in talky if t0 < b]
            if head and min(head) > _HEAD_PAD_S:
                onset = min(head) - _HEAD_PAD_S
        out.append({"start": round(onset, 3), "edge": round(a, 3), "end": round(b, 3)})
    out += _inner_spans(talky, regions, out, float(settings.timeline_inner_turn_min_s))
    return sorted(out, key=lambda sp: sp["start"])


_STRADDLE_PAST_S = 1.0  # a straddling turn must run on at least this far past the music edge
_HEAD_PAD_S = 1.5       # the head span starts this far before the first talky voice
_INNER_MARGIN_S = 1.0   # an inner turn must sit at least this far inside its region


def _talky_turns(turns: list[dict], gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The turns of every TALKY speaker — one who speaks at least half his time in the talk gaps.
    Pure. Only such a voice may set an onset or open an inner span: the earliest turn near an
    edge is otherwise often a SINGER on the fading track — on N176, three of whose seven clusters
    are performers (SPEC-0010), taking the earliest turn put four onsets 4-10 s early (median
    0.92 s against the owner's marks, where the host's own clock measures 0.45 s). The gaps are
    the segmenter's, before any widening, so the test does not feed on its own output."""
    clock = [(float(t["start"]), float(t.get("end") or t["start"]), t.get("speaker"))
             for t in turns or []]
    talk_s: dict = {}
    all_s: dict = {}
    for t0, t1, spk in clock:
        all_s[spk] = all_s.get(spk, 0.0) + (t1 - t0)
        talk_s[spk] = talk_s.get(spk, 0.0) + sum(max(0.0, min(t1, b) - max(t0, a))
                                                 for a, b in gaps)
    talky = {k for k, v in all_s.items() if v > 0 and talk_s.get(k, 0.0) / v >= 0.5}
    return [(t0, t1) for t0, t1, spk in clock if spk in talky]


def _inner_spans(talky: list[tuple[float, float]], regions: list[tuple[float, float]],
                 spans: list[dict], min_s: float) -> list[dict]:
    """A talky turn of at least `min_s` wholly inside a music region: a DJ break the segmenter
    missed. Pure. One that overlaps a span already found (or another inner one) is left out —
    that span decodes those seconds already."""
    out: list[dict] = []
    for t0, t1 in sorted(talky):
        if t1 - t0 < min_s or not any(r0 + _INNER_MARGIN_S <= t0 and t1 <= r1 - _INNER_MARGIN_S
                                      for r0, r1 in regions):
            continue
        if any(t0 < sp["end"] and sp["start"] < t1 for sp in [*spans, *out]):
            continue
        out.append({"start": round(t0, 3), "edge": round(t0, 3), "end": round(t1, 3),
                    "inner": True})
    return out


def _span_words(text: str | None) -> list[str]:
    """Content tokens for the control: lowercased letters only, three or more of them."""
    import re as _re

    return [w for w in (_re.sub(r"[^\w]", "", t).replace("ё", "е")
                        for t in (text or "").lower().split()) if len(w) >= 3]


def _known_share(known: list[str], got: list[str]) -> float:
    """Share of `known` tokens the decode reproduced, by stem. Pure. Order-free on purpose:
    the control asks "is this decode talking about the same thing", and two decodes of one
    span split and order clauses differently."""
    pool = list(got)
    hit = 0
    for k in known:
        j = next((i for i, g in enumerate(pool) if _same_stem(k, g)), None)
        if j is not None:
            hit += 1
            pool.pop(j)
    return hit / len(known) if known else 1.0


ORACLE_WIN_S = 20.0   # the clip length the block-start audit proved safe (2-3 s invents)
ORACLE_NEAR_S = 1.5   # two grids hear "the same word" when their times agree this closely


def oracle_grids(a: float, b: float, win: float = ORACLE_WIN_S
                 ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The two-grid oracle's clips over [a, b]: grid A every `win` from `a`, grid B the same
    offset by half a window (its first clip is that half). Pure. ONE definition, shared by the
    pipeline's arbiter and the e2e audits (X3, gate) that judge it — three hand copies of this
    loop existed before (/code-review, 2026-10-07)."""
    grid_a, grid_b = [], []
    t = a
    while t < b:
        grid_a.append((t, min(b, t + win)))
        t += win
    t = a + win / 2
    grid_b.append((a, t))
    while t < b:
        grid_b.append((t, min(b, t + win)))
        t += win
    return grid_a, grid_b


def oracle_agree(heard_a: list[tuple[str, float]], heard_b: list[tuple[str, float]], like,
                 near: float = ORACLE_NEAR_S) -> list[tuple[str, float]]:
    """The words of grid A that grid B also heard within `near` seconds. Pure. A window edge
    truncates a word on one grid and not the other, and an invention is rarely repeated."""
    return [(w, tw) for w, tw in heard_a
            if any(abs(tw - tb) <= near and like(w, wb) for wb, tb in heard_b)]


def arbiter_drops(row_words: list[str], oracle_near: list[tuple[str, float]],
                  min_heard: int) -> bool:
    """In an arbitrated span: is this main-decode row the invention? Pure.

    Only when the oracle HEARD speech near the row (at least `min_heard` confirmed words) and
    that speech is not the row's. An oracle that is silent there — speech over a bed both grids
    lost, a row the main decode timed a few seconds off — is no evidence, and the row stays:
    the first version dropped on silence too (/code-review, 2026-10-07).
    """
    if not row_words or len(oracle_near) < min_heard:
        return False
    return _known_share(row_words, [w for w, _t in oracle_near]) < 0.5


def _oracle_words(model, samples, a: float, b: float, language,
                  settings) -> list[tuple[str, float]]:
    """Words BOTH of two independent short-window decodes of [a, b] hear at the same second.

    The arbiter for a span whose decode the control refused: two grids of 20-s windows, the
    second offset by 10 s, each decoded alone with the production settings; a word counts only
    when both grids hear it within `ORACLE_NEAR_S` — a window edge truncates on one grid and
    not the other, and an invention is rarely repeated. The same oracle as the e2e coverage
    audit (X3). Credit lines and decoder loops are not evidence. Blocking; costs about two
    decodes of the span, and runs only for refused spans (2 of 78 on the corpus).
    """
    from app.pipeline.hallucinations import is_hallucination

    sr = 16000
    min_run = int(settings.timeline_loop_min)

    def dec(x0: float, x1: float) -> list[tuple[str, float]]:
        clip = samples[int(x0 * sr):int(x1 * sr)]
        if len(clip) < sr:
            return []
        segs, _i = model.transcribe(
            clip, language=language, vad_filter=True,
            vad_parameters={"max_speech_duration_s": settings.whisper_max_speech_s},
            word_timestamps=True, condition_on_previous_text=False,
            beam_size=settings.whisper_beam_size)
        out = []
        for sg in segs:
            text = (sg.text or "").strip()
            if is_hallucination(text) or _is_credit(text):
                continue
            # A decoder loop is no evidence either, and two grids CAN loop alike: keep only
            # the words that survive `strip_decoder_loop`, the same rule the control applies.
            kept = _span_words(strip_decoder_loop(text, min_run))
            for w in getattr(sg, "words", None) or []:
                for tok in _span_words(w.word):
                    if tok in kept:
                        kept.remove(tok)
                        out.append((tok, x0 + float(w.start)))
        return out

    clips_a, clips_b = oracle_grids(a, b)
    heard_a = [w for x0, x1 in clips_a for w in dec(x0, x1)]
    heard_b = [w for x0, x1 in clips_b for w in dec(x0, x1)]
    return oracle_agree(heard_a, heard_b, _same_stem)


def voice_cover(rows: list[dict], turns: list[dict], a: float, b: float, min_run: int) -> float:
    """The share of the voiced time in [a, b] that rows of real text cover. Pure.

    Voiced time is the union of the diarization turns inside the window; a row covers its own
    stretch plus a second either side (a turn holds the breaths between rows). A row that is
    nothing but a decoder loop covers nothing — «ХХХХ…» is not the host. A window with less
    than three voiced seconds counts as covered (nothing to lose).
    """
    def union(iv: list[tuple[float, float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for p, q in sorted(iv):
            if q <= p:
                continue
            if out and p <= out[-1][1]:
                out[-1][1] = max(out[-1][1], q)
            else:
                out.append([p, q])
        return out

    voiced = union([(max(a, float(t["start"])), min(b, float(t.get("end") or t["start"])))
                    for t in turns or []])
    total = sum(q - p for p, q in voiced)
    if total < 3.0:
        return 1.0
    said = union([(max(a, float(r["start"]) - 1.0), min(b, float(r["end"]) + 1.0))
                  for r in rows if _span_words(strip_decoder_loop(r.get("text") or "", min_run))])
    hit = sum(max(0.0, min(q, y) - max(p, x)) for p, q in voiced for x, y in said)
    return hit / total


def trim_repeated(row: dict, span_rows: list[dict]) -> dict | None:
    """A kept main-decode row with the stretch a span row already says cut away. Pure.

    A main row is kept when the span decode did not reproduce it (share < 0.5) — and the span
    decode may still have said HALF of it. v2i N175 27.4 s: the main row «Ну а теперь ТОВТ живёт
    у себя в Японии и выпускает высокотехнологичные сольные пластинки» stayed (the span decode
    lost its second half) beside the span's «Ну, а теперь Того Тэй живёт у себя в Японии» — the
    same moment published twice, WER 22.6 -> 28.6 %. A first fix dropped the SPAN row and kept
    «ТОВТ» over the truer «Того Тэй»; dropping either whole row loses words the other lacks.

    So the row is cut, not either one dropped: where a span row overlapping it in time repeats
    at least half of its own words AND those words are the row's HEAD (or TAIL) — nothing of
    three letters or more before the first repeated word — the row loses that head (tail) up to
    the last repeated word and starts where the span row ends. What remains is what only the
    main decode heard: «и выпускает высокотехнологичные сольные пластинки». A repeat in the
    MIDDLE of a row is left alone (two stretches no decode repeated would be torn apart); a row
    left with no word of three letters is None. Same moment + same words is one utterance, so
    no speaker test is needed, and a title said twice at two moments never overlaps in time.
    """
    import re as _re

    raw = (row.get("text") or "").split()
    r0, r1 = float(row.get("start") or 0.0), float(row.get("end") or 0.0)

    def tok(w: str) -> str:
        return _re.sub(r"[^\w]", "", w.lower()).replace("ё", "е")

    for sp in sorted(span_rows, key=lambda x: float(x.get("start") or 0.0)):
        s0, s1 = float(sp.get("start") or 0.0), float(sp.get("end") or 0.0)
        sw = _span_words(sp.get("text"))
        toks = [tok(w) for w in raw]
        content = [t for t in toks if len(t) >= 3]
        if not sw or not content or min(r1, s1) - max(r0, s0) <= 0.3:
            continue
        if _known_share(sw, content) < 0.5:
            continue  # this span row is not saying this row
        pool, hit = list(sw), []
        for i, t in enumerate(toks):
            j = next((k for k, g in enumerate(pool) if len(t) >= 3 and _same_stem(t, g)), None)
            if j is not None:
                hit.append(i)
                pool.pop(j)
        if not hit:
            continue
        first, last = hit[0], hit[-1]
        head = all(len(t) < 3 for t in toks[:first])
        tail = all(len(t) < 3 for t in toks[last + 1:])
        if head and tail:
            return None
        if head:
            raw, r0 = raw[last + 1:], max(r0, s1)
        elif tail:
            raw, r1 = raw[:first], min(r1, s0)
    if not any(len(tok(w)) >= 3 for w in raw):
        return None
    if raw == (row.get("text") or "").split():
        return row
    return {**row, "text": " ".join(raw), "start": round(r0, 3), "end": round(max(r0, r1), 3)}


def _rows_by_speaker(segs, turns: list[dict], offset: float, settings, prefix: str) -> list[dict]:
    """Transcript rows from one span decode, cut where the WORD's speaker changes. Pure.

    `_segment_rows` cuts only at a pause, which was enough for the main decode: VAD compaction
    keeps its segments short. A span decoded whole yields segments up to 30 s that run across
    a change of host, and `_assign_speakers` gives a row ONE speaker by overlap — rock120's
    second host fell from 91 % to 58 % of his own talk in the first e2e run of this pass. The
    diarizer's turn at each word's midpoint decides; a word no turn covers keeps the run's.
    Rows are at ABSOLUTE time.
    """
    import bisect

    ts = sorted((float(t["start"]), float(t.get("end") or t["start"]), t.get("speaker"))
                for t in turns or [])
    starts = [t[0] for t in ts]

    def spk_at(x: float):
        # The turns starting at or before x, newest first; a long earlier turn can still
        # cover x, so look back a few, not just one.
        i = bisect.bisect_right(starts, x) - 1
        for j in range(i, max(-1, i - 8), -1):
            if ts[j][0] <= x <= ts[j][1]:
                return ts[j][2]
        return None

    gap = float(settings.whisper_split_gap_s)
    rows: list[dict] = []
    for ix, seg in enumerate(segs):
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if nsp >= float(settings.whisper_max_no_speech):
            continue
        conf = _confidence(seg.avg_logprob)
        words = getattr(seg, "words", None) or []
        if not words:
            text = (seg.text or "").strip()
            if text:
                rows.append({"start": round(seg.start + offset, 3),
                             "end": round(seg.end + offset, 3), "text": text,
                             "confidence": conf, "no_speech_prob": round(nsp, 4)})
            continue
        runs: list[list] = [[words[0]]]
        cur = spk_at(offset + 0.5 * (words[0].start + words[0].end))
        for w in words[1:]:
            s = spk_at(offset + 0.5 * (w.start + w.end))
            if w.start - runs[-1][-1].end > gap or (s is not None and cur is not None
                                                     and s != cur):
                runs.append([w])
                cur = s if s is not None else cur
            else:
                runs[-1].append(w)
                cur = cur if cur is not None else s
        cut = len(runs) > 1
        for part, run in enumerate(runs):
            row = _words_row(run, conf, nsp)
            row["start"] = round(row["start"] + offset, 3)
            row["end"] = round(row["end"] + offset, 3)
            row["source"] = "talk_span"
            if cut:
                row["utt"] = f"{prefix}{ix}"
                row["utt_part"] = part
            rows.append(row)
    return [r for r in rows if r["text"]]


def timeline_for(music_data: dict, turns: list[dict], duration: float, settings):
    """What the v2 finalizer needs from the timeline, computed ONCE. Pure.

    Returns `(edges, no_host)`: the `TimelineEdges` that bound each region's outer tracks
    (step 2c-1; None when there is no `vad` segmentation, so the v1 track passes run), and the
    deep-music ranges where no host is speaking (step 2b). `talk_spans` was called twice on the
    same inputs before this existed (/code-review, 2026-10-06).
    """
    from app.pipeline.types import MusicRegion, TimelineEdges

    seg = (music_data or {}).get("segmentation") or {}
    if (seg.get("engine") or "vad") != "vad" or not seg.get("regions"):
        return None, []
    spans = talk_spans(music_data, turns, duration, settings)
    edges = TimelineEdges(
        regions=tuple(MusicRegion(float(r["start"]), float(r["end"])) for r in seg["regions"]),
        # An inner span is talk over a bed: the region goes on past it, so it ends no track.
        talk_onsets=tuple(float(sp["start"]) for sp in spans if not sp.get("inner")))
    return edges, deep_music_ranges(music_data, turns, duration, settings, spans=spans)


def deep_music_ranges(music_data: dict, turns: list[dict], duration: float,
                      settings, spans: list[dict] | None = None) -> list[tuple[float, float]]:
    """SPEC-0020 step 2b: where no host can be speaking, by the timeline's own account. Pure.

    The segmenter's music regions minus every talk span (with its voice onset), each shrunk
    by `timeline_deep_margin_s` at both ends. The margin is the host announcing a track over
    its first bars, or finishing a sentence over the next one's intro. Its evidence is the
    whole corpus, not N540 alone (whose split is late at its edges, SPEC-0020 F1-7):
    `verify_timeline_unit.py --live` T4 runs the rule over the stored host rows of all seven
    shows and checks every row it would take against the owner's labels — 0 real host rows
    taken on the six shows with a host.
    What is left is the song proper — where the classifier's rule "the
    host stays host_speech even over a song" (ADR-0024 amend) publishes a SINGER whenever the
    host election picked one: the music-only show published 187-228 host words that way.
    """
    seg = (music_data or {}).get("segmentation") or {}
    if (seg.get("engine") or "vad") != "vad" or "regions" not in seg:
        return []
    margin = float(settings.timeline_deep_margin_s)
    if spans is None:
        spans = talk_spans(music_data, turns, duration, settings)
    spans = [(sp["start"], sp["end"]) for sp in spans]
    out: list[tuple[float, float]] = []
    for r in seg.get("regions") or []:
        pieces = [(float(r["start"]), float(r["end"]))]
        for s0, s1 in spans:
            nxt = []
            for p0, p1 in pieces:
                if s1 <= p0 or s0 >= p1:
                    nxt.append((p0, p1))
                    continue
                if s0 > p0:
                    nxt.append((p0, s0))
                if s1 < p1:
                    nxt.append((s1, p1))
            pieces = nxt
        out += [(p0 + margin, p1 - margin) for p0, p1 in pieces if p1 - p0 > 2 * margin]
    return sorted(out)


def decode_talk_spans(samples, asr_data: dict, music_data: dict, diar_data: dict, settings,
                      language=None, only: list[tuple[float, float]] | None = None) -> dict:
    """Decode every talk span whole, from its onset; replace the main decode inside it.

    Blocking (run off the loop, under the GPU lock). The decode is the production one — VAD
    on, word timestamps, no conditioning, the same beam, the temperature fallback included (the
    gate measured temperature 0; the e2e run showed 0 alone can return nothing but a subtitle
    credit for a span). A span decode must pass a span-level control (it reproduces at least
    `timeline_control_min` of the span's known words), and then a main-decode row it touches
    leaves only if the decode says the same words NEAR it — a row it did not reproduce is kept.
    Rows elsewhere (inside the music) are left for the finalizer to classify as always. A span
    whose decode fails, or fails the control, keeps its original rows. Decoder loops are cut
    from every row (`strip_decoder_loop`), and the silent heads of spans are reported in
    `empty` for the A11 guard.

    Returns `{"segments": [...], "n_spans", "n_decoded", "rows_replaced", "rows_added",
    "loops_dropped", "skipped"}`.
    """
    info: dict = {"segments": None, "n_spans": 0, "n_decoded": 0, "rows_replaced": 0,
                  "rows_added": 0, "rows_kept": 0, "loops_dropped": 0, "rejected_control": 0,
                  "arbitrated": 0, "invented_dropped": 0, "repeats_trimmed": 0, "retried": 0,
                  "budget_hit": 0, "extra_decode_s": 0.0,
                  "skipped": "",
                  "empty": []}
    from app.pipeline.hallucinations import is_hallucination
    turns = (diar_data or {}).get("turns") or []
    original = [r for r in (asr_data or {}).get("segments") or []
                if (r.get("text") or "").strip()]
    if samples is None:
        info["skipped"] = "no-audio"
        return info
    sr = 16000
    duration = len(samples) / sr
    spans = talk_spans(music_data, turns, duration, settings)
    info["n_spans"] = len(spans)
    if not spans:
        # No span to decode (no segmentation, or a show that is all music) — but B4 still
        # applies: a decoder loop is not speech wherever it sits.
        info["skipped"] = "no-talk-spans"
    model = _get_model() if spans else None
    min_run = int(settings.timeline_loop_min)
    # ONE budget for every decode beyond a span's first (retries + the arbiter's oracle), per
    # job: they exist for the rare span that failed, and on a show where many do — a voice
    # Whisper loops on, at RTF up to 2 — they would otherwise set the job's wait (prod target:
    # a show done in 1-2 min). Spent, the pass keeps the best attempt and lets refusals stand.
    budget, extra_s = float(settings.timeline_extra_decode_budget_s), 0.0
    kept = list(original)
    added: list[dict] = []
    for ix, sp in enumerate(spans):
        # `only` (the windowed replay, docs/recognition-testing-playbook.md): decode just the
        # spans that touch these windows; every other span keeps its main-decode rows. The
        # skip is INSIDE the loop so a span's neighbours (`spans[ix - 1]`) stay the production
        # ones. Production passes None.
        if only is not None and not any(sp["start"] < w1 and w0 < sp["end"] for w0, w1 in only):
            continue
        a, b = max(0.0, sp["start"] - 0.3), sp["end"]

        def inside(r, a=a, b=b) -> bool:
            r0, r1 = float(r.get("start") or 0.0), float(r.get("end") or 0.0)
            return min(r1, b) - max(r0, a) > 0.5 * max(1e-6, r1 - r0)

        mine = [r for r in kept if inside(r)]
        # Never cut a main-decode row in half: the window reaches the end of any row it takes.
        b = max([b] + [float(r.get("end") or 0.0) for r in mine])
        # ...and every row the window merely TOUCHES goes through the same coverage test below.
        # A row starting over the outgoing track lies mostly outside the span, so `inside` never
        # took it, while the span decode — which starts a beat earlier — said the same words
        # again: N175 published «Тоже жестокая песня, но это раз танго, тоже жестокая песня,
        # но это раз танго любви…» (truth segment #4, WER 45.5 % -> 56.8 %). A touching row the
        # span decode did NOT reproduce (a lyric outside the span) still stays.
        mine = [r for r in kept if float(r.get("end") or 0.0) > a
                and float(r.get("start") or 0.0) < b]
        # ...and every other PART of an utterance one of those rows was cut from, wherever it
        # sits (SPEC-0011's `utt`). A head Whisper stranded seconds earlier inside the song is
        # that utterance's first word; once its successor is replaced by the span decode, the
        # restrand pass has no sibling left to re-anchor it to, and it stays in the music: N176
        # published «Афро.» at 350.6-358.8 s (C6's torn word) and «Квартет.» at 542.8 s under
        # v2, both repaired under v1. The span decode, which starts at the voice onset, says
        # «Афрокубинская группа…» — the coverage test below removes the stranded copy.
        # Only EARLIER parts that sit BEFORE the window: a head stranded back in the song, never
        # a later part pulled forward. N175 1182 s: the host names «Just You and Me Dancing»
        # before the song and again after it; Whisper stranded the second sentence's «Just» at
        # 1110.77, inside the first span, so its successor at 1182.63 was pulled into the FIRST
        # span, judged against that span's identical words, and deleted — and the second span's
        # decode had not heard it (a 15-word hole the v2e audit found where v1 had none).
        first_part = {}
        for r in mine:
            u = r.get("utt")
            if u:
                first_part[u] = min(first_part.get(u, 10**6), int(r.get("utt_part") or 0))
        stranded = [r for r in kept
                    if r.get("utt") in first_part
                    and int(r.get("utt_part") or 0) < first_part[r["utt"]]
                    and float(r.get("end") or 0.0) <= a
                    and not any(r is m for m in mine)]
        # The clip reaches back to the start of every row it touches — a touching row the span
        # decode repeats is removed WHOLE, so its words before the onset must be in the decode
        # or they are lost (/code-review, 2026-10-04: «X Y Z тоже жестокая песня» starting 4 s
        # early would have lost «X Y Z»). Never into the previous span, whose decode owns it.
        floor = float(spans[ix - 1]["end"]) if ix > 0 else 0.0
        a = max(floor, min([a] + [float(r.get("start") or 0.0) for r in mine]))
        mine += stranded
        clip = samples[int(a * sr):int(min(duration, b) * sr)]
        if len(clip) < sr:
            continue
        # The PRODUCTION decode, temperature fallback included. A first version pinned
        # temperature 0 (the span-decode gate's setting) and the e2e run caught what the gate
        # could not: with no fallback, N175's opening span decoded to nothing but the credit
        # line «Редактор субтитров А.Семкин Корректор А.Егорова», and the host's first 35 s
        # were replaced by it — WER 21.6 % -> 54.3 %.
        # BEST OF N. The fallback SAMPLES, so one decode of an unsure clip can fail outright:
        # N175 0-40 s decoded four times gave «ХХХХ…» at 29 s and nothing before it once — the
        # whole opening paragraph lost (v2n, WER 21.6 -> 50.8 %) — and the paragraph three
        # times. So a decode that leaves the voiced time of its span uncovered (garbage gone)
        # is tried again, and the attempt covering the most voice is kept.
        rows, cover, tries = None, -1.0, 0
        for attempt in range(1 + max(0, int(settings.timeline_span_retries))):
            if attempt and extra_s >= budget:
                info["budget_hit"] += 1  # the job's extra decodes are spent: keep the best so far
                break
            t_try = time.perf_counter()
            try:
                segs, _i = model.transcribe(
                    clip, language=language, vad_filter=True,
                    vad_parameters={"max_speech_duration_s": settings.whisper_max_speech_s},
                    word_timestamps=True,
                    condition_on_previous_text=settings.whisper_condition_on_previous_text,
                    beam_size=settings.whisper_beam_size)
                got_rows = _rows_by_speaker(list(segs), turns, a, settings, f"t{ix}:")
            except Exception:  # noqa: BLE001 — a failed attempt; a failed span keeps main rows
                continue
            finally:
                if attempt:
                    extra_s += time.perf_counter() - t_try
            tries += 1
            got_rows = [r for r in got_rows
                        if not is_hallucination(r["text"]) and not _is_credit(r["text"])]
            c = voice_cover(got_rows, turns, a, min(duration, b), min_run)
            if c > cover:
                rows, cover = got_rows, c
            if cover >= float(settings.timeline_span_min_cover):
                break
        if rows is None:
            continue
        if tries > 1:
            info["retried"] += 1
        # SPEC-0012 part 2's guard (A11), which v1 fed from the onset repair: where the decode of
        # this span heard NOTHING between the voice onset and its first word, the block's display
        # anchor may not be pulled back into that span on the diarizer's word alone. Without it a
        # turn starting inside a song would anchor the block there again (/code-review).
        first = min((float(r["start"]) for r in rows), default=None)
        gap = float(settings.asr_onset_recover_min_gap_s)
        if first is None:
            info["empty"].append([sp["start"], sp["end"]])
        elif first - float(sp["start"]) > gap:
            info["empty"].append([sp["start"], round(first, 3)])
        # THE CONTROL (SPEC-0012's pass-4 rule, written into SPEC-0020 and first left out of
        # this pass): a decode that cannot reproduce what the main decode already said here is
        # not believed about what it adds. The gate counted words recovered and words invented,
        # never words LOST, and that is the axis the credit-line failure lived on.
        # What the main decode KNOWS here excludes its own garbage. Counting a loop or a credit
        # line as known text would make the control demand that garbage back — N540's opening
        # is 30 s of «Экс-экс-…», and the span decode that finally gets it right would be
        # refused for not reproducing it.
        min_run = int(settings.timeline_loop_min)
        known = [w for r in mine if inside(r)  # the span's own text, not a neighbour's edge
                 if not is_hallucination(r.get("text") or "") and not _is_credit(r.get("text"))
                 for w in _span_words(strip_decoder_loop(r.get("text") or "", min_run))]
        got = [w for r in rows for w in _span_words(r.get("text"))]
        oracle: list[tuple[str, float]] | None = None
        refused = known and _known_share(known, got) < float(settings.timeline_control_min)
        if refused and b - a > float(settings.timeline_arbiter_max_s):
            # Too long to arbitrate: the oracle costs two decodes of the span, and a span this
            # long is no 17-s invention. The refusal stands, as it did before the arbiter.
            info["rejected_control"] += 1
            continue
        if refused and extra_s >= budget:
            # The job's extra decodes are spent (music-only: retries and the oracle on a voice
            # Whisper loops on ran one span pass to ~10 min). The refusal stands, as before.
            info["budget_hit"] += 1
            info["rejected_control"] += 1
            continue
        if refused:
            # THE ARBITER. The control trusts the main decode's text, and that trust is only as
            # good as the main decode: on N236 1517 s it held 17 s of fluent invention («Уберите
            # этих парней, у них тоже есть ограничения»), the span decode said what the audio
            # says («…американская хип-хоп-группа Quasimodo, альбом The Unseen
            # Instrumentals…», confirmed by every independent decode), and the control refused
            # the truth for not repeating the invention. So a refusal is decided by a third,
            # independent decode — the two-grid oracle — and stands unless the oracle backs the
            # span decode clearly better than the main one.
            t_or = time.perf_counter()
            oracle = _oracle_words(model, samples, a, min(duration, b), language, settings)
            extra_s += time.perf_counter() - t_or
            ow = [w for w, _t in oracle]
            if not ow or (_known_share(ow, got) <= _known_share(ow, known)
                          + float(settings.timeline_arbiter_margin)):
                info["rejected_control"] += 1
                continue
            info["arbitrated"] += 1
        # ROW BY ROW, not span by span. The share above is a span-level sanity check, and on a
        # long span it is too coarse to protect anything: rock120's first talk span is 262 s,
        # its decode silently lost the host's whole first 26 s («Ещё раз всю почтеннейшую
        # публику…» — the segments over the fading track fell to the no-speech filter), and
        # 26 s of 262 still cleared 0.6 — first host's attributed talk 90 % -> 63 %. So a main-
        # decode row leaves only when the span decode says the same thing NEAR it; a row the span
        # decode did not reproduce is kept, because removing it would be the loss this whole pass
        # exists to undo. Garbage (a loop, a credit line) always leaves.
        kept_here: list[dict] = []
        for r in mine:
            text = strip_decoder_loop(r.get("text") or "", min_run)
            if not text or is_hallucination(text) or _is_credit(text):
                info["rows_replaced"] += 1
                continue
            r0, r1 = float(r.get("start") or 0.0), float(r.get("end") or 0.0)
            if any(r is x for x in stranded):
                # Its words were SPOKEN at the span's opening, not where Whisper dated them.
                near = [x for x in rows if float(x["start"]) <= a + 30.0]
            else:
                near = [x for x in rows
                        if float(x["end"]) >= r0 - 3.0 and float(x["start"]) <= r1 + 3.0]
            ws = _span_words(text)
            covered = (_known_share(ws, [w for x in near for w in _span_words(x.get("text"))])
                       >= 0.5) if ws else bool(near)
            if covered:
                info["rows_replaced"] += 1
            elif oracle is not None and arbiter_drops(
                    ws, [(w, tw) for w, tw in oracle if r0 - 3.0 <= tw <= r1 + 3.0],
                    int(settings.timeline_arbiter_min_heard)):
                # An arbitrated span: the oracle HEARD other speech where this row sits — the
                # invention the arbiter was called for; loss beats invention, so it goes. A row
                # the oracle is silent about stays, and outside arbitration every unreproduced
                # row is KEPT.
                info["rows_replaced"] += 1
                info["invented_dropped"] += 1
            else:
                kept_here.append(r)
        info["rows_kept"] += len(kept_here)
        kept = [r for r in kept if not any(r is m for m in mine)] + kept_here
        trimmed = [trim_repeated(r, rows) for r in kept_here]
        info["repeats_trimmed"] += sum(1 for r, t in zip(kept_here, trimmed) if t is not r)
        kept = [r for r in kept if not any(r is k for k in kept_here)] + [t for t in trimmed if t]
        added += rows
        info["n_decoded"] += 1

    info["extra_decode_s"] = round(extra_s, 1)
    merged = sorted(kept + added, key=lambda r: float(r.get("start") or 0.0))
    # B4 everywhere, inside spans and out: the looped RUN goes, the speech around it stays, and
    # a row that was nothing but the loop goes with it (`loops_dropped` counts rows touched).
    min_run = int(settings.timeline_loop_min)
    clean: list[dict] = []
    for r in merged:
        text = r.get("text") or ""
        stripped = strip_decoder_loop(text, min_run)
        if stripped != text:
            info["loops_dropped"] += 1
            if not stripped:
                continue
            r = {**r, "text": stripped}
        clean.append(r)
    info["rows_added"] = len(added)
    info["segments"] = clean
    return info


def recover_onsets(samples, asr_data: dict, diar_data: dict, settings, language=None) -> dict:
    """Decode the onset gaps and return the rows worth publishing (blocking; run off the loop).

    Returns `{"rows": [...], "n_gaps": int, "n_recovered": int, "words": int, "skipped": str}`.
    Best-effort by construction: any gap whose decode fails, hallucinates or reaches nothing
    yields no row and the rest still run. It never edits an existing row.
    """
    info: dict = {"rows": [], "empty": [], "n_gaps": 0, "n_recovered": 0, "words": 0,
                  "rejected_control": 0, "skipped": ""}
    segments = (asr_data or {}).get("segments") or []
    turns = (diar_data or {}).get("turns") or []
    if samples is None:
        info["skipped"] = "no-audio"
        return info
    if not segments or not turns:
        info["skipped"] = "no-segments" if not segments else "no-turns"
        return info
    # Gaps are computed against the rows that will SURVIVE, because the finalizer drops
    # Whisper's credit-line boilerplate and a gap bounded by a row that is about to vanish is
    # bounded by nothing. Seen on N176: a "next row" of «Субтитры создавал DimaTorzok», which
    # the archive never publishes — so both the gap's end and the control's reference text
    # were fiction. (2026-09-21.)
    from app.pipeline.hallucinations import drop_hallucinations as _drop
    segments, _dropped = _drop([r for r in segments if (r.get("text") or "").strip()])
    gaps = onset_gaps(segments, turns, settings)
    info["n_gaps"] = len(gaps)
    if not gaps:
        return info

    from app.pipeline.hallucinations import is_hallucination

    sr = 16000
    model = _get_model()
    win = float(settings.asr_onset_recover_window_s)
    for gap in gaps:
        # A WIDE window, with the gap at its head. The first version decoded the gap alone —
        # two or three seconds — and Whisper given two seconds invents: «Модерн последнего
        # века» came back as «Вернемся к последнему», and the archive published it. The audit
        # that found these defects reads 20 s and decodes them correctly, so the repair gets
        # the same context. Only the words INSIDE the gap are kept; the rest is context, and
        # the control below.
        a = max(0.0, float(gap["start"]) - 2.0)
        b = min(len(samples) / sr, a + win)
        clip = samples[int(a * sr):int(b * sr)]
        if len(clip) < sr // 2:
            info["empty"].append([gap["start"], gap["until"]])
            continue
        try:
            segs, _i = model.transcribe(
                clip, language=language, vad_filter=True,
                vad_parameters={"max_speech_duration_s": settings.whisper_max_speech_s},
                word_timestamps=True, condition_on_previous_text=False,
                beam_size=settings.whisper_beam_size)
            words = [(w.word, a + w.start, a + w.end)
                     for sg in segs for w in (getattr(sg, "words", None) or [])]
        except Exception:  # noqa: BLE001 — one failed clip must not sink the recording
            info["empty"].append([gap["start"], gap["until"]])
            continue
        nxt = next((r for r in segments
                    if abs(float(r.get("start") or 0.0) - float(gap["until"])) < 0.01), None)
        # THE CONTROL. The window also covers text the main pass already published, and the
        # clip must reproduce it. If this decode cannot get right what is already known, its
        # version of the unknown part is not evidence — and publishing it would put words in
        # the host's mouth, which is worse than the missing opening this pass exists to fix.
        if not _control_agrees(words, gap, (nxt or {}).get("text") or ""):
            info["rejected_control"] += 1
            info["empty"].append([gap["start"], gap["until"]])
            continue
        prev_end = max((float(r.get("end") or 0.0) for r in segments
                        if float(r.get("end") or 0.0) <= float(gap["start"]) + 0.01), default=0.0)
        keep = keep_recovered(words, gap, settings, (nxt or {}).get("text") or "", prev_end)
        if not keep:
            # NOTHING is said in this span, as far as a decode of it can tell. That is the
            # fact `backextend_speech_starts` needs (SPEC-0012 part 2, defect A11): without
            # it the anchor moves the block's start into the span anyway, on the diarizer's
            # word alone, and the reader sees a block beginning 8 s before anyone speaks.
            info["empty"].append([gap["start"], gap["until"]])
            continue
        text = "".join(w[0] for w in keep).strip()
        if not text or is_hallucination(text) or _is_credit(text):
            info["empty"].append([gap["start"], gap["until"]])
            continue
        info["rows"].append({
            "start": round(float(keep[0][1]), 3), "end": round(float(keep[-1][2]), 3),
            "text": text, "confidence": None, "no_speech_prob": 0.0,
            # the editor and every later audit must be able to see which pass wrote this
            "source": "onset_recovery",
        })
        info["n_recovered"] += 1
        info["words"] += len(text.split())
    return info

