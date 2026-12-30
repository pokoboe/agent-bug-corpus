"""source_separation — isolate the vocal stem (Demucs) for speech-over-music.

Runs FIRST in the transcribe pipeline. Demucs (htdemucs) separates the mix and we keep
**vocals**, handed to the runner via `StageOutput.audio_override` — the runner routes the
stem to the SPEECH stages (ASR, diarization, voice_embedding) while music_recognition
keeps the raw mix. This lifts the speech-over-music ceiling the ground-truth eval exposed.

Heavy ML (torch + demucs, GPU) lives in `worker/venv` (ADR-0013) but is run in an
ISOLATED SUBPROCESS (`demucs_subprocess.py`): CTranslate2 (faster-whisper) and PyTorch
ship incompatible cuDNN builds that crash if loaded together on CUDA, so this process
NEVER imports torch — it shells out, exchanging audio via .npy temp files. **Best-effort
& failure-isolated** like music: any error -> `audio_override=None` and the pipeline
transcribes the raw mix, so the job still completes (separation is purely additive).
Demucs needs 44.1 kHz; we decode the source at 44.1 kHz and the subprocess returns the
vocals at the pipeline's 16 kHz mono.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from faster_whisper.audio import decode_audio  # PyAV decode (no CUDA) — safe in-process

from app.core.config import get_settings
from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

_SAMPLE_RATE = 16000
_DEMUCS_SR = 44100
_SUBPROCESS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "demucs_subprocess.py")


def _separate(audio_path: str) -> tuple[np.ndarray | None, dict]:
    """Decode at 44.1 kHz, run Demucs in an isolated subprocess, return 16 kHz vocals."""
    s = get_settings()
    mono44 = decode_audio(audio_path, sampling_rate=_DEMUCS_SR)
    in_npy = tempfile.mktemp(suffix=".rt-ss-in.npy")
    out_npy = tempfile.mktemp(suffix=".rt-ss-out.npy")
    np.save(in_npy, np.ascontiguousarray(mono44).astype("float32"))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, _SUBPROCESS, in_npy, out_npy,
             s.source_separation_device, str(s.source_separation_overlap),
             s.source_separation_model],
            capture_output=True, text=True, timeout=s.source_separation_timeout_s,
        )
        if proc.returncode != 0 or not os.path.exists(out_npy):
            raise RuntimeError(
                f"demucs subprocess rc={proc.returncode}: {(proc.stderr or '')[-300:]}")
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
        samples = np.load(out_npy)
        metrics["wall_s"] = round(time.perf_counter() - t0, 3)
        return np.ascontiguousarray(samples), metrics
    finally:
        for f in (in_npy, out_npy):
            try:
                os.remove(f)
            except OSError:
                pass


class SourceSeparation(Stage):
    name = StageName.SOURCE_SEPARATION
    requires_gpu = True

    async def run(self, stage_input: StageInput) -> StageOutput:
        s = get_settings()
        if not s.source_separation_enabled:
            return StageOutput(data={"separated": False, "reason": "disabled"},
                               metrics={"skipped": True})
        audio_path = stage_input.audio_path
        if not audio_path:
            return StageOutput(data={"separated": False, "reason": "no_audio_path"},
                               metrics={"skipped": True})
        try:
            samples, metrics = await asyncio.to_thread(_separate, audio_path)
        except Exception as exc:  # noqa: BLE001 — additive; never fail the job
            return StageOutput(
                data={"separated": False, "reason": type(exc).__name__},
                metrics={"error": str(exc)[:200]},
            )
        return StageOutput(
            data={"separated": True, "stem": "vocals"},
            metrics=metrics,
            audio_override=samples,
        )
