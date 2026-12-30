"""GPU single-flight guard + VRAM telemetry (M1.1, ADR-0016 §1).

One 6 GB GPU is time-shared between the CTranslate2 Whisper model and the Ollama LLM —
they cannot co-reside. Everything that occupies the GPU (an ASR transcribe call; the
whole synthesis unload->LLM->re-warm window) runs under ONE process-wide asyncio lock,
so a concurrent transcribe job can never hit Whisper mid-teardown.

`vram_used_mb()` is best-effort nvidia-smi telemetry (None on CPU-only hosts) used to
verify the lifecycle actually frees memory; it never gates behavior.
"""

import asyncio
import subprocess

_GPU_LOCK = asyncio.Lock()


def gpu_lock() -> asyncio.Lock:
    """The process-wide GPU single-flight lock (one event loop per arq worker)."""
    return _GPU_LOCK


def vram_used_mb() -> int | None:
    """Used VRAM on GPU 0 in MiB via nvidia-smi; None when unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 — telemetry only, never gates behavior
        return None
