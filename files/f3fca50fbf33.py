"""GPU single-flight guard + VRAM telemetry (M1.1, ADR-0016 §1; cross-process: ADR-0030).

One 6 GB GPU is time-shared between the CTranslate2 Whisper model and the Ollama LLM — they
cannot co-reside. EVERY GPU occupant (an ASR transcribe call; the whole synthesis
unload->LLM->re-warm window) runs under a TWO-LEVEL mutex:

  1. a process-wide ``asyncio.Lock`` — serializes coroutines within one worker
     (worker_max_jobs > 1);
  2. a host-wide ``filelock.FileLock`` — serializes GPU access across ALL worker PROCESSES on the
     host. The system runs more than one worker (ADR-0008 horizontal claim; a duplicate/orphan
     supervisor; the venv worker spawning a 2nd interpreter), and the asyncio.Lock alone does NOT
     serialize separate processes — so two of them would load Whisper concurrently and overcommit
     the 6 GB GPU (Ollama then can't fit; CUDA thrashes; event loops starve and miss heartbeats →
     lease churn). The file lock closes that hole. ``filelock`` releases the OS lock automatically
     when its holder dies, so a crashed worker never wedges the GPU (no TTL/stale-lock cleanup).

``vram_used_mb()`` is best-effort nvidia-smi telemetry (None on CPU-only hosts), used to verify the
lifecycle frees memory and to gate the startup warm-up (a 2nd worker must not also warm Whisper).
"""

import asyncio
import contextlib
import subprocess
import tempfile
import time
from pathlib import Path

from filelock import FileLock

_GPU_LOCK = asyncio.Lock()  # within one worker process (event loop)
# Host-wide GPU lock — a fixed path so every worker process on the machine shares ONE lock.
_GPU_LOCKFILE = Path(tempfile.gettempdir()) / "radiotranscribe-gpu.lock"
# thread_local=False is REQUIRED, not cosmetic: we acquire/release via ``asyncio.to_thread``
# (below), which runs each call on an arbitrary thread-pool thread. filelock's DEFAULT
# (thread_local=True) stores the OS file handle + the reentrancy counter in a THREAD-LOCAL, so a
# release landing on a different pool thread than the acquire sees an empty context, no-ops, and
# the OS lock LEAKS — wedging every later gpu_lock() forever (the GPU goes idle, jobs heartbeat
# but never progress; see the 2026-06-28 wedge). With thread_local=False the handle/counter live
# on the instance, shared across threads, so a cross-thread release frees the lock. SAFE because
# the surrounding ``async with _GPU_LOCK`` serial: the whole acquire->yield->release runs under the
# asyncio.Lock, so the counter only ever goes 0->1->0 within this process — no concurrent FLOCK use.
_GPU_FLOCK = FileLock(str(_GPU_LOCKFILE), thread_local=False)


class GpuHold:
    """What ``gpu_lock()`` yields: how long this caller queued for the GPU (SPEC-0019 §6)."""

    __slots__ = ("waited_s",)

    def __init__(self, waited_s: float) -> None:
        self.waited_s = waited_s


@contextlib.asynccontextmanager
async def gpu_lock():
    """Exclusive GPU access, serialized BOTH within this process (asyncio.Lock) and across every
    worker process on the host (file lock). The blocking filelock acquire/release run off the
    event loop via ``to_thread`` so a worker WAITING for the GPU keeps heart-beating (ADR-0017).

    Usage: ``async with gpu_lock() as hold: ...`` — held for the entire GPU-occupying window (an
    ASR call, or the synthesis unload->LLM->re-warm); ``hold.waited_s`` is the queueing time, which
    no stage row recorded before and which was the largest single cost of three concurrent shows.
    NOT reentrant (the asyncio.Lock would deadlock) — never nest two ``gpu_lock()`` blocks in one
    task."""
    t0 = time.perf_counter()
    async with _GPU_LOCK:
        await asyncio.to_thread(_GPU_FLOCK.acquire)
        try:
            yield GpuHold(round(time.perf_counter() - t0, 3))
        finally:
            await asyncio.to_thread(_GPU_FLOCK.release)


def vram_used_mb() -> int | None:
    """Used VRAM on GPU 0 in MiB via nvidia-smi; None when unavailable."""
    return _query_gpu_mb("memory.used")


def vram_free_mb() -> int | None:
    """Free VRAM on GPU 0 in MiB via nvidia-smi; None when unavailable (ADR-0034).

    WDDM lets CUDA oversubscribe VRAM by silently paging allocations to system RAM,
    which runs the whole pipeline ~6x slower with no error anywhere — so the ONLY
    defense is checking headroom BEFORE loading a model and shouting when it's short.
    """
    return _query_gpu_mb("memory.free")


def _query_gpu_mb(field: str) -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 — telemetry only, never gates behavior
        return None


def vram_holders() -> str:
    """One-line report of every process holding GPU memory (best-effort, for the
    degradation warnings): "pid 123 ollama.exe 4700MiB; pid 456 python.exe [N/A]"."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return "unavailable"
        lines = [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
        return "; ".join(lines) if lines else "none"
    except Exception:  # noqa: BLE001 — telemetry only, never gates behavior
        return "unavailable"
