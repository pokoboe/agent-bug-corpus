"""arq worker entry point.

Run from the repo root so both `app.*` and `shared.*` import cleanly
(`worker/venv` carries faster-whisper; `worker;.` puts the worker pkg + repo root
on the path):

    PYTHONPATH=worker;. worker/venv/Scripts/python -m arq app.main.WorkerSettings

The worker is thin: claim the job (atomic, DB-authoritative), refuse unknown
payload versions, then run its pipeline. Redis/arq only carries the wake-up
signal — a Postgres NOTIFY 'job_queued' is the belt-and-suspenders path.
"""

import asyncio
import sys

from arq import cron
from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.supabase import get_service_client
from app.pipeline import PIPELINES, build_registry
from app.pipeline.runner import PipelineRunner
from app.repositories.jobs_repo import JobsRepository
from shared.contracts.job import CURRENT_PAYLOAD_VERSION

# Must match the name the backend/crawler enqueue (app.core.queue.PROCESS_JOB_TASK).
PROCESS_JOB_TASK = "process_job"


def _retry_backoff_s(attempts: int) -> float:
    """Exponential delay before a 'retrying' job may be re-enqueued (P1): grows with attempts and
    is capped, so 3 fast retries can't burn through a transient outage in a couple of minutes."""
    s = get_settings()
    return float(min(s.job_retry_base_s * (s.job_retry_factor ** max(0, attempts - 1)),
                     s.job_retry_cap_s))


def _retry_due(row: dict, now) -> bool:
    """True when a 'retrying' job's backoff (measured from its last attempt = `updated_at`) has
    elapsed. An unparseable timestamp re-enqueues immediately (never get wedged)."""
    from datetime import datetime
    try:
        last = datetime.fromisoformat((row.get("updated_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return True
    return (now - last).total_seconds() >= _retry_backoff_s(int(row.get("attempts") or 0))


async def process_job(ctx: dict, job_id: str) -> None:
    """arq task: claim and execute one job by id."""
    client = ctx["supabase"]
    jobs = JobsRepository(client)

    job = jobs.claim(job_id)
    if job is None:
        # Already claimed by another worker, locked, or not claimable. No-op.
        return

    if job.payload_version != CURRENT_PAYLOAD_VERSION:
        jobs.mark_failed(
            job.id,
            {
                "code": "unsupported_payload_version",
                "message": f"payload_version {job.payload_version} is not supported "
                f"(worker expects {CURRENT_PAYLOAD_VERSION})",
            },
            retry=False,
        )
        return

    try:
        await ctx["runner"].run(job)
    except BaseException as exc:
        # Safety net (P2, ADR-0017): arq's job_timeout / graceful stop raise
        # CancelledError (a BaseException) — without this the DB row stays 'running'
        # forever. mark_interrupted is status-guarded so a cancellation landing after
        # a terminal write is a no-op; the recovery cron re-enqueues 'retrying'.
        try:
            jobs.mark_interrupted(
                job.id,
                {"code": "worker_interrupted", "message": type(exc).__name__},
                retry=job.attempts < job.max_attempts,  # attempts already bumped by claim
            )
        except Exception:  # noqa: BLE001 — DB down mid-shutdown: the lease flip covers it
            pass
        raise  # re-raise (especially CancelledError) so arq shutdown stays correct


async def startup(ctx: dict) -> None:
    client = get_service_client()
    ctx["supabase"] = client
    ctx["runner"] = PipelineRunner(client, PIPELINES, build_registry())
    if _settings.worker_warm_models:
        await _warm_models()


async def _warm_models() -> None:
    """Pre-load the heavy ML models so the first real job doesn't pay the cold-load.

    Best-effort: a warm-up failure (e.g. no GPU yet) must not stop the worker — the
    stages will lazy-load on demand. Each loader caches at module level.

    VRAM gate (ADR-0030): skip the warm-up when the GPU already has models resident (another
    worker process holds it) — N workers must not each warm a 3 GB Whisper onto one 6 GB GPU.
    The first worker to start warms; the rest lazy-load behind the cross-process gpu_lock.
    """
    import asyncio

    from app.core.gpu import vram_used_mb
    from app.pipeline.stages.asr import _get_model
    from app.pipeline.stages.diarization import _get_diarizer

    used = vram_used_mb()
    if used is not None and used > _settings.gpu_warm_skip_used_mb:
        print(f"warm-up: skipped — GPU already has {used} MiB in use "
              f"(>{_settings.gpu_warm_skip_used_mb}); another worker holds it, will lazy-load")
        return

    for label, loader in (("whisper", _get_model), ("diarizer", _get_diarizer)):
        try:
            await asyncio.to_thread(loader)
        except Exception as exc:  # noqa: BLE001 — warm-up is best-effort
            print(f"warm-up: {label} skipped ({type(exc).__name__})")


async def requeue_stuck_jobs(ctx: dict) -> None:
    """Recovery sweep (cron, v2 — ADR-0017). Three passes:

    1. Flip `running` jobs whose lease expired (no heartbeat for > job_lease_s) to
       `retrying` — or `failed` when attempts are exhausted. Catches wedged/killed
       workers; the conditional UPDATE loses to a concurrent heartbeat, so a live
       job is never stolen.
    2. Re-enqueue every `retrying` job (stage failures + interrupted + flipped) —
       `claim_job` accepts 'retrying' and bumps attempts, so loops terminate.
    3. Re-enqueue every `queued` job (lost Redis wake-up — the original sweep).

    Safe to re-enqueue freely: `claim_job` (FOR UPDATE SKIP LOCKED) guarantees a
    single executor. Authoritative state lives in Supabase."""
    from datetime import datetime, timedelta, timezone

    from shared.enums import JobStatus

    jobs = JobsRepository(ctx["supabase"])

    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_settings.job_lease_s)
    threshold = cutoff.isoformat()
    flipped = 0
    for row in jobs.list_by_status(JobStatus.RUNNING):
        try:
            beat = datetime.fromisoformat((row.get("updated_at") or "").replace("Z", "+00:00"))
        except ValueError:
            continue
        if beat >= cutoff:
            continue  # lease still fresh
        exhausted = int(row["attempts"]) >= int(row["max_attempts"])
        if jobs.flip_stale(row["id"], to_failed=exhausted, threshold_iso=threshold):
            flipped += 1
    if flipped:
        print(f"recovery: flipped {flipped} lease-expired running job(s)")

    retrying = jobs.list_by_status(JobStatus.RETRYING)
    now = datetime.now(timezone.utc)
    due = [r for r in retrying if _retry_due(r, now)]  # backoff-gated (P1)
    for r in due:
        await ctx["redis"].enqueue_job(PROCESS_JOB_TASK, r["id"])
    if retrying:
        print(f"recovery: re-enqueued {len(due)}/{len(retrying)} retrying job(s) (backoff-gated)")

    queued = jobs.list_by_status(JobStatus.QUEUED)
    for r in queued:
        await ctx["redis"].enqueue_job(PROCESS_JOB_TASK, r["id"])
    if queued:
        print(f"recovery: re-enqueued {len(queued)} stuck queued job(s)")


async def shutdown(ctx: dict) -> None:  # noqa: D401 — symmetry / future cleanup hook
    return None


_settings = get_settings()

# Loop fix (ADR-0031): on Windows the default ProactorEventLoop corrupts ("WinError 10038, not a
# socket") when an aiohttp connection is aborted mid-flight (Shazam throttle → WinError 10053).
# SelectorEventLoop is robust to that. SAFE here: our only subprocess (Demucs) uses sync
# subprocess.run, not asyncio.create_subprocess_*. Set WORKER_SELECTOR_EVENT_LOOP=false to revert.
if sys.platform == "win32" and _settings.worker_selector_event_loop:
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class WorkerSettings:
    """arq worker configuration (referenced as `app.main.WorkerSettings`)."""

    functions = [process_job]
    cron_jobs = [cron(requeue_stuck_jobs, minute=set(range(0, 60, 3)), run_at_startup=True)]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(_settings.redis_url)
    max_jobs = _settings.worker_max_jobs
    job_timeout = _settings.worker_job_timeout_seconds
