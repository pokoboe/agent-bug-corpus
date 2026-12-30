"""Jobs repository (worker side) — PostgREST/RPC only.

The atomic claim goes through the `claim_job` Postgres function (FOR UPDATE
SKIP LOCKED); terminal transitions are plain PostgREST updates. No raw SQL.
"""

from datetime import datetime, timezone
from uuid import UUID

from supabase import Client

from shared.contracts.job import Job
from shared.enums import JobStatus


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobsRepository:
    TABLE = "jobs"

    def __init__(self, client: Client) -> None:
        self._client = client

    def claim(self, job_id: UUID | str) -> Job | None:
        """Atomically transition queued/retrying -> running and return the job.

        Returns None when the job was already claimed, is locked by another
        worker, or is not in a claimable state (the RPC returns SQL NULL).
        """
        resp = self._client.rpc("claim_job", {"p_job_id": str(job_id)}).execute()
        row = resp.data
        if isinstance(row, list):
            row = row[0] if row else None
        # A function returning `jobs` NULL surfaces through PostgREST as an
        # all-null object (not JSON null), so detect the unclaimed case by id.
        if not row or row.get("id") is None:
            return None
        return Job.model_validate(row)

    def mark_completed(self, job_id: UUID | str, result: dict) -> None:
        (
            self._client.table(self.TABLE)
            .update(
                {
                    "status": JobStatus.COMPLETED.value,
                    "result": result,
                    "error": None,
                    "finished_at": _now(),
                }
            )
            .eq("id", str(job_id))
            .execute()
        )

    def mark_failed(self, job_id: UUID | str, error: dict, *, retry: bool) -> None:
        """Mark a job failed, or 'retrying' when attempts remain.

        'retrying' jobs are re-enqueued by the recovery cron (`requeue_stuck_jobs`,
        ADR-0017); `claim_job` accepts them and bumps `attempts`.
        """
        patch: dict = {
            "status": (JobStatus.RETRYING if retry else JobStatus.FAILED).value,
            "error": error,
        }
        if not retry:
            patch["finished_at"] = _now()
        self._client.table(self.TABLE).update(patch).eq("id", str(job_id)).execute()

    # --- Lease / recovery (P1+P2, ADR-0017) -------------------------------------

    def heartbeat(self, job_id: UUID | str) -> None:
        """Extend the running job's lease. The `touch_updated_at` trigger overwrites
        the value with DB `now()`, so lease timestamps are DB-clock. The status guard
        means a job already flipped by the recovery cron stops being extendable —
        a zombie worker cannot re-acquire a lease it lost."""
        (
            self._client.table(self.TABLE)
            .update({"updated_at": _now()})
            .eq("id", str(job_id))
            .eq("status", JobStatus.RUNNING.value)
            .execute()
        )

    def list_by_status(self, status: JobStatus, limit: int = 100) -> list[dict]:
        """Minimal rows for the recovery cron sweeps."""
        return (
            self._client.table(self.TABLE)
            .select("id, attempts, max_attempts, updated_at")
            .eq("status", status.value)
            .limit(limit)
            .execute()
            .data
            or []
        )

    def flip_stale(self, job_id: UUID | str, *, to_failed: bool, threshold_iso: str) -> bool:
        """Take an expired lease: running + no heartbeat since `threshold_iso` ->
        'retrying' (or 'failed' when attempts are exhausted). The repeated
        status/updated_at predicates close the cron's SELECT->UPDATE race: a
        heartbeat landing first makes this update match zero rows. Returns whether
        the flip won."""
        patch: dict = {
            "status": (JobStatus.FAILED if to_failed else JobStatus.RETRYING).value,
            "error": {
                "code": "lease_expired",
                "message": "no worker heartbeat within the lease window",
            },
        }
        if to_failed:
            patch["finished_at"] = _now()
        resp = (
            self._client.table(self.TABLE)
            .update(patch)
            .eq("id", str(job_id))
            .eq("status", JobStatus.RUNNING.value)
            .lt("updated_at", threshold_iso)
            .execute()
        )
        return bool(resp.data)

    def mark_interrupted(self, job_id: UUID | str, error: dict, *, retry: bool) -> None:
        """`mark_failed` semantics guarded by status='running' — used by the
        BaseException net in process_job. arq's shutdown cancellation can land
        AFTER the runner already recorded a terminal state; the guard prevents
        clobbering it back to retrying."""
        patch: dict = {
            "status": (JobStatus.RETRYING if retry else JobStatus.FAILED).value,
            "error": error,
        }
        if not retry:
            patch["finished_at"] = _now()
        (
            self._client.table(self.TABLE)
            .update(patch)
            .eq("id", str(job_id))
            .eq("status", JobStatus.RUNNING.value)
            .execute()
        )
