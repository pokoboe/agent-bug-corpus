"""Pipeline-stages repository (worker side) — PostgREST only.

One row per (job_id, stage_name); the unique index pipeline_stages_job_name_uidx
makes get_or_create idempotent across worker restarts. Status transitions here
are what drive Realtime progress and the job_events audit log (via triggers).
"""

from datetime import datetime, timezone
from uuid import UUID

from supabase import Client

from shared.contracts.pipeline import PipelineStage
from shared.enums import StageName, StageStatus


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StagesRepository:
    TABLE = "pipeline_stages"

    def __init__(self, client: Client) -> None:
        self._client = client

    def get_or_create(self, job_id: UUID | str, name: StageName) -> PipelineStage:
        existing = (
            self._client.table(self.TABLE)
            .select("*")
            .eq("job_id", str(job_id))
            .eq("name", name.value)
            .limit(1)
            .execute()
        )
        if existing.data:
            return PipelineStage.model_validate(existing.data[0])

        created = (
            self._client.table(self.TABLE)
            .insert(
                {
                    "job_id": str(job_id),
                    "name": name.value,
                    "status": StageStatus.PENDING.value,
                }
            )
            .execute()
        )
        return PipelineStage.model_validate(created.data[0])

    def get_segmentation(self, job_id: UUID | str) -> dict | None:
        """The boundaries the music stage recorded for this job, or None if it recorded none.

        None is a real answer, not an error: the stage returns no `segmentation` key when it
        ran no segmenter (music disabled, no audio, or tracks reused from a previous run). A
        caller must not read that as "no music" — it means "this run did not decide".

        Narrow select: `data` on this table also carries every Shazam probe match, and the
        whole point of a boundary reader is to not drag that along.
        """
        rows = (
            self._client.table(self.TABLE)
            .select("data")
            .eq("job_id", str(job_id))
            .eq("name", StageName.MUSIC_RECOGNITION.value)
            .limit(1)
            .execute()
            .data
            or []
        )
        return ((rows[0].get("data") or {}).get("segmentation") if rows else None) or None

    def mark_running(self, stage_id: UUID | str) -> None:
        (
            self._client.table(self.TABLE)
            .update({"status": StageStatus.RUNNING.value, "started_at": _now()})
            .eq("id", str(stage_id))
            .execute()
        )

    def mark_completed(
        self,
        stage_id: UUID | str,
        *,
        data: dict | None = None,
        metrics: dict | None = None,
        output_artifact_id: UUID | str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        # `started_at`/`finished_at` overrides let the chunk-parallel path record each
        # heavy stage's true COMPUTE window (they overlap in real time, so the default
        # "now()" would make every stage show the whole run's duration).
        patch: dict = {
            "status": StageStatus.COMPLETED.value,
            "error": None,
            "finished_at": finished_at or _now(),
        }
        if started_at is not None:
            patch["started_at"] = started_at
        if data is not None:
            patch["data"] = data
        if metrics is not None:
            patch["metrics"] = metrics
        if output_artifact_id is not None:
            patch["output_artifact_id"] = str(output_artifact_id)
        self._client.table(self.TABLE).update(patch).eq("id", str(stage_id)).execute()

    def mark_failed(
        self, stage_id: UUID | str, error: dict, *, attempts: int
    ) -> None:
        (
            self._client.table(self.TABLE)
            .update(
                {
                    "status": StageStatus.FAILED.value,
                    "error": error,
                    "attempts": attempts,
                    "finished_at": _now(),
                }
            )
            .eq("id", str(stage_id))
            .execute()
        )
