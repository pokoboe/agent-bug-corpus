"""Chunk-resume store (worker, service-role) for the chunk-parallel transcribe path.

Persists each chunk's ASR / diarization result as it completes so a retried job resumes
from the unfinished chunks instead of redoing the whole file. Internal-only.
"""

from supabase import Client


class ChunkResultsRepository:
    def __init__(self, client: Client) -> None:
        self._client = client

    def load(self, job_id: str) -> dict[tuple[int, str], dict]:
        """Existing chunk results for a job: {(chunk_index, kind): data}."""
        resp = (
            self._client.table("transcribe_chunk_results")
            .select("chunk_index, kind, data")
            .eq("job_id", job_id)
            .execute()
        )
        return {(r["chunk_index"], r["kind"]): r["data"] for r in (resp.data or [])}

    def save(self, job_id: str, index: int, kind: str, start: float, end: float,
             data: dict) -> None:
        self._client.table("transcribe_chunk_results").upsert(
            {
                "job_id": job_id,
                "chunk_index": index,
                "kind": kind,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "data": data,
            },
            on_conflict="job_id,chunk_index,kind",
        ).execute()

    def clear(self, job_id: str) -> None:
        self._client.table("transcribe_chunk_results").delete().eq("job_id", job_id).execute()
