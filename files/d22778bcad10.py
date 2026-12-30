"""Result-tables repository (worker side, service-role) — writes the domain
output of the transcribe pipeline: speakers, transcripts, tracks, and the
recording completion. Service-role per ADR-0005 (worker may write result tables).
"""

from datetime import datetime, timezone

from shared.enums import RecordingState
from supabase import Client


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultsRepository:
    def __init__(self, client: Client) -> None:
        self._client = client

    def clear_results(self, recording_id: str) -> None:
        """Delete any prior results for a recording so finalize is idempotent
        (safe on retry / re-run). Speakers cascade/set-null on transcripts;
        speaker_embeddings is cleared explicitly first (order-safe, internal-only)."""
        for table in ("speaker_embeddings", "transcripts", "tracks", "speakers"):
            self._client.table(table).delete().eq("recording_id", recording_id).execute()

    def insert_speakers(self, recording_id: str, labels: list[str]) -> dict[str, str]:
        """Insert speaker rows; return a {label: speaker_id} map (robust to row order)."""
        if not labels:
            return {}
        rows = [{"recording_id": recording_id, "label": label} for label in labels]
        resp = self._client.table("speakers").insert(rows).execute()
        return {r["label"]: r["id"] for r in (resp.data or [])}

    def insert_transcripts(self, rows: list[dict]) -> None:
        self._client.table("transcripts").insert(rows).execute()

    def insert_tracks(self, rows: list[dict]) -> list[dict]:
        """Insert tracks; return the inserted rows (with ids) so the reading view can
        reference each music marker by track_id."""
        if not rows:
            return []
        return self._client.table("tracks").insert(rows).execute().data or []

    def insert_speaker_embeddings(self, rows: list[dict]) -> None:
        """Insert per-speaker voice vectors into speaker_embeddings. INTERNAL-ONLY
        (GDPR Art. 9): service_role only, never exposed via any public read path.
        `rows[i]['embedding']` must be a pgvector text literal ('[f1,f2,...]')."""
        if rows:
            self._client.table("speaker_embeddings").insert(rows).execute()

    def set_article(self, recording_id: str, article: str) -> None:
        """Persist the synthesized readable article (M1, ADR-0015). Additive — does not
        change recording state; the runner completes the recording after synthesis."""
        (
            self._client.table("recordings")
            .update({"article": article, "updated_at": _now()})
            .eq("id", recording_id)
            .execute()
        )

    def set_reading(self, recording_id: str, blocks: list[dict]) -> None:
        """Persist the timecoded reading blocks (the product page; ADR-0021). Written
        raw by finalize (so the timecoded view survives an LLM outage), then again with
        cleaned text by synthesis. Strips pipeline-internal keys (`conf`, the P2-C
        reclassifier input; `bleed`, the NEW-6 performance marker; `ident`, the NEW-4
        station-ident block-isolation marker) on a COPY — the raw persist happens
        BEFORE the reclassifier consumes them, so the caller's dicts must keep them."""
        _internal = {"conf", "bleed", "ident"}
        clean = [{k: v for k, v in b.items() if k not in _internal} for b in blocks]
        (
            self._client.table("recordings")
            .update({"reading": clean, "updated_at": _now()})
            .eq("id", recording_id)
            .execute()
        )

    def set_summary(self, recording_id: str, summary: str) -> None:
        """Persist the synthesized conversation summary (M1, ADR-0015)."""
        (
            self._client.table("recordings")
            .update({"summary": summary, "updated_at": _now()})
            .eq("id", recording_id)
            .execute()
        )

    def complete_recording(self, recording_id: str, duration_sec: float, language: str) -> None:
        (
            self._client.table("recordings")
            .update(
                {
                    "state": RecordingState.COMPLETED.value,
                    "duration_sec": duration_sec,
                    "language": language,
                    "updated_at": _now(),
                }
            )
            .eq("id", recording_id)
            .execute()
        )
