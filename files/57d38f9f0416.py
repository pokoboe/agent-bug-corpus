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

    def has_results(self, recording_id: str) -> bool:
        """Does this recording already hold a transcript? Finalize refuses to clear a real
        result and replace it with an empty ASR payload — a transient decode miss on a
        PUBLISHED recording used to wipe transcript, tracklist, reading, duration and
        language and report success."""
        resp = (
            self._client.table("transcripts").select("id", count="exact")
            .eq("recording_id", recording_id).limit(1).execute()
        )
        return bool(resp.count)

    def human_speaker_links(self, recording_id: str) -> list[dict]:
        """The moderator-set links this recording's speakers carry, BEFORE they are cleared.

        `speakers.host_id` + `display_name` are the human-verified public host link (set by
        `hosts_repo.link_speaker`). `clear_results` deletes the rows that hold them, so every
        re-finalize silently un-linked every confirmed host. Snapshot them here; the caller
        re-applies only what it can re-verify by voiceprint (a label is NOT a stable key —
        SPEAKER_00.. is assigned in first-appearance order and can point at another voice on
        a re-run, and mis-attaching a host identity is exactly the error not to automate)."""
        return (
            self._client.table("speakers")
            .select("label, display_name, host_id")
            .eq("recording_id", recording_id).not_.is_("host_id", "null")
            .execute().data or []
        )

    def relink_speaker(self, speaker_id: str, host_id: str, display_name: str | None) -> None:
        """Re-apply a human host link to a freshly inserted speaker row."""
        self._client.table("speakers").update(
            {"host_id": host_id, "display_name": display_name}
        ).eq("id", speaker_id).execute()

    def clear_results(self, recording_id: str) -> None:
        """Delete any prior results for a recording so finalize is idempotent
        (safe on retry / re-run). Speakers cascade/set-null on transcripts;
        speaker_embeddings is cleared explicitly first (order-safe, internal-only).

        Also clears `article`/`summary`: they are prose ABOUT the rows being deleted, and
        synthesis may not run afterwards (a downed LLM returns early), which left the public
        page showing last run's article over a transcript that no longer contained it."""
        for table in ("speaker_embeddings", "transcripts", "tracks", "speakers"):
            self._client.table(table).delete().eq("recording_id", recording_id).execute()
        self._client.table("recordings").update(
            {"article": None, "summary": None}
        ).eq("id", recording_id).execute()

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

    def complete_recording(
        self,
        recording_id: str,
        duration_sec: float,
        language: str,
        loudness: list[float] | None = None,
    ) -> None:
        fields = {
            "state": RecordingState.COMPLETED.value,
            "duration_sec": duration_sec,
            "language": language,
            "updated_at": _now(),
        }
        # SPEC-0016 D1: only written when computed — a None never erases a stored envelope.
        if loudness is not None:
            fields["loudness"] = loudness
        (
            self._client.table("recordings")
            .update(fields)
            .eq("id", recording_id)
            .execute()
        )
