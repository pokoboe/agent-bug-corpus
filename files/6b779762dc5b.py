"""Recordings repository (worker side, service-role) — the dedup gate's DB access.

Stages are pure, so the runner uses this to (a) fetch fingerprint-overlap candidates for
`dedup_lookup` and (b) persist fingerprints / link a detected duplicate to its parent.
Service-role per ADR-0005 (worker writes result/state columns). The `fingerprints && F`
overlap query uses the GIN index `recordings_fingerprints_gin`; the unique race-guard
`recordings_first_fp_state_uidx` on `fingerprints[1]` prevents two concurrent live
recordings from claiming the same content.
"""

from datetime import datetime, timezone

from supabase import Client

from shared.enums import RecordingState

_ACTIVE = [RecordingState.PROCESSING.value, RecordingState.COMPLETED.value,
           RecordingState.ORPHANED.value]

# PostgREST puts the `&&` array in the URL — a full long-file fingerprint (hundreds of
# window hashes) overflows it (HTTP 414). Probe with a bounded, evenly-spread subset to
# DISCOVER candidates cheaply; dedup_lookup then scores against the FULL arrays.
_MAX_PROBE = 64


def _probe(fingerprints: list[str]) -> list[str]:
    if len(fingerprints) <= _MAX_PROBE + 1:
        return fingerprints
    glob, windows = fingerprints[:1], fingerprints[1:]
    step = len(windows) / _MAX_PROBE
    return glob + [windows[int(i * step)] for i in range(_MAX_PROBE)]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RecordingsRepository:
    def __init__(self, client: Client) -> None:
        self._client = client

    def find_fp_candidates(self, fingerprints: list[str], exclude_id: str) -> list[dict]:
        """Active recordings whose fingerprints array overlaps `fingerprints` (GIN `&&`),
        excluding the recording being processed. Returns id + fingerprints + duration."""
        if not fingerprints:
            return []
        resp = (
            self._client.table("recordings")
            .select("id, fingerprints, duration_sec, state")
            .overlaps("fingerprints", _probe(fingerprints))
            .in_("state", _ACTIVE)
            .neq("id", exclude_id)
            .execute()
        )
        return resp.data or []

    def update_recording(self, recording_id: str, fields: dict) -> None:
        """Patch arbitrary recording columns (e.g. title/metadata from embedded tags)."""
        self._client.table("recordings").update(
            {**fields, "updated_at": _now()}
        ).eq("id", recording_id).execute()

    def set_fingerprints(self, recording_id: str, fingerprints: list[str]) -> None:
        self._client.table("recordings").update(
            {"fingerprints": fingerprints, "updated_at": _now()}
        ).eq("id", recording_id).execute()

    def mark_duplicate(self, recording_id: str, parent_id: str) -> None:
        """Link a detected duplicate to its parent and complete it (no transcription)."""
        self._client.table("recordings").update(
            {
                "parent_recording_id": parent_id,
                "state": RecordingState.COMPLETED.value,
                "updated_at": _now(),
            }
        ).eq("id", recording_id).execute()
