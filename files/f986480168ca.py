from enum import StrEnum


class RecordingState(StrEnum):
    """Lifecycle of a shared physical recording (see docs/PRD-v3.md §6.2)."""

    CREATED = "created"
    PROCESSING = "processing"
    COMPLETED = "completed"
    # No live attachment / source gone; binaries purge-scheduled.
    ORPHANED = "orphaned"
    # Removed by rights-holder / admin. Terminal for public; blocks re-ingest.
    TAKEDOWN = "takedown"
    # Binaries deleted; metadata may remain for audit / takedown enforcement.
    PURGED = "purged"


# States that participate in dedup matching.
ACTIVE_STATES = frozenset(
    {RecordingState.PROCESSING, RecordingState.COMPLETED, RecordingState.ORPHANED}
)
