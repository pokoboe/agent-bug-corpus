from enum import StrEnum


class RecordingSource(StrEnum):
    """Who introduced a recording / job into the system."""

    # System crawler over archive-friendly public sources. No human owner.
    CRAWLER = "crawler"
    # Authenticated editor upload.
    MANUAL = "manual"
    # Moderator/admin action.
    MODERATOR = "moderator"
