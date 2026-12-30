from enum import StrEnum


class ModerationStatus(StrEnum):
    """Content moderation state for a recording (see docs/PRD-v3.md §6.3)."""

    PENDING = "pending"
    CLEAN = "clean"
    # NSFW / hate-speech / rights issue → hidden from public catalog.
    FLAGGED = "flagged"
