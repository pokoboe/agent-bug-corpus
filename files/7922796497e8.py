"""Upload / recording-creation request DTOs (manual editor uploads).

Flow: `POST /uploads/sign` (get a one-time signed upload URL into the private
`raw-audio` bucket) → frontend PUTs the file → `POST /recordings` (create the
`recordings` row + a `TRANSCRIBE_BROADCAST` job pointing at the uploaded object).
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from shared.contracts.pipeline import StageArtifactRef
from shared.enums import ModerationStatus


class SignedUploadRequest(BaseModel):
    filename: str
    content_type: str | None = None


class SignedUploadResponse(BaseModel):
    bucket: str
    path: str
    token: str
    signed_url: str


class RecordingCreateRequest(BaseModel):
    """Body for POST /recordings — the uploaded artifact + mandatory provenance."""

    source: StageArtifactRef  # the uploaded object in `raw-audio`
    title: str | None = None
    # Provenance (mandatory attribution, see docs/PRD-v3.md §6.6).
    source_url: str | None = None
    license_info: str | None = None
    attribution: str | None = None
    # Optional editorial hints.
    station_slug_hint: str | None = None
    show_slug_hint: str | None = None
    aired_at_hint: datetime | None = None
    language_hint: str | None = None
    enable_diarization: bool = True
    enable_music_recognition: bool = True


class RecordingUpdateRequest(BaseModel):
    """Body for PATCH /recordings/{id} — editorial fields the workspace can change
    (title) plus moderation (clean / flag). Only provided fields are updated."""

    title: str | None = None
    moderation_status: ModerationStatus | None = None


class TrackOverrideRequest(BaseModel):
    """Body for PUT /recordings/{id}/track-override (ADR-0026 L5) — a moderator's
    track-identity correction. `start_sec`/`end_sec` are the target track's time window
    (the durable key, overlap-matched on read so it survives a re-transcribe). For a
    `confirmed` override, NULL fields leave the machine value for that field; `rejected`
    hides the track. `start_override`/`end_override` move the track boundary (waveform editor)."""

    start_sec: float
    end_sec: float
    artist: str | None = None
    title: str | None = None
    album: str | None = None
    label: str | None = None
    mbid: str | None = None
    start_override: float | None = None
    end_override: float | None = None
    status: Literal["confirmed", "rejected"] = "confirmed"


class ReadingOverrideRequest(BaseModel):
    """Body for PUT /recordings/{id}/reading-override — a moderator's speech-block
    correction. `start_sec`/`end_sec` are the block's time window (the durable key).
    `text` corrects the recognized speech; `start_override`/`end_override` move the block
    boundary; `rejected` hides a mis-segmented block."""

    start_sec: float
    end_sec: float
    text: str | None = None
    start_override: float | None = None
    end_override: float | None = None
    status: Literal["confirmed", "rejected"] = "confirmed"


class MbSearchResult(BaseModel):
    """One MusicBrainz search candidate for the studio's tag typeahead (artist / recording /
    release / label). `detail` carries a human disambiguation line (artist credit, country)."""

    type: Literal["artist", "recording", "release", "label"]
    mbid: str
    name: str
    detail: str | None = None
