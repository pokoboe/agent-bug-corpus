"""Upload / recording-creation request DTOs (manual editor uploads).

Flow: `POST /uploads/sign` (get a one-time signed upload URL into the private
`raw-audio` bucket) → frontend PUTs the file → `POST /recordings` (create the
`recordings` row + a `TRANSCRIBE_BROADCAST` job pointing at the uploaded object).
"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from shared.contracts.pipeline import StageArtifactRef
from shared.enums import ModerationStatus


class SignedUploadRequest(BaseModel):
    filename: str
    content_type: str | None = None
    # ADR-0037: declared size lets the server refuse oversize uploads before any bytes move.
    size_bytes: int | None = None


class SignedUploadResponse(BaseModel):
    bucket: str
    path: str
    token: str
    signed_url: str


class RecordingCreateRequest(BaseModel):
    """Body for POST /recordings — the uploaded artifact + mandatory provenance."""

    source: StageArtifactRef  # the uploaded object in `raw-audio`
    title: str | None = None
    # ADR-0037: True = the editor typed this title (embedded tags must not replace it).
    title_locked: bool = False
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


class SpeakerNameRequest(BaseModel):
    """Body for PATCH /recordings/{id}/speakers/{speaker_id} (SPEC-0017): the name an editor gives
    a voice in THIS show ("Speaker 2" → "Host"). Never a host link — that stays a moderator's
    verified decision in Admin. `None` or blank clears the name."""

    display_name: str | None = Field(default=None, max_length=80)


class ReadingOverrideBatchItem(BaseModel):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    text: str = Field(min_length=1, max_length=20_000)

    @model_validator(mode="after")
    def _window(self) -> "ReadingOverrideBatchItem":
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be after start_sec")
        return self


class ReadingOverrideSnapshot(BaseModel):
    """An override row as it was before a batch — what its Undo writes back."""

    start_sec: float
    end_sec: float
    text: str | None = Field(default=None, max_length=20_000)
    start_override: float | None = None
    end_override: float | None = None
    status: Literal["confirmed", "rejected", "proposed"]


class ReadingOverrideRestore(BaseModel):
    """One key to put back: its previous row, or None = there was no row (delete)."""

    start_sec: float
    row: ReadingOverrideSnapshot | None = None


class ReadingOverrideBatchRequest(BaseModel):
    """Body for POST /recordings/{id}/reading-overrides/batch (SPEC-0017 "Replace everywhere"):
    new CONFIRMED texts for several blocks, written as one statement; `restore` = the Undo, the
    `previous` rows a batch returned (a superseded machine proposal comes back too)."""

    items: list[ReadingOverrideBatchItem] = Field(default_factory=list, max_length=200)
    restore: list[ReadingOverrideRestore] = Field(default_factory=list, max_length=200)


class ReadingOverrideBatchResult(BaseModel):
    saved: int
    restored: int
    previous: list[ReadingOverrideRestore] = Field(default_factory=list)


class MentionCreateRequest(BaseModel):
    """Body for POST /recordings/{id}/mentions (SPEC-0018 N10): the editor marks words in the
    transcript as a name the pipeline missed. `form` = the words as said (what anchors);
    `name` = how to call it (defaults to the form). Creates a PROPOSED mention; the normal
    link / confirm follows."""

    kind: Literal["person", "artist_mention"]
    form: str = Field(min_length=2, max_length=120)
    name: str | None = Field(default=None, max_length=120)


class MentionCreateResult(BaseModel):
    entity_id: UUID
    kind: Literal["person", "artist_mention"]
    name: str


class EntityOverrideRequest(BaseModel):
    """Body for PUT /recordings/{id}/entity-override (ADR-0033 Phase 3) — a moderator's
    inline proper-noun correction from the reading anchors. `entity_id` targets the
    recording-level link row; `start_sec`/`end_sec`/`anchor_text` locate the occurrence
    for the append-only journal (target_kind='text_anchor'). `rename` applies to person
    mentions only — a topic's display name is CANONICAL (shared across recordings) and
    is never edited from one recording's view. `link_artist` (ADR-0033 Phase 4,
    person + artist_mention) binds the mention to a MusicBrainz artist: requires `mbid`
    + `name` (the MB artist name); the backend find-or-creates the artists canon row.
    `artist_mention` (ADR-0036 §2) supports every action — a confirm is what makes a
    spoken-band mention public (RLS shows anon confirmed rows only). `artist` (SPEC-0018 N1)
    = a TRACK artist named on air: `confirm` only, `entity_id` = the artists-canon id; it
    records the per-artist verdict SPEC-0003 asked for as a confirmed artist mention."""

    kind: Literal["person", "topic", "artist_mention", "artist"]
    entity_id: UUID
    action: Literal["confirm", "reject", "rename", "link_artist"]
    name: str | None = None  # required for action='rename' and 'link_artist'
    mbid: str | None = None  # required for action='link_artist' (MB artist id)
    start_sec: float
    end_sec: float
    anchor_text: str | None = None


class EntityOverrideResult(BaseModel):
    """Outcome of an entity override — the row's fresh moderation state."""

    entity_id: UUID
    kind: Literal["person", "topic", "artist_mention", "artist"]
    status: Literal["proposed", "confirmed", "rejected"]
    name: str | None = None
    # Phase 4: the artists-canon row the mention is now linked to (link_artist).
    artist_id: UUID | None = None


class EntityBrief(BaseModel):
    """Popover context for one anchor (lazy-loaded): how UNIQUE the canonical is across
    the archive (`recordings` = count of recordings linking it; 0 = no canonical) and
    whether it has a live wiki page (`slug`)."""

    kind: Literal["person", "topic", "artist"]
    recordings: int = 0
    slug: str | None = None


class MbSearchResult(BaseModel):
    """One MusicBrainz search candidate for the studio's tag typeahead (artist / recording /
    release / label). `detail` carries a human disambiguation line (artist credit, country)."""

    type: Literal["artist", "recording", "release", "label"]
    mbid: str
    name: str
    detail: str | None = None
