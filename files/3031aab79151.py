"""Public wiki read models (M3a, ADR-0019) — the anonymous catalog surfaces.

Served by `/api/v1/public/*` with NO auth: the anon-key Supabase client + RLS are the
authorization (published recordings, active entities, non-rejected links only).
Internal-only data (embeddings, fingerprints, provider blobs) never appears here.
"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

# =============================================================================
# Homepage (S1) — live archive credibility + the featured spread
# =============================================================================


class ArchiveStats(BaseModel):
    """The Discogs move: the database speaks in numbers."""

    shows: int = 0
    hours: float = 0.0
    tracks: int = 0
    artists: int = 0
    topics: int = 0


class FeaturedChip(BaseModel):
    kind: Literal["topic", "artist"]
    name: str
    slug: str


class FeaturedShow(BaseModel):
    """The latest published show WITH an article — the homepage editorial spread."""

    id: UUID
    title: str | None = None
    created_at: datetime
    duration_sec: float | None = None
    language: str | None = None
    track_count: int = 0
    summary: str | None = None
    excerpt: str | None = None  # first ~paragraphs of the article, server-trimmed
    chips: list[FeaturedChip] = Field(default_factory=list)


# =============================================================================
# Archive ledger (S4)
# =============================================================================


class ArchiveItem(BaseModel):
    id: UUID
    title: str | None = None
    duration_sec: float | None = None
    language: str | None = None
    created_at: datetime
    track_count: int = 0
    topic_count: int = 0


class ArchivePage(BaseModel):
    items: list[ArchiveItem] = Field(default_factory=list)
    page: int = 1
    page_size: int = 25
    total: int = 0


class EntityIndexItem(BaseModel):
    id: UUID
    name: str
    slug: str
    recording_count: int = 0
    # Phase-2 (ADR-0029): artist/host image for the matrix tile; null -> monogram fallback.
    # Rendered monochrome (duotone) on the public page.
    image_url: str | None = None


class EntityIndex(BaseModel):
    kind: Literal["artists", "topics", "hosts"]
    items: list[EntityIndexItem] = Field(default_factory=list)


# =============================================================================
# Entity pages (S6)
# =============================================================================


class EntityRef(BaseModel):
    id: UUID
    name: str
    slug: str
    mbid: UUID | None = None  # artists only (reserved enrichment, ADR-0019)
    image_url: str | None = None  # artists/hosts (Phase-2, ADR-0029); duotone on the page


class TrackContext(BaseModel):
    """An artist's track inside one show (the per-recording context column)."""

    title: str | None = None
    start_sec: float


class EntityRecordingRef(BaseModel):
    id: UUID
    title: str | None = None
    created_at: datetime
    duration_sec: float | None = None
    # Flavor context: artist -> their tracks; topic -> surface forms; host -> role.
    tracks: list[TrackContext] = Field(default_factory=list)
    surface_forms: list[str] = Field(default_factory=list)
    role: str | None = None


class ArtistPage(BaseModel):
    artist: EntityRef
    recordings: list[EntityRecordingRef] = Field(default_factory=list)


class TopicPage(BaseModel):
    topic: EntityRef
    recordings: list[EntityRecordingRef] = Field(default_factory=list)


class HostPage(BaseModel):
    """Voice-verified and text-mention links are NEVER blended (ADR-0007/0019)."""

    host: EntityRef
    voice_recordings: list[EntityRecordingRef] = Field(default_factory=list)
    mentioned_in: list[EntityRecordingRef] = Field(default_factory=list)


# =============================================================================
# Search (M3b) — one query, grouped across entity types (the wiki's front door)
# =============================================================================


class SearchEntityHit(BaseModel):
    id: UUID
    name: str
    slug: str
    image_url: str | None = None  # artists only (duotone tile)


class SearchRecordingHit(BaseModel):
    id: UUID
    title: str | None = None
    created_at: datetime
    duration_sec: float | None = None
    track_count: int = 0


class SearchResults(BaseModel):
    """Grouped results so one query surfaces the whole wiki — artists, shows, topics, hosts."""

    query: str
    artists: list[SearchEntityHit] = Field(default_factory=list)
    topics: list[SearchEntityHit] = Field(default_factory=list)
    hosts: list[SearchEntityHit] = Field(default_factory=list)
    recordings: list[SearchRecordingHit] = Field(default_factory=list)
    total: int = 0
