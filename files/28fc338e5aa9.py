"""Public read models for the encyclopedic catalog.

These DTOs are what the backend serializes to clients. They deliberately
OMIT internal-only columns so biometric / index / provenance-raw data can
never leak through a forgotten projection (RLS is row-level, not column-level
— see docs/PRD-v3.md §6.4):

  * Host         — NO `centroid` (mean voice embedding, GDPR Art.9 biometric).
  * Recording    — NO `fingerprints` (internal dedup / anti-timing data).
  * TranscriptSegment — NO `tsv_ru/tsv_en/tsv_es` (search index internals).
  * Track        — NO `provider_payload` (raw third-party blob).
  * speaker_embeddings has NO DTO at all — it is internal-only.
"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from shared.enums import (
    JobStatus,
    ModerationStatus,
    RecordingSource,
    RecordingState,
    StageName,
    StageStatus,
)

# Wiki-style merge lifecycle for editorial entities (see docs/PRD-v3.md §8.3a).
EntityStatus = Literal["active", "merged", "rejected"]


# =============================================================================
# Editorial hierarchy: stations -> shows -> episodes -> recordings
# =============================================================================


class Station(BaseModel):
    id: UUID
    name: str
    slug: str
    country: str | None = None
    description: str | None = None
    status: EntityStatus = "active"
    merged_into_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class Show(BaseModel):
    id: UUID
    station_id: UUID | None = None
    name: str
    slug: str
    description: str | None = None
    status: EntityStatus = "active"
    merged_into_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class Episode(BaseModel):
    id: UUID
    show_id: UUID | None = None
    title: str | None = None
    aired_at: datetime | None = None
    description: str | None = None
    created_at: datetime
    updated_at: datetime


class Host(BaseModel):
    """Speaker identity. NO `centroid` — biometric data is internal-only."""

    id: UUID
    name: str
    slug: str
    bio: str | None = None
    status: EntityStatus = "active"
    merged_into_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


# =============================================================================
# Recordings & results
# =============================================================================


class EmbeddedMetadata(BaseModel):
    """Tags read from the uploaded audio file (ID3 / Vorbis / MP4) by the worker at
    processing time (#5b). Freeform across formats; absent fields stay None."""

    title: str | None = None
    artist: str | None = None
    album: str | None = None
    album_artist: str | None = None
    date: str | None = None
    genre: str | None = None
    track: str | None = None
    duration_sec: float | None = None
    codec: str | None = None


class Recording(BaseModel):
    """Shared physical content. NO `fingerprints` — internal dedup data."""

    id: UUID
    episode_id: UUID | None = None
    title: str | None = None
    duration_sec: float | None = None
    language: str | None = None
    state: RecordingState
    moderation_status: ModerationStatus
    parent_recording_id: UUID | None = None
    # SPEC-0016 D1: 256 normalised loudness values (0..1) for covers and the show-page scale;
    # derived, None until computed.
    loudness: list[float] | None = None
    # Embedded audio tags read from the file by the worker (#5b); '{}' until processed.
    metadata: EmbeddedMetadata = Field(default_factory=EmbeddedMetadata)
    # Synthesis output (M1, ADR-0015): the readable article (refined prose) + a short
    # summary. The article is the PRIMARY product surface; null until synthesis runs.
    article: str | None = None
    summary: str | None = None
    # Mandatory attribution / provenance (see docs/PRD-v3.md §6.6).
    source: RecordingSource
    source_url: str | None = None
    license_info: str | None = None
    attribution: str | None = None
    crawl_timestamp: datetime | None = None
    created_at: datetime
    updated_at: datetime


class Speaker(BaseModel):
    """Per-recording diarization label. `host_id` set only after human verification."""

    id: UUID
    recording_id: UUID
    host_id: UUID | None = None
    label: str
    display_name: str | None = None
    created_at: datetime
    updated_at: datetime


class TranscriptSegment(BaseModel):
    """Timestamped transcript segment. NO `tsv_*` columns (search internals)."""

    id: UUID
    recording_id: UUID
    speaker_id: UUID | None = None
    start_sec: float
    end_sec: float
    content: str
    # Per-word karaoke timing: [{"w": str, "start": float, "end": float}, ...]
    words: list[dict[str, Any]] = []
    confidence: float | None = None
    no_speech_prob: float | None = None
    # ADR-0025 L2 + NEW-4: host_speech | sung_lyrics | station_id | ambient | insert_news |
    # insert_promo (non-destructive — the row stays; the reading view filters on it).
    # Heuristic at finalize, refined by the LLM; insert_* = station furniture (bulletins/promos).
    segment_type: str = "host_speech"
    created_at: datetime


class ProposedIdentity(BaseModel):
    """An unconfirmed track identity proposed by the announcement recognizer (Phase A) —
    surfaced to the editor for one-click confirm; never applied to the public page."""

    artist: str | None = None
    title: str | None = None
    mbid: str | None = None
    album: str | None = None
    source: str | None = None


class TrackLink(BaseModel):
    """One place a track can be heard (SPEC-0026): a service, an https URL, and whether it
    opens the track itself or a search for it."""

    service: Literal["shazam", "apple_music", "spotify"]
    url: str
    kind: Literal["track", "search"]


class Track(BaseModel):
    """Recognized music segment. NO `provider_payload` (raw provider blob)."""

    id: UUID
    recording_id: UUID
    start_sec: float
    end_sec: float
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    # Record label (moderator-supplied via the studio's MusicBrainz search; the machine
    # tracklist has none — Shazam exposes no label).
    label: str | None = None
    isrc: str | None = None
    # Canonical MusicBrainz recording id (ADR-0018) — the M3 wiki's music node.
    mbid: UUID | None = None
    # Canonical artist link (M3a, ADR-0019); slug feeds the tracklist's wiki link.
    artist_id: UUID | None = None
    artist_mbid: str | None = None  # SPEC-0018: the canon artist's MusicBrainz id
    artist_slug: str | None = None
    confidence: float | None = None
    provider: str | None = None
    # Album art (2026-07-19): Shazam coverart URL extracted at finalize (backfilled from
    # provider_payload for older rows). Rendered as a small square in tracklists; the
    # blob itself stays out of the contract.
    cover_url: str | None = None
    # ADR-0025 L3: [0,1] confidence this track's start is a real new-song boundary. The
    # read-layer merge joins consecutive same-title tracks only across a LOW-confidence
    # boundary; a high-confidence one (host announced mid-track) keeps them split.
    boundary_confidence: float | None = None
    # ADR-0026 L5: True when a moderator override set this track's artist/title at read time
    # (the human layer). Lets the UI badge the track as human-verified.
    overridden: bool = False
    # The override row's key (original machine start) when overridden — so the studio re-edits
    # the same row even after the displayed start_sec shows a moved boundary.
    override_key: float | None = None
    # Phase A (announcement recognizer): a machine-PROPOSED identity for an unrecognized track,
    # NOT applied to the public artist/title — surfaced to the editor for one-click confirm.
    # Editor-only (RLS hides 'proposed' overrides from anon); never present on the public page.
    proposed: ProposedIdentity | None = None
    # SPEC-0026: where the track can be heard — derived from the stored Shazam answer at read
    # time (backend/app/services/track_links.py); the blob itself never leaves the backend.
    links: list[TrackLink] = []
    created_at: datetime


class TrackOverride(BaseModel):
    """A moderator's track-identity correction (ADR-0026 L5). Keyed by the track's time
    window so it survives a re-run that regenerates `tracks`. `confirmed` shows the
    artist/title/album/label/mbid (and moved boundaries); `rejected` hides the track."""

    id: UUID
    recording_id: UUID
    start_sec: float
    end_sec: float
    artist: str | None = None
    title: str | None = None
    album: str | None = None
    label: str | None = None
    mbid: UUID | None = None
    # Moved track boundaries (Moderation Studio waveform editor); NULL = machine boundary.
    start_override: float | None = None
    end_override: float | None = None
    status: Literal["confirmed", "rejected"] = "confirmed"
    created_at: datetime


class ReadingOverride(BaseModel):
    """A moderator's speech-block correction (Moderation Studio). The speech-side mirror of
    `TrackOverride`: keyed by the block's time window, applied at read time by the fusion
    engine. `text` corrects the recognized speech; `start_override`/`end_override` move the
    block boundary (waveform editor); `rejected` hides a mis-segmented block."""

    id: UUID
    recording_id: UUID
    start_sec: float
    end_sec: float
    text: str | None = None
    start_override: float | None = None
    end_override: float | None = None
    status: Literal["confirmed", "rejected"] = "confirmed"
    created_at: datetime


class ModerationEdit(BaseModel):
    """One append-only entry of the moderation journal — the training signal. Records a
    single corrected field (machine value -> human value) at a time window, so the pipeline
    can be tuned against real human ground truth (`tooling/export_edits.py`)."""

    id: UUID
    recording_id: UUID
    target_kind: Literal[
        "speech_text", "speech_timing", "track_identity", "track_timing", "text_anchor"
    ]
    start_sec: float
    end_sec: float
    field: str
    machine_value: Any | None = None
    human_value: Any | None = None
    created_by: UUID | None = None
    note: str | None = None
    created_at: datetime


# =============================================================================
# Entity layer (M2, ADR-0016 §4-5) — public read models for mention links
# =============================================================================


class TopicLink(BaseModel):
    """A topic linked to a recording (LLM-extracted, code-canonicalized)."""

    id: UUID
    topic_id: UUID
    name: str
    slug: str
    status: Literal["proposed", "confirmed", "rejected"] = "confirmed"
    # Canonical-match trigram sim [0,1] (1.0 exact-slug, NULL freshly created). Editor-only signal.
    confidence: float | None = None


class PersonMention(BaseModel):
    """A person mentioned in a recording. `host_id`/`host_name` are set when the
    mention is linked to a canonical host — auto-PROPOSED by trigram, but only a
    moderator confirmation flips `status` to 'confirmed' (never auto-merged)."""

    id: UUID
    name: str
    role: Literal["host", "guest", "mentioned"] | None = None
    host_id: UUID | None = None
    host_name: str | None = None
    host_slug: str | None = None  # feeds the chip's wiki link (M3a)
    status: Literal["proposed", "confirmed", "rejected"] = "proposed"
    # Host-match trigram sim [0,1] (NULL when no canonical host proposed). Editor-only signal.
    confidence: float | None = None


class ArtistMentionLink(BaseModel):
    """A band/artist NAMED IN SPEECH (ADR-0036 §2) — GLiNER-proposed, resolved against
    the EXISTING artists canon only (speech never creates canon). Public visibility is
    stricter than topics/people: anon sees CONFIRMED mentions only (RLS); proposed rows
    are an editor-only moderation surface."""

    id: UUID
    name: str
    artist_id: UUID | None = None
    artist_name: str | None = None
    artist_slug: str | None = None  # feeds the chip's wiki link
    mbid: UUID | None = None
    status: Literal["proposed", "confirmed", "rejected"] = "proposed"
    # Canon-match trigram sim [0,1] (1.0 exact-slug, NULL unmatched). Editor-only signal.
    confidence: float | None = None


# =============================================================================
# Aggregate read model — the recording detail page (tracklist + text + voices)
# =============================================================================


class EntityAnchor(BaseModel):
    """One proper-noun occurrence inside a reading block's text (ADR-0033 Phase 3).

    Computed at READ TIME by surface-form matching against the block's final text —
    never persisted — so anchors survive re-synthesis and any text-engine change
    (ADR-0035). `start`/`end` are character offsets into `ReadingBlock.text`;
    `entity_id` is the recording-level link row (recording_people/recording_topics id,
    or the track's artist id for kind='artist').

    **ADR-0044: an anchor renders the RESOLVED name, not the words matched.** `text` is what
    the host was transcribed as saying and `display` is what the archive knows the thing is
    called; a rename or a MusicBrainz link changes `display` on the next read, with nothing
    written to the transcript. The public payload carries anchors for `verified` mentions only
    and never `confidence` — before that gate the pass was editor-only wholesale."""

    start: int
    end: int
    text: str  # the matched surface as it appears in the block (what was SAID; journal)
    # What to RENDER: the entity's resolved name, falling back to `text` when the row has
    # none. Differs from `text` exactly when a human or MusicBrainz knows better.
    display: str = ""
    # A human has confirmed this mention. Drives the workspace's unverified marker, and is
    # the gate for carrying the anchor to an anonymous reader at all.
    verified: bool = False
    # 'artist' = a RECOGNIZED track's artist; 'artist_mention' = a band named in
    # speech only (recording_artist_mentions row, ADR-0036 §2).
    kind: Literal["person", "topic", "artist", "artist_mention"]
    entity_id: UUID
    status: Literal["proposed", "confirmed", "rejected"] = "proposed"
    # Canonical wiki presence: slug of the linked host/topic/artist page (None = no
    # canonical yet — e.g. an unlinked person mention) + the canonical row id (the
    # popover's uniqueness lookup: hosts/topics/artists id, NOT the link row).
    slug: str | None = None
    canonical_id: UUID | None = None
    # Match confidence of the canonical link (trigram sim, ADR-0033 Phase 1).
    confidence: float | None = None
    # MusicBrainz id when the canonical carries one (track artists, and — Phase 4 —
    # a person mention linked to an artists-canon row).
    mbid: UUID | None = None
    # Phase 4 (person anchors only): the GLiNER zero-shot musician hint (orders the
    # MB-match offer in the popover) + the linked artists-canon row and its wiki slug.
    musician: bool = False
    artist_id: UUID | None = None
    artist_slug: str | None = None


class ReadingBlock(BaseModel):
    """One block of the timecoded reading view (ADR-0021) — the product page text.

    `kind='speech'`: cleaned prose for one speaker turn / navigation span, `speaker`
    is a 1-based ordinal (null when the show has a single voice). `kind='music'`: an
    inline track marker; `track_id` resolves into `tracks` for the wiki link.
    """

    t: float  # start, seconds
    end: float
    kind: Literal["speech", "music"]
    speaker: int | None = None
    text: str | None = None
    track_id: UUID | None = None
    artist: str | None = None
    title: str | None = None
    # ADR-0025 L2 + NEW-4 (speech blocks): host_speech | sung_lyrics | station_id | ambient |
    # insert_news | insert_promo. The frontend hides non-host types by default (toggle
    # reveals; inserts render as a collapsed labeled block); the block is never dropped.
    segment_type: str | None = None
    # True when a moderator override set this block's text/timing at read time (studio L5);
    # lets the studio/public page badge the block as human-corrected.
    overridden: bool = False
    # The override row's key (original machine start) when overridden — so the studio re-edits
    # the same row even after the displayed start now shows a moved boundary.
    override_key: float | None = None
    # ADR-0040 (EDITOR-ONLY, stripped for anon): the same text with canonical names the
    # pipeline recovered from this recording's tracklist/canon ("Пичес" -> "Peaches").
    # A suggestion, never applied — one click in the studio confirms it into the override.
    proposed_text: str | None = None
    # Observability (editor-only surfacing, ADR-0033): per-block recognition confidence so the
    # moderation view can flag weak spots. Speech: `confidence` = mean ASR confidence of the
    # overlapping verbatim segments, `no_speech_prob` = their max (present only when the caller
    # can see segments — RLS empties them for the public). Music: `boundary_confidence` = the
    # track's start-boundary confidence. The public reading view never renders these.
    confidence: float | None = None
    no_speech_prob: float | None = None
    boundary_confidence: float | None = None
    # Inline proper-noun anchors (ADR-0033 Phase 3) — editor-only, read-time computed;
    # None/absent on the public payload.
    anchors: list[EntityAnchor] | None = None


class RecordingDetail(BaseModel):
    """Everything the recording detail page needs in one payload.

    Assembled by the backend from `recordings` + its child rows. `reading` is the
    public product text (timecoded cleaned blocks + inline music markers). `segments`
    are the VERBATIM transcript — moderator-only: RLS empties them for anonymous
    readers (ADR-0021), present only under an editor JWT for verification.
    `tracks` is the recognized music tracklist; `topics`/`people` are the M2 entity links.
    """

    recording: Recording
    reading: list[ReadingBlock] = []
    segments: list[TranscriptSegment] = []
    speakers: list[Speaker] = []
    tracks: list[Track] = []
    topics: list[TopicLink] = []
    people: list[PersonMention] = []
    # ADR-0036 §2: bands named in speech (RLS: anon receives confirmed rows only).
    artist_mentions: list[ArtistMentionLink] = []


class StageProgress(BaseModel):
    """One pipeline stage's status + timing for the processing view. Telemetry only —
    no transcript/track data, no metrics, no PII."""

    name: StageName
    status: StageStatus
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RecordingProgress(BaseModel):
    """Live processing progress for a recording (drives the `StageStepper`).

    Returned by `GET /recordings/{id}/progress`; owner/editor-scoped via RLS. Carries
    only the job status + per-stage statuses — the frontend maps these onto the
    friendly StageStepper steps. Result rows appear only once `job_status=completed`.
    """

    recording_id: UUID
    # ADR-0037: lets the workspace retry a failed job in place (was dashboard-only).
    job_id: UUID | None = None
    job_status: JobStatus
    started_at: datetime | None = None
    stages: list[StageProgress] = []
