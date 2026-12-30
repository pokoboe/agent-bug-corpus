from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from shared.contracts.extraction import EntityCandidates
from shared.contracts.pipeline import StageArtifactRef
from shared.enums import JobStatus, JobType, ModerationStatus, RecordingSource

CURRENT_PAYLOAD_VERSION = 1


# =============================================================================
# Job payloads — discriminated on `kind` (mirrors jobs.type)
# =============================================================================
# The worker decodes `jobs.payload` JSONB into the matching model by `kind`.
# `kind` always equals the owning job's `type`; it is duplicated into the
# payload purely so the union can be discriminated without external context.
# =============================================================================


class TranscribeBroadcastPayload(BaseModel):
    """Payload for JobType.TRANSCRIBE_BROADCAST — full pipeline over one recording.

    Used for both editor uploads and crawler-ingested audio. The `recordings`
    row is created (state='processing') before the job is enqueued, so the
    worker attaches results without further coordination. `source` points at
    the raw upload in the `raw-audio` bucket.
    """

    kind: Literal[JobType.TRANSCRIBE_BROADCAST] = JobType.TRANSCRIBE_BROADCAST
    version: Literal[1] = 1
    recording_id: UUID
    source: StageArtifactRef
    language_hint: str | None = None
    # ADR-0037: the editor typed their own title in the upload form — the worker's
    # embedded-tags pass must not overwrite it (metadata still persists).
    title_locked: bool = False
    enable_diarization: bool = True
    enable_music_recognition: bool = True
    # ADR-0031 cache-on-rerun: a re-transcribe reuses this recording's existing `tracks` rows
    # so it makes ZERO Shazam calls (re-running otherwise re-hammers the rate limit). Set this
    # to opt OUT and recognize music fresh — required whenever the SEGMENTATION is what
    # changed, since reused rows carry the OLD region boundaries and the music stage is skipped
    # entirely. `runner._reuse_music_tracks` has read this key since ADR-0031, but the field did
    # not exist here, so Pydantic dropped it from `payload.model_dump()` and the documented
    # opt-out could never fire (found 2026-09-03 re-testing REC-0f9d2aa6: a re-transcribe came
    # back with a corrected language and byte-identical track boundaries).
    force_music_recognition: bool = False
    # SPEC-0020: run THIS job under a given timeline ("v1" | "v2"); None follows the worker's
    # `pipeline_timeline` setting. Per job, so the e2e scorecard can measure v1 and v2 on the
    # same worker, the same code and the same machine state — a restart between two arms
    # would put the machine's state into the comparison (SPEC-0019's L4 lesson).
    pipeline_timeline: Literal["v1", "v2"] | None = None


class IngestCrawledSourcePayload(BaseModel):
    """Payload for JobType.INGEST_CRAWLED_SOURCE — crawler entry path.

    Enqueued by the crawler via service_role (user_id IS NULL, source='crawler').
    The worker downloads, fingerprints and dedups the source; on a miss it
    creates a recording and hands off to a transcribe job. Provenance is
    mandatory (see docs/PRD-v3.md §6.6) and copied onto the recording.
    """

    kind: Literal[JobType.INGEST_CRAWLED_SOURCE] = JobType.INGEST_CRAWLED_SOURCE
    version: Literal[1] = 1
    source_url: str
    license_info: str | None = None
    attribution: str | None = None
    station_slug_hint: str | None = None
    show_slug_hint: str | None = None
    aired_at_hint: datetime | None = None


class SpeakerResolutionPayload(BaseModel):
    """Payload for JobType.SPEAKER_RESOLUTION — async voice entity resolution.

    Runs kNN over `speaker_embeddings` (pgvector) to PROPOSE host links for
    moderator verification. INTERNAL-ONLY: never returns embeddings or
    similarity scores to any client. Never blocks publication.
    """

    kind: Literal[JobType.SPEAKER_RESOLUTION] = JobType.SPEAKER_RESOLUTION
    version: Literal[1] = 1
    recording_id: UUID


class EntityResolutionPayload(BaseModel):
    """Payload for JobType.ENTITY_RESOLUTION — async entity linking (M2, ADR-0016 §5).

    Carries the merged extraction candidates so the job is self-contained and
    re-runnable. The resolver links them to canonical entities: topics by
    slug/trigram (auto), people as PROPOSALS against `hosts` (moderator confirms —
    never auto-merged), music mentions against the recording's ISRC-canonical tracks.
    Enqueued by the worker after the transcribe job completes; purely additive.
    """

    kind: Literal[JobType.ENTITY_RESOLUTION] = JobType.ENTITY_RESOLUTION
    version: Literal[1] = 1
    recording_id: UUID
    candidates: EntityCandidates = EntityCandidates()


JobPayload = Annotated[
    TranscribeBroadcastPayload
    | IngestCrawledSourcePayload
    | SpeakerResolutionPayload
    | EntityResolutionPayload,
    Field(discriminator="kind"),
]


# =============================================================================
# Job results — discriminated on `kind`
# =============================================================================


class TranscribeBroadcastResult(BaseModel):
    kind: Literal[JobType.TRANSCRIBE_BROADCAST] = JobType.TRANSCRIBE_BROADCAST
    recording_id: UUID
    duration_seconds: float
    language: str | None = None
    segment_count: int = 0
    speaker_count: int | None = None
    track_count: int | None = None
    # Count of internal-only voice embeddings stored (GDPR Art. 9). A COUNT only —
    # the vectors themselves are never serialized to any client. See ADR-0007.
    embedding_count: int | None = None
    # Dedup gate: set when the fingerprint matched an existing recording, so the
    # pipeline short-circuited (no transcription). See PRD-v3.md §7.3.
    deduplicated: bool = False
    matched_recording_id: UUID | None = None
    # Finalizer diagnostics. These were computed and then silently dropped: the runner does
    # `TranscribeBroadcastResult(**counts)` and Pydantic ignores unknown keys by default, so
    # "observable in stage metrics" was false for all of them — the numbers reached no
    # stored row. Optional, so an older caller stays valid.
    hallucinations_dropped: int | None = None   # Whisper subtitle-credit boilerplate removed
    host_confidence: float | None = None        # structural host pick (Phase 1 diagnostic)
    host_match: dict | None = None              # voiceprint host proposal (Phase 3), or None
    # SPEC-0010. Diarization clusters set aside as PERFORMERS (singing), so an operator can see
    # the rule act or see why it stood down. Declared here on purpose: the comment above this
    # block records that the same three fields were once computed and dropped, because
    # `TranscribeBroadcastResult(**counts)` ignores unknown keys — and the first version of this
    # change repeated exactly that, found by /code-review before it shipped.
    performing_clusters: int | None = None      # clusters that earned no voiceprint
    performing_s: float | None = None           # air-time they hold
    performing_skipped: str | None = None       # "" when the rule ran; the reason when it did not
    # SPEC-0011. Rows re-anchored onto the utterance they were cut from, and the words moved.
    # Declared for the same reason as the three above: the runner builds this model with
    # `TranscribeBroadcastResult(**counts)` and Pydantic drops what is not declared, so an
    # undeclared counter is computed and thrown away.
    n_restranded: int | None = None             # stranded heads moved back onto their sentence
    restranded_words: int | None = None         # words they carried (the archive's word count
    #                                             is invariant — these moved, none were added)
    restrand_skipped: str | None = None         # "" when the rule ran; the reason when it did not
    # Pairs that matched every condition EXCEPT the region-edge straddle. Zero repairs and zero
    # near-misses means there was nothing to repair; zero repairs with near-misses means the
    # segmenter's VAD and Whisper's own disagree about where the music starts on this show —
    # two states that would otherwise be indistinguishable (defect G4's shape).
    restrand_near_miss: int | None = None
    # SPEC-0012. The onset recovery: how many gaps the diarizer located, how many gave back
    # words, and why the pass stood down when it did. Declared for the same reason as every
    # counter above it — `TranscribeBroadcastResult(**counts)` drops what is not declared.
    onset_gaps: int | None = None
    onsets_recovered: int | None = None
    onset_words: int | None = None
    onset_skipped: str | None = None
    # `clear_results` deletes the speakers rows carrying the moderator's public host link:
    # how many were re-applied (voiceprint still agreed) and how many a human must re-link.
    host_links_restored: int | None = None
    host_links_needing_relink: int | None = None
    # SPEC-0020 step 2a (`pipeline_timeline = "v2"`): the talk-span decode that supersedes the
    # onset recovery. Declared, like every counter above, because undeclared keys are dropped.
    timeline_n_spans: int | None = None         # talk spans the segmentation yields
    timeline_n_decoded: int | None = None       # of them, decoded (a failed span keeps its rows)
    timeline_rows_replaced: int | None = None   # main-decode rows the span decodes replaced
    timeline_rows_added: int | None = None      # rows the span decodes produced
    timeline_rows_kept: int | None = None       # main-decode rows a span decode did NOT
    #                                             reproduce, kept rather than lost
    timeline_loops_dropped: int | None = None   # B4: decoder-loop rows withheld (loss > invention)
    timeline_rejected_control: int | None = None  # spans whose decode failed the control: kept
    timeline_arbitrated: int | None = None      # refused spans the two-grid oracle overruled
    timeline_invented_dropped: int | None = None  # main-decode rows the oracle did not hear
    timeline_retried: int | None = None  # span decodes tried again for uncovered voice
    timeline_budget_hit: int | None = None  # extra decodes skipped: the job's budget was spent
    timeline_extra_decode_s: float | None = None  # seconds spent on retries + the oracle
    timeline_repeats_trimmed: int | None = None  # kept main rows cut where a span row repeats them
    timeline_skipped: str | None = None         # "" when the pass ran; the reason when it did not
    timeline_no_host: int | None = None         # step 2b: segments deep in a song, off the host
    # SPEC-0019 §6. The phases that have no pipeline_stages row: before this, reconstructing where
    # a 68-minute run spent its time took an afternoon of inference from event timestamps.
    timings: "PipelineTimings | None" = None


class PipelineTimings(BaseModel):
    """Wall seconds of the runner's own phases (SPEC-0019 §6). Each includes any wait for the
    GPU inside it; `*_gpu_wait_s` isolates that wait where the phase takes the GPU lock."""

    download_s: float | None = None        # source audio from Storage to a temp file
    decode_s: float | None = None          # to 16 kHz mono float32
    structure_s: float | None = None       # the speech/music/silence map
    lang_detect_s: float | None = None     # the one-shot language vote (takes the GPU lock)
    asr_gpu_wait_s: float | None = None    # chunked ASR: queued for the GPU, summed over chunks
    onset_s: float | None = None           # SPEC-0012 onset recovery, or under SPEC-0020 v2
    #                                        the talk-span decode that replaces it (GPU lock)
    onset_gpu_wait_s: float | None = None
    finalize_s: float | None = None        # finalize_transcribe: rows, reading, speakers
    synth_s: float | None = None           # the LLM window incl. unload + Whisper re-warm


TranscribeBroadcastResult.model_rebuild()


class IngestCrawledSourceResult(BaseModel):
    kind: Literal[JobType.INGEST_CRAWLED_SOURCE] = JobType.INGEST_CRAWLED_SOURCE
    # True when the source matched an existing live recording (dedup hit).
    deduplicated: bool = False
    recording_id: UUID | None = None
    matched_recording_id: UUID | None = None
    # Set when a downstream transcribe job was enqueued for a new recording.
    transcribe_job_id: UUID | None = None


class SpeakerResolutionResult(BaseModel):
    kind: Literal[JobType.SPEAKER_RESOLUTION] = JobType.SPEAKER_RESOLUTION
    recording_id: UUID
    # Number of host-link proposals queued for moderator verification.
    proposals: int = 0


class EntityResolutionResult(BaseModel):
    kind: Literal[JobType.ENTITY_RESOLUTION] = JobType.ENTITY_RESOLUTION
    recording_id: UUID
    topics_linked: int = 0
    topics_created: int = 0
    people_proposed: int = 0
    music_matched: int = 0
    # ADR-0018: tracks that received a canonical MusicBrainz recording MBID.
    mbid_resolved: int = 0
    # ADR-0019: tracks linked to canonical artists (created = new artist entities).
    artists_linked: int = 0
    artists_created: int = 0
    # ADR-0036 §2: bands named in speech proposed as recording_artist_mentions rows.
    artist_mentions_proposed: int = 0


JobResult = Annotated[
    TranscribeBroadcastResult
    | IngestCrawledSourceResult
    | SpeakerResolutionResult
    | EntityResolutionResult,
    Field(discriminator="kind"),
]


class JobError(BaseModel):
    code: str
    message: str
    stage: str | None = None
    details: dict[str, Any] | None = None


# =============================================================================
# Job — row in the `jobs` table
# =============================================================================


class Job(BaseModel):
    """Row in the `jobs` table — the central abstraction of the platform.

    `user_id` is NULL for crawler/system jobs (`source='crawler'`); the DB
    constraint `jobs_owner_by_source` enforces the owner/source pairing.
    `recording_id` is the shared content this job operates on (NULL only
    briefly during crawler ingest before the recording exists).
    """

    id: UUID
    user_id: UUID | None = None
    recording_id: UUID | None = None
    source: RecordingSource
    type: JobType
    status: JobStatus
    payload: JobPayload
    payload_version: int = CURRENT_PAYLOAD_VERSION
    result: JobResult | None = None
    error: JobError | None = None
    attempts: int = 0
    max_attempts: int = 3
    idempotency_key: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobCreateRequest(BaseModel):
    """Request body for POST /api/v1/jobs (authenticated editors).

    `user_id` and `source` are NOT accepted from the client — the backend
    derives `user_id` from the verified Supabase JWT and sets `source`
    accordingly ('manual'/'moderator'). Crawler jobs ('crawler') are created
    server-side via service_role and never hit this endpoint.
    """

    type: JobType
    payload: JobPayload
    idempotency_key: str | None = None


class JobSummary(BaseModel):
    """Trimmed `jobs` row for the editor/moderator cabinet list ("my uploads").

    Omits the heavy `payload`/`result` blobs the list view doesn't need; carries
    enough to render status and link through to the recording. The cabinet shows
    the caller's own jobs (RLS-filtered to `user_id = auth.uid()`).
    """

    id: UUID
    type: JobType
    status: JobStatus
    source: RecordingSource
    recording_id: UUID | None = None
    recording_title: str | None = None
    # ADR-0037 draft-first: the product lifecycle (draft/public/hidden) shown in the
    # cabinet alongside the job status; None until the recording row exists.
    recording_moderation_status: ModerationStatus | None = None
    # SPEC-0016 "My shows" row: what the show is, without a second request per row.
    recording_duration_sec: float | None = None
    recording_language: str | None = None
    recording_track_count: int | None = None
    # SPEC-0016 D1: 256-value loudness envelope for the record cover; None = draw neutral.
    recording_loudness: list[float] | None = None
    attempts: int = 0
    error: JobError | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None
