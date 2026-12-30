from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from shared.enums import StageName, StageStatus


class StageArtifactRef(BaseModel):
    """Pointer to a binary artifact in Supabase Storage.

    Mirrors a row in `stage_artifacts`. Owned by a job and garbage-collected
    when the job's recording is purged. Persistent results (transcripts,
    tracks, speakers) live in Postgres, not in Storage.

    `bucket` is one of the private buckets: 'raw-audio' | 'artifacts'. The
    frontend NEVER reads these directly — the backend issues signed URLs.
    """

    bucket: str
    path: str
    sha256: str | None = None
    bytes: int | None = None
    content_type: str | None = None


class StageInput(BaseModel):
    """Input handed to a Stage.run() call.

    Stages consume earlier stage outputs by reading entries from `artifacts`
    keyed by upstream StageName. The runner is responsible for assembling
    this — stages MUST NOT reach into the database themselves.
    """

    # In-process container (never serialized) — `audio_samples` carries a numpy array.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    job_id: UUID
    recording_id: UUID | None = None
    stage: StageName
    artifacts: dict[StageName, StageArtifactRef] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    #: Local filesystem path to the source audio, downloaded by the runner from
    #: `payload.source` before the pipeline runs (so stages never touch storage).
    #: Present for audio jobs (e.g. TRANSCRIBE_BROADCAST); None otherwise.
    audio_path: str | None = None
    #: Pre-decoded 16 kHz mono float32 samples (numpy ndarray), decoded ONCE by the
    #: runner so all stages reuse it instead of re-decoding the compressed source.
    #: In-process only (never serialized), like `audio_path`. None when unavailable
    #: (stages then fall back to decoding `audio_path` themselves).
    audio_samples: Any = None
    #: Structured `data` dicts of already-completed upstream stages, keyed by their
    #: StageName. Lets a stage consume a prior stage's small structured output
    #: (e.g. voice_embedding reading diarization `turns`) without touching the DB or
    #: calling another stage — the runner assembles it. In-process only.
    upstream: dict[StageName, dict[str, Any]] = Field(default_factory=dict)
    #: Audio structure map [{start, end, kind}] (speech/music/silence), computed ONCE by
    #: the runner (ADR-0014). Stages route off it — e.g. music recognition samples inside
    #: music blocks instead of blind time-sampling. In-process only; None if unavailable.
    structure: list[dict[str, Any]] | None = None


class StageOutput(BaseModel):
    """Result of a Stage.run() call.

    `artifact` is the primary binary output stored in Storage (e.g.,
    vocals.wav). `data` is small structured output persisted directly on the
    `pipeline_stages.data` JSONB column (e.g., VAD segments, fingerprints,
    detected language). `metrics` is free-form, PII-free telemetry (timings +
    counts) persisted on `pipeline_stages.metrics` for the observability tool.
    """

    # In-process container (never serialized) — `audio_override` carries a numpy array.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    artifact: StageArtifactRef | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    #: Replacement 16 kHz mono samples for downstream SPEECH stages (ASR / diarization /
    #: voice_embedding) — set by `source_separation` to feed the isolated vocals stem.
    #: In-process numpy array, never serialized. The runner keeps the raw mix for music.
    audio_override: Any = None


class PipelineStage(BaseModel):
    """Row in the `pipeline_stages` table.

    Stage-level retries: `attempts` is incremented per stage, not per job.
    Artifact links are stored as FK ids (`input_artifact_id` /
    `output_artifact_id`) referencing `stage_artifacts`, not inline refs.
    """

    id: UUID
    job_id: UUID
    name: StageName
    status: StageStatus
    attempts: int = 0
    max_attempts: int = 3
    input_artifact_id: UUID | None = None
    output_artifact_id: UUID | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: dict[str, Any] | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
