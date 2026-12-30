"""Pipeline wiring: stage order per job type + the stage registry.

- `INGEST_CRAWLED_SOURCE`: fingerprint -> dedup_lookup (both REAL, P7) -> ingest
  (ingest still stubbed until the crawler path is built).
- `TRANSCRIBE_BROADCAST`: all stages are real — source_separation (Demucs vocals stem,
  P7/ADR-0013), ASR (faster-whisper, P4), diarization (sherpa-onnx, P5), voice_embedding
  (CAM++ per-speaker vectors, internal-only / GDPR Art. 9, P7) and music recognition
  (shazamio, P6). The runner downloads the source audio, routes the vocals stem to the
  speech stages while music keeps the raw mix, and threads each stage's structured output
  to the next (StageInput.upstream); the finalizer persists segments (each assigned to a
  diarized speaker), the per-speaker voice embeddings, and the recognized tracklist.
"""

from app.pipeline.base import Stage
from shared.enums import JobType, StageName

# The stage classes are imported inside `build_registry`, not here. This package's __init__ runs
# for ANY `app.pipeline.*` import — including the diarization child process (SPEC-0019 §1), which
# needs sherpa-onnx and nothing else. Importing every stage here pulled torch and ctranslate2 into
# that child: 980 MB against 503 MB, measured, on a 16 GB machine already short of memory.

PIPELINES: dict[JobType, list[StageName]] = {
    JobType.INGEST_CRAWLED_SOURCE: [
        StageName.FINGERPRINT,
        StageName.DEDUP_LOOKUP,
        StageName.INGEST,
    ],
    JobType.TRANSCRIBE_BROADCAST: [
        StageName.FINGERPRINT,        # dedup gate: fingerprint the upload...
        StageName.DEDUP_LOOKUP,       # ...short-circuit if it duplicates a recording
        StageName.SOURCE_SEPARATION,  # vocals stem -> speech stages (raw mix -> music)
        StageName.ASR_TRANSCRIPTION,
        StageName.DIARIZATION,
        StageName.VOICE_EMBEDDING,  # internal-only voice vectors; needs diarization turns
        StageName.MUSIC_RECOGNITION,
    ],
}


def build_registry() -> dict[StageName, Stage]:
    """Instantiate the available stage implementations, keyed by StageName."""
    from app.pipeline.stages.asr import AsrTranscription
    from app.pipeline.stages.dedup_lookup import DedupLookupStage
    from app.pipeline.stages.diarization import Diarization
    from app.pipeline.stages.fingerprint import FingerprintStage
    from app.pipeline.stages.ingest import IngestStage
    from app.pipeline.stages.music import MusicRecognition
    from app.pipeline.stages.source_separation import SourceSeparation
    from app.pipeline.stages.voice_embedding import VoiceEmbedding

    stages: list[Stage] = [
        FingerprintStage(),
        DedupLookupStage(),
        IngestStage(),
        SourceSeparation(),
        AsrTranscription(),
        Diarization(),
        VoiceEmbedding(),
        MusicRecognition(),
    ]
    return {stage.name: stage for stage in stages}
