from enum import StrEnum


class StageName(StrEnum):
    # Dedup gate — run before any heavy stage.
    FINGERPRINT = "fingerprint"
    DEDUP_LOOKUP = "dedup_lookup"
    # Core processing.
    INGEST = "ingest"
    VAD = "vad"
    SOURCE_SEPARATION = "source_separation"
    ASR_TRANSCRIPTION = "asr_transcription"
    DIARIZATION = "diarization"
    # 512-d voice embeddings per diarized speaker → speaker_embeddings (raw,
    # internal-only). Entity resolution into hosts is a separate async job.
    VOICE_EMBEDDING = "voice_embedding"
    MUSIC_RECOGNITION = "music_recognition"
    ASR_ERROR_CORRECTION = "asr_error_correction"
    SUBTITLE_FORMATTING = "subtitle_formatting"
    # Synthesis layer (M1 / ADR-0015) — the product. Run AFTER transcription as a
    # post-finalize step (not in the linear stage loop): the raw transcript is refined
    # into a readable article, then summarized.
    TEXT_REFINEMENT = "text_refinement"
    SUMMARY = "summary"
    # Entity layer (M2 / ADR-0016 §4-5). Extraction runs inside the synthesis LLM
    # window (per refined chunk, map-reduce); resolution is its own async job's
    # single progress stage.
    ENTITY_EXTRACTION = "entity_extraction"
    ENTITY_RESOLUTION = "entity_resolution"
