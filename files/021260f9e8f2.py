from enum import StrEnum


class JobType(StrEnum):
    # Full processing pipeline for a single recording (upload or crawl).
    TRANSCRIBE_BROADCAST = "transcribe_broadcast"
    # Crawler-initiated ingest of an external public source.
    INGEST_CRAWLED_SOURCE = "ingest_crawled_source"
    # Async, batched voice entity-resolution (kNN over pgvector) proposing
    # host links for moderator verification. Never blocks publication.
    SPEAKER_RESOLUTION = "speaker_resolution"
    # Async entity resolution (M2, ADR-0016 §5): links the LLM-extracted candidates
    # (topics / people / music mentions) to canonical entities. Enqueued by the
    # worker after a transcribe job completes; never blocks publication.
    ENTITY_RESOLUTION = "entity_resolution"
