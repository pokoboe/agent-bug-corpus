"""ingest — materialise a recording from a deduplicated source (dedup gate, step 3).

On a dedup miss, this stage establishes the canonical `recordings` row (with
provenance/attribution copied from the crawl payload) so downstream transcribe
work has stable content to attach to.

Real implementation (deferred): the RUNNER performs the optimistic
INSERT ... ON CONFLICT DO NOTHING over the first-fingerprint unique key
(recordings_first_fp_state_uidx) and hands the resulting recording_id to the
stage. The stage validates provenance and emits
StageOutput(data={"recording_id": ..., "created": bool}).
"""

from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName


class IngestStage(Stage):
    name = StageName.INGEST

    async def run(self, stage_input: StageInput) -> StageOutput:
        raise NotImplementedError(
            "ingest stage not implemented yet (needs recording upsert wiring)"
        )
