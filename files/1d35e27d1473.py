"""Stage contract.

A Stage is a PURE unit of computation: it receives a `StageInput` (assembled by
the runner from upstream artifacts + job payload) and returns a `StageOutput`.

Stages MUST NOT touch the database or enqueue jobs — all persistence,
state transitions and artifact bookkeeping live in the runner/repositories.
This keeps stages deterministic, unit-testable, and free of infra concerns.
"""

from abc import ABC, abstractmethod

from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName


class Stage(ABC):
    #: The stage this implementation fulfils (must be unique in the registry).
    name: StageName
    #: Whether the stage needs GPU resources (informs queue routing later).
    requires_gpu: bool = False
    #: ENHANCEMENT stages (best_effort=True) must NOT sink the job when they raise — the runner
    #: logs + records the stage as failed, substitutes an empty output, and the job COMPLETES
    #: (the core transcript/diarization still persist). A network blip in music recognition
    #: (Shazam) is the canonical case. Core stages (ASR, diarization, finalize) stay fatal.
    best_effort: bool = False

    @abstractmethod
    async def run(self, stage_input: StageInput) -> StageOutput:
        """Execute the stage and return its output (artifact + structured data)."""
        raise NotImplementedError
