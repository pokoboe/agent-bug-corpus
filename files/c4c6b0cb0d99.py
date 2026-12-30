"""Speaker-identity (host resolution) DTOs — moderator admin API.

INTERNAL-ONLY discipline (GDPR Art. 9): these DTOs intentionally carry **no voice
embeddings and no similarity scores**. The moderator sees ranked candidate hosts and
a coarse `confident` flag only; the raw cosine distance never leaves the backend.
See ADR-0007.
"""

from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class HostCandidate(BaseModel):
    """A proposed host match for a speaker (ranked nearest-first). No score exposed."""

    host_id: UUID
    name: str
    #: Coarse internal classification (distance below a tight threshold) — NOT a score.
    confident: bool = False


class SpeakerCandidates(BaseModel):
    """One recording speaker + its proposed host matches."""

    speaker_id: UUID
    label: str
    display_name: str | None = None
    host_id: UUID | None = None  # already-verified link, if any
    candidates: list[HostCandidate] = Field(default_factory=list)


class SpeakerCandidatesResponse(BaseModel):
    recording_id: UUID
    speakers: list[SpeakerCandidates] = Field(default_factory=list)


class ResolveSpeakerRequest(BaseModel):
    """Human verification: link a speaker either to an existing host or a new one.

    Exactly one of `host_id` / `new_host_name` must be set.
    """

    host_id: UUID | None = None
    new_host_name: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "ResolveSpeakerRequest":
        if bool(self.host_id) == bool(self.new_host_name):
            raise ValueError("provide exactly one of host_id or new_host_name")
        if self.new_host_name is not None and not self.new_host_name.strip():
            raise ValueError("new_host_name must be non-empty")
        return self


class ResolveSpeakerResponse(BaseModel):
    speaker_id: UUID
    host_id: UUID
    host_name: str
    #: How many linked voice samples now back this host's centroid (a count only).
    centroid_samples: int
    #: D2c: how many OTHER already-processed recordings just had this host PROPOSED on them
    #: (voiceprint match, still moderator-gated). 0 when nothing in the catalog matched.
    propagated_recordings: int = 0


class ResolvePersonRequest(BaseModel):
    """Human verification of a TEXT person mention (M2): link a `recording_people`
    row either to an existing host or a new one. Exactly one of `host_id` /
    `new_host_name` must be set (same contract shape as `ResolveSpeakerRequest`)."""

    host_id: UUID | None = None
    new_host_name: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "ResolvePersonRequest":
        if bool(self.host_id) == bool(self.new_host_name):
            raise ValueError("provide exactly one of host_id or new_host_name")
        if self.new_host_name is not None and not self.new_host_name.strip():
            raise ValueError("new_host_name must be non-empty")
        return self
