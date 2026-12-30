"""Entity-extraction candidates (M2, ADR-0016 §4-5).

What the LLM proposes per refined chunk, validated + merged in code. Candidates are
NEVER canonical — resolution (slug/trigram/ISRC + human confirmation) happens in the
separate ENTITY_RESOLUTION job. These models double as the validation guardrail for
the LLM's JSON output: items that fail validation are dropped, unknown roles are
coerced to 'mentioned' (a 7B model is noisy — validate, don't retry-loop).
"""

from typing import Literal

from pydantic import BaseModel, field_validator

PersonRole = Literal["host", "guest", "mentioned"]


class PersonCandidate(BaseModel):
    name: str
    role: PersonRole = "mentioned"

    @field_validator("role", mode="before")
    @classmethod
    def _coerce_role(cls, v):  # noqa: ANN001 — LLM JSON is untyped
        return v if v in ("host", "guest", "mentioned") else "mentioned"

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, v: str) -> str:
        v = " ".join(str(v).split())
        if not v:
            raise ValueError("blank name")
        return v


class MusicCandidate(BaseModel):
    artist: str
    title: str

    @field_validator("artist", "title")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = " ".join(str(v).split())
        if not v:
            raise ValueError("blank")
        return v


class EntityCandidates(BaseModel):
    """Merged, deduplicated candidates for one recording (the resolution payload)."""

    people: list[PersonCandidate] = []
    topics: list[str] = []
    music: list[MusicCandidate] = []
