from __future__ import annotations

import uuid
from typing import List, Optional

from pydantic import BaseModel, Field, validator


def new_id() -> str:
    """Generate a short unique id for samples."""
    return uuid.uuid4().hex


class Sample(BaseModel):
    id: str = Field(..., description="Unique identifier for the sample.")
    problem: str = Field(..., description="Word problem text.")
    solution_final: str = Field(..., description="Numeric final solution as a string.")
    cot_steps: List[str] = Field(
        ..., description="Chain-of-thought steps as arithmetic equations."
    )
    difficulty: str = Field(..., description="Difficulty tag such as easy|medium|hard.")
    source_tag: str = Field(..., description="Tag for provenance of the sample.")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Quality score.")
    verification_passed: bool = Field(
        False, description="Whether automated checks passed."
    )
    template_id: Optional[str] = Field(
        None, description="Template identifier for diversity accounting."
    )

    class Config:
        extra = "forbid"

    @validator("solution_final")
    def solution_must_be_numeric(cls, value: str) -> str:
        _ = float(value)
        return value

    @validator("cot_steps", each_item=True)
    def steps_cannot_be_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("cot_steps entries must be non-empty strings")
        return value.strip()


SCHEMA_FIELDS = [
    "id",
    "problem",
    "solution_final",
    "cot_steps",
    "difficulty",
    "source_tag",
    "quality_score",
    "verification_passed",
    "template_id",
]


def sample_to_dict(sample: Sample) -> dict:
    return sample.dict()
