"""Validated structured outputs shared by research workflows."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnswerClaim(BaseModel):
    """One answer statement and the retrieved evidence IDs that support it."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, description="A concise factual statement.")
    evidence_ids: list[str] = Field(min_length=1)
    claim_type: Literal["finding", "interpretation"] = "finding"


class AnswerDraft(BaseModel):
    """LLM draft; application code resolves evidence IDs into citations."""

    model_config = ConfigDict(extra="forbid")

    claims: list[AnswerClaim] = Field(default_factory=list)
    insufficient_evidence: bool = False
