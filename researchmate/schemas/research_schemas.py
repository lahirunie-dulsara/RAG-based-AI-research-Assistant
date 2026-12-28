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


class SummaryMapDraft(BaseModel):
    """Short observations extracted from one bounded paper chunk."""

    model_config = ConfigDict(extra="forbid")

    observations: list[str] = Field(default_factory=list, max_length=8)


class SummaryItem(BaseModel):
    """One structured summary field grounded in mapped evidence chunks."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class PaperSummary(BaseModel):
    """Structured research paper summary; absent fields remain null."""

    model_config = ConfigDict(extra="forbid")

    research_objective: SummaryItem | None = None
    research_problem: SummaryItem | None = None
    methodology: SummaryItem | None = None
    dataset: SummaryItem | None = None
    experimental_setup: SummaryItem | None = None
    evaluation_metrics: SummaryItem | None = None
    main_findings: SummaryItem | None = None
    limitations: SummaryItem | None = None
    conclusion: SummaryItem | None = None
