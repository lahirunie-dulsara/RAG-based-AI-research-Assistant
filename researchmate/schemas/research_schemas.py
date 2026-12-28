"""Validated structured outputs shared by research workflows."""

from __future__ import annotations

from enum import StrEnum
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


class ComparisonMapDraft(BaseModel):
    """Concise observations extracted from one paper's chunk."""

    model_config = ConfigDict(extra="forbid")

    observations: list[str] = Field(default_factory=list, max_length=8)


class ComparisonEntry(BaseModel):
    """One paper's evidence-backed value for one comparison dimension."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=32, max_length=32)
    value: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ComparisonDimension(BaseModel):
    """Comparison values organized by one research dimension."""

    model_config = ConfigDict(extra="forbid")

    name: Literal[
        "research_objective",
        "methodology",
        "model_architecture",
        "dataset",
        "experimental_conditions",
        "evaluation_metrics",
        "main_findings",
        "reported_results",
        "limitations",
    ]
    entries: list[ComparisonEntry] = Field(default_factory=list)


class ComparisonNote(BaseModel):
    """Evidence-backed note about whether reported results are comparable."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class PaperComparison(BaseModel):
    """Structured cross-paper comparison returned by the reducer."""

    model_config = ConfigDict(extra="forbid")

    dimensions: list[ComparisonDimension] = Field(default_factory=list)
    comparison_notes: list[ComparisonNote] = Field(default_factory=list)


class DisagreementMapDraft(BaseModel):
    """Claims and topic extracted from one bounded paper chunk."""

    model_config = ConfigDict(extra="forbid")

    research_topic: str | None = None
    claims: list[str] = Field(default_factory=list, max_length=8)


class DisagreementType(StrEnum):
    DIRECT_CONTRADICTION = "direct_contradiction"
    DIFFERENT_DATASETS = "different_datasets"
    DIFFERENT_EXPERIMENTAL_CONDITIONS = "different_experimental_conditions"
    DIFFERENT_METHODOLOGIES = "different_methodologies"
    DIFFERENT_METRICS = "different_metrics"
    COMPLEMENTARY = "complementary"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class DisagreementClaim(BaseModel):
    """A paper-specific claim with source references."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=32, max_length=32)
    claim: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class DisagreementFinding(BaseModel):
    """A categorized relationship between two or more supported claims."""

    model_config = ConfigDict(extra="forbid")

    relationship: DisagreementType
    topic: str = Field(min_length=1)
    claims: list[DisagreementClaim] = Field(min_length=2)
    explanation: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class DisagreementDraft(BaseModel):
    """Structured disagreements and complementary relationships."""

    model_config = ConfigDict(extra="forbid")

    research_topic: str | None = None
    findings: list[DisagreementFinding] = Field(default_factory=list)
