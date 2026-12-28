"""Claim extraction and evidence-checked disagreement analysis graph."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from researchmate.config import Settings, get_settings
from researchmate.graphs.state import ResearchState
from researchmate.ingestion.chunking import chunk_pages
from researchmate.ingestion.paper_service import PaperService
from researchmate.prompts.disagreement_prompts import (
    DISAGREEMENT_MAP_PROMPT,
    DISAGREEMENT_REDUCE_PROMPT,
)
from researchmate.schemas.research_schemas import (
    DisagreementDraft,
    DisagreementMapDraft,
    DisagreementType,
)
from researchmate.services.citation_service import build_citation_index
from researchmate.services.llm_service import create_chat_model

logger = logging.getLogger(__name__)
INSUFFICIENT_DISAGREEMENT = (
    "The available evidence was insufficient to establish a disagreement between the selected papers."
)
RELATIONSHIP_LABELS = {
    DisagreementType.DIRECT_CONTRADICTION: "Direct contradiction",
    DisagreementType.DIFFERENT_DATASETS: "Different datasets",
    DisagreementType.DIFFERENT_EXPERIMENTAL_CONDITIONS: "Different experimental conditions",
    DisagreementType.DIFFERENT_METHODOLOGIES: "Different methodologies",
    DisagreementType.DIFFERENT_METRICS: "Different evaluation metrics",
    DisagreementType.COMPLEMENTARY: "Complementary findings",
    DisagreementType.INSUFFICIENT_EVIDENCE: "Insufficient evidence",
}


def build_disagreement_graph(
    settings: Settings | None = None,
    *,
    paper_service: PaperService | None = None,
    chat_model: BaseChatModel | None = None,
    map_generator: Callable[[dict[str, str]], DisagreementMapDraft] | None = None,
    reduce_generator: Callable[[dict[str, str]], DisagreementDraft] | None = None,
):
    """Build controlled map and comparison steps for selected papers only."""
    resolved_settings = settings or get_settings()

    def load_papers(state: ResearchState) -> dict[str, object]:
        selected = list(dict.fromkeys(state.get("selected_document_ids") or []))
        if len(selected) < 2:
            return _failure("Select at least two papers to analyze disagreements.")
        try:
            service = paper_service or PaperService(resolved_settings)
            documents: list[Document] = []
            for document_id in selected:
                record = service.repository.get(document_id)
                if record is None:
                    return _failure("One or more selected papers are not available in the local registry.")
                pages = service.load_pages(document_id)
                chunking = chunk_pages(
                    pages,
                    document_id=record.document_id,
                    file_hash=record.file_hash,
                    chunk_size=resolved_settings.chunk_size,
                    chunk_overlap=resolved_settings.chunk_overlap,
                )
                documents.extend(chunking.chunks)
            if not documents:
                return _insufficient([])
            return {
                "retrieved_documents": documents,
                "disagreement_map_outputs": [],
                "task_status": "disagreement_sources_loaded",
                "errors": [],
            }
        except Exception as exc:
            logger.exception("Disagreement source loading failed (%s)", type(exc).__name__)
            return _failure("The selected papers could not be loaded for disagreement analysis.")

    def extract_claims(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        mapped: list[dict[str, Any]] = []
        try:
            for index, document in enumerate(documents, start=1):
                values = {
                    "document_id": str(document.metadata.get("document_id", "")),
                    "paper_title": str(document.metadata.get("paper_title", "Unknown paper")),
                    "page_number": str(document.metadata.get("page_number", "unknown")),
                    "chunk": document.page_content,
                }
                if map_generator is not None:
                    draft = map_generator(values)
                else:
                    model = chat_model or create_chat_model(resolved_settings)
                    structured: Runnable[Any, DisagreementMapDraft] = model.with_structured_output(
                        DisagreementMapDraft
                    )
                    draft = (DISAGREEMENT_MAP_PROMPT | structured).invoke(values)
                if not isinstance(draft, DisagreementMapDraft):
                    draft = DisagreementMapDraft.model_validate(draft)
                claims = [claim.strip() for claim in draft.claims if claim.strip()]
                if claims:
                    mapped.append(
                        {
                            "evidence_id": f"E{index}",
                            "document_id": values["document_id"],
                            "paper_title": values["paper_title"],
                            "page_number": values["page_number"],
                            "research_topic": (draft.research_topic or "").strip(),
                            "claims": claims,
                        }
                    )
        except Exception as exc:
            logger.exception("Disagreement claim extraction failed (%s)", type(exc).__name__)
            return _failure("Claims could not be extracted from a selected paper. Check model configuration and try again.")
        if not mapped:
            return _insufficient(documents)
        return {
            "disagreement_map_outputs": mapped,
            "task_status": "claims_extracted",
            "errors": [],
        }

    def analyze_relationships(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        evidence_documents = {
            f"E{index}": document for index, document in enumerate(documents, start=1)
        }
        selected_ids = list(dict.fromkeys(state.get("selected_document_ids") or []))
        mapped = state.get("disagreement_map_outputs", [])
        titles: dict[str, str] = {}
        for document in documents:
            document_id = str(document.metadata.get("document_id", ""))
            if document_id in selected_ids:
                titles.setdefault(document_id, str(document.metadata.get("paper_title", "Unknown paper")))
        claim_text = "\n".join(
            f"[{entry['evidence_id']}] {entry['document_id']} ({entry['paper_title']}, page {entry['page_number']}): {claim}"
            for entry in mapped
            for claim in entry["claims"]
        )
        papers = "\n".join(f"{paper_id}: {titles.get(paper_id, 'Unknown paper')}" for paper_id in selected_ids)
        values = {"papers": papers, "claims": claim_text}
        try:
            if reduce_generator is not None:
                draft = reduce_generator(values)
            else:
                model = chat_model or create_chat_model(resolved_settings)
                structured: Runnable[Any, DisagreementDraft] = model.with_structured_output(
                    DisagreementDraft
                )
                draft = (DISAGREEMENT_REDUCE_PROMPT | structured).invoke(values)
            if not isinstance(draft, DisagreementDraft):
                draft = DisagreementDraft.model_validate(draft)
        except Exception as exc:
            logger.exception("Disagreement comparison failed (%s)", type(exc).__name__)
            return _failure("The claim relationships could not be analyzed. Check model configuration and try again.")

        accepted: list[dict[str, Any]] = []
        used_evidence: list[str] = []
        for finding in draft.findings:
            clean_claims: list[dict[str, Any]] = []
            claim_papers: set[str] = set()
            valid = True
            for claim in finding.claims:
                refs = list(dict.fromkeys(claim.evidence_ids))
                if (
                    claim.document_id not in selected_ids
                    or not claim.claim.strip()
                    or not refs
                    or any(
                        evidence_id not in evidence_documents
                        or str(evidence_documents[evidence_id].metadata.get("document_id", "")) != claim.document_id
                        for evidence_id in refs
                    )
                ):
                    valid = False
                    break
                claim_papers.add(claim.document_id)
                clean_claims.append(
                    {
                        "document_id": claim.document_id,
                        "paper_title": titles.get(claim.document_id, "Unknown paper"),
                        "claim": claim.claim.strip(),
                        "evidence_ids": refs,
                    }
                )
            refs = list(dict.fromkeys(finding.evidence_ids))
            if (
                not valid
                or len(claim_papers) < 2
                or not finding.topic.strip()
                or not finding.explanation.strip()
                or not refs
                or any(evidence_id not in evidence_documents for evidence_id in refs)
            ):
                continue
            used_evidence.extend(refs)
            for claim in clean_claims:
                used_evidence.extend(claim["evidence_ids"])
            accepted.append(
                {
                    "relationship": finding.relationship.value,
                    "relationship_label": RELATIONSHIP_LABELS[finding.relationship],
                    "topic": finding.topic.strip(),
                    "claims": clean_claims,
                    "explanation": finding.explanation.strip(),
                    "evidence_ids": refs,
                }
            )

        citations, citation_by_evidence = build_citation_index(
            list(dict.fromkeys(used_evidence)), evidence_documents
        )
        rendered_findings: list[str] = []
        supported_findings: list[dict[str, Any]] = []
        for finding in accepted:
            claim_lines: list[str] = []
            for claim in finding["claims"]:
                labels = _citation_labels(claim["evidence_ids"], citation_by_evidence)
                if not labels:
                    claim_lines = []
                    break
                claim_lines.append(
                    f"- **{claim['paper_title']}:** {claim['claim']} "
                    + " ".join(f"[{label}]" for label in labels)
                )
            finding_labels = _citation_labels(finding["evidence_ids"], citation_by_evidence)
            if not claim_lines or not finding_labels:
                continue
            supported_findings.append(finding)
            rendered_findings.append(
                f"**{finding['relationship_label']} — {finding['topic']}**\n"
                + "\n".join(claim_lines)
                + f"\n- **Analysis:** {finding['explanation']} "
                + " ".join(f"[{label}]" for label in finding_labels)
            )

        topic = (draft.research_topic or "").strip()
        if not supported_findings:
            return {
                "generated_response": INSUFFICIENT_DISAGREEMENT,
                "citations": [],
                "structured_output": {
                    "research_topic": topic or None,
                    "findings": [],
                },
                "task_status": "insufficient_evidence",
                "errors": [],
            }
        return {
            "generated_response": "\n\n".join(rendered_findings),
            "citations": citations,
            "structured_output": {
                "research_topic": topic or supported_findings[0]["topic"],
                "findings": supported_findings,
            },
            "task_status": "completed",
            "errors": [],
        }

    builder = StateGraph(ResearchState)
    builder.add_node("load_selected_papers", load_papers)
    builder.add_node("extract_paper_claims", extract_claims)
    builder.add_node("compare_claim_relationships", analyze_relationships)
    builder.add_edge(START, "load_selected_papers")
    builder.add_conditional_edges(
        "load_selected_papers",
        _route_has_documents,
        {"extract": "extract_paper_claims", "finish": END},
    )
    builder.add_conditional_edges(
        "extract_paper_claims",
        _route_has_claims,
        {"compare": "compare_claim_relationships", "finish": END},
    )
    builder.add_edge("compare_claim_relationships", END)
    return builder.compile()


def _citation_labels(evidence_ids: list[str], mapping: dict[str, str]) -> list[str]:
    return list(dict.fromkeys(mapping[evidence_id] for evidence_id in evidence_ids if evidence_id in mapping))


def _route_has_documents(state: ResearchState) -> str:
    return "extract" if state.get("retrieved_documents") else "finish"


def _route_has_claims(state: ResearchState) -> str:
    return "compare" if state.get("disagreement_map_outputs") else "finish"


def _failure(message: str) -> dict[str, object]:
    return {
        "retrieved_documents": [],
        "generated_response": None,
        "citations": [],
        "structured_output": None,
        "task_status": "failed",
        "errors": [message],
    }


def _insufficient(documents: list[Document]) -> dict[str, object]:
    return {
        "retrieved_documents": documents,
        "generated_response": INSUFFICIENT_DISAGREEMENT,
        "citations": [],
        "structured_output": {"research_topic": None, "findings": []},
        "task_status": "insufficient_evidence",
        "errors": [],
    }
