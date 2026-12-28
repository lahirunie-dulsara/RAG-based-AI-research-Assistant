"""Controlled, evidence-linked cross-paper comparison workflow."""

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
from researchmate.prompts.comparison_prompts import (
    COMPARISON_MAP_PROMPT,
    COMPARISON_REDUCE_PROMPT,
)
from researchmate.schemas.research_schemas import ComparisonMapDraft, PaperComparison
from researchmate.services.citation_service import build_citation_index
from researchmate.services.llm_service import create_chat_model

logger = logging.getLogger(__name__)
NOT_REPORTED = "Not reported in the available extracted evidence."
INSUFFICIENT_COMPARISON = (
    "Insufficient extracted evidence was available to compare the selected papers."
)
DIMENSION_LABELS = {
    "research_objective": "Research objectives",
    "methodology": "Methodologies",
    "model_architecture": "Model architectures",
    "dataset": "Datasets",
    "experimental_conditions": "Experimental conditions",
    "evaluation_metrics": "Evaluation metrics",
    "main_findings": "Main findings",
    "reported_results": "Reported results",
    "limitations": "Limitations",
}


def build_comparison_graph(
    settings: Settings | None = None,
    *,
    paper_service: PaperService | None = None,
    chat_model: BaseChatModel | None = None,
    map_generator: Callable[[dict[str, str]], ComparisonMapDraft] | None = None,
    reduce_generator: Callable[[dict[str, str]], PaperComparison] | None = None,
):
    """Build map-reduce comparison over only the explicitly selected papers."""
    resolved_settings = settings or get_settings()

    def load_selected_papers(state: ResearchState) -> dict[str, object]:
        selected = list(dict.fromkeys(state.get("selected_document_ids") or []))
        if len(selected) < 2:
            return _failure("Select at least two papers to compare.")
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
                "comparison_map_outputs": [],
                "task_status": "comparison_sources_loaded",
                "errors": [],
            }
        except Exception as exc:
            logger.exception("Comparison source loading failed (%s)", type(exc).__name__)
            return _failure("The selected papers could not be loaded for comparison.")

    def map_chunks(state: ResearchState) -> dict[str, object]:
        outputs: list[dict[str, str]] = []
        documents = state.get("retrieved_documents", [])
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
                    structured: Runnable[Any, ComparisonMapDraft] = model.with_structured_output(
                        ComparisonMapDraft
                    )
                    draft = (COMPARISON_MAP_PROMPT | structured).invoke(values)
                if not isinstance(draft, ComparisonMapDraft):
                    draft = ComparisonMapDraft.model_validate(draft)
                for observation in draft.observations:
                    cleaned = observation.strip()
                    if cleaned:
                        outputs.append(
                            {
                                "evidence_id": f"E{index}",
                                "document_id": values["document_id"],
                                "observation": cleaned,
                            }
                        )
        except Exception as exc:
            logger.exception("Comparison map step failed (%s)", type(exc).__name__)
            return _failure("A selected paper section could not be analyzed. Check model configuration and try again.")
        if not outputs:
            return _insufficient(documents)
        return {
            "comparison_map_outputs": outputs,
            "task_status": "comparison_mapped",
            "errors": [],
        }

    def reduce_comparison(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        evidence_documents = {
            f"E{index}": document for index, document in enumerate(documents, start=1)
        }
        selected_ids = list(dict.fromkeys(state.get("selected_document_ids") or []))
        titles: dict[str, str] = {}
        for document in documents:
            document_id = str(document.metadata.get("document_id", ""))
            if document_id in selected_ids:
                titles.setdefault(
                    document_id,
                    str(document.metadata.get("paper_title", "Unknown paper")),
                )
        mapped = state.get("comparison_map_outputs", [])
        observations = "\n".join(
            f"[{entry['evidence_id']}] {entry['document_id']} — {entry['observation']}"
            for entry in mapped
        )
        papers = "\n".join(f"{document_id}: {titles.get(document_id, 'Unknown paper')}" for document_id in selected_ids)
        values = {"papers": papers, "observations": observations}
        try:
            if reduce_generator is not None:
                draft = reduce_generator(values)
            else:
                model = chat_model or create_chat_model(resolved_settings)
                structured: Runnable[Any, PaperComparison] = model.with_structured_output(
                    PaperComparison
                )
                draft = (COMPARISON_REDUCE_PROMPT | structured).invoke(values)
            if not isinstance(draft, PaperComparison):
                draft = PaperComparison.model_validate(draft)
        except Exception as exc:
            logger.exception("Comparison reduce step failed (%s)", type(exc).__name__)
            return _failure("The cross-paper comparison could not be generated. Check model configuration and try again.")

        cells: dict[str, dict[str, dict[str, Any]]] = {}
        used_evidence: list[str] = []
        for dimension in draft.dimensions:
            entries = cells.setdefault(dimension.name, {})
            for entry in dimension.entries:
                if entry.document_id not in selected_ids:
                    continue
                evidence_ids = list(dict.fromkeys(entry.evidence_ids))
                if (
                    not entry.value
                    or not entry.value.strip()
                    or not evidence_ids
                    or any(evidence_id not in evidence_documents for evidence_id in evidence_ids)
                ):
                    continue
                entries[entry.document_id] = {
                    "value": entry.value.strip(),
                    "evidence_ids": evidence_ids,
                }
                used_evidence.extend(evidence_ids)

        valid_notes: list[dict[str, Any]] = []
        for note in draft.comparison_notes:
            evidence_ids = list(dict.fromkeys(note.evidence_ids))
            if note.text.strip() and evidence_ids and all(
                evidence_id in evidence_documents for evidence_id in evidence_ids
            ):
                valid_notes.append({"text": note.text.strip(), "evidence_ids": evidence_ids})
                used_evidence.extend(evidence_ids)

        citations, citation_by_evidence = build_citation_index(
            list(dict.fromkeys(used_evidence)), evidence_documents
        )
        structured_dimensions: list[dict[str, Any]] = []
        rendered: list[str] = []
        for dimension_name, label in DIMENSION_LABELS.items():
            source_cells = cells.get(dimension_name, {})
            structured_entries: list[dict[str, Any]] = []
            rendered_entries: list[str] = []
            for document_id in selected_ids:
                cell = source_cells.get(document_id)
                evidence_ids = cell["evidence_ids"] if cell else []
                citation_ids = list(
                    dict.fromkeys(
                        citation_by_evidence[evidence_id]
                        for evidence_id in evidence_ids
                        if evidence_id in citation_by_evidence
                    )
                )
                if cell and citation_ids:
                    value = cell["value"]
                    used_ids = evidence_ids
                    rendered_value = f"{value} " + " ".join(
                        f"[{citation_id}]" for citation_id in citation_ids
                    )
                else:
                    value = NOT_REPORTED
                    used_ids = []
                    rendered_value = value
                structured_entries.append(
                    {
                        "document_id": document_id,
                        "paper_title": titles.get(document_id, "Unknown paper"),
                        "value": value,
                        "evidence_ids": used_ids,
                    }
                )
                rendered_entries.append(
                    f"- **{titles.get(document_id, 'Unknown paper')}:** {rendered_value}"
                )
            structured_dimensions.append(
                {"name": dimension_name, "label": label, "entries": structured_entries}
            )
            rendered.append(f"**{label}**\n" + "\n".join(rendered_entries))

        rendered_notes: list[str] = []
        supported_notes: list[dict[str, Any]] = []
        for note in valid_notes:
            citation_ids = list(
                dict.fromkeys(
                    citation_by_evidence[evidence_id]
                    for evidence_id in note["evidence_ids"]
                    if evidence_id in citation_by_evidence
                )
            )
            if citation_ids:
                supported_notes.append(note)
                rendered_notes.append(
                    f"- {note['text']} " + " ".join(f"[{citation_id}]" for citation_id in citation_ids)
                )
        if rendered_notes:
            rendered.append("**Comparability notes**\n" + "\n".join(rendered_notes))

        has_reported_values = any(
            entry["evidence_ids"]
            for dimension in structured_dimensions
            for entry in dimension["entries"]
        )
        status = "completed" if has_reported_values else "insufficient_evidence"
        response = "\n\n".join(rendered) if has_reported_values else INSUFFICIENT_COMPARISON
        return {
            "generated_response": response,
            "citations": citations,
            "structured_output": {
                "paper_titles": titles,
                "dimensions": structured_dimensions,
                "comparison_notes": supported_notes,
            },
            "task_status": status,
            "errors": [],
        }

    builder = StateGraph(ResearchState)
    builder.add_node("load_selected_papers", load_selected_papers)
    builder.add_node("map_comparison_evidence", map_chunks)
    builder.add_node("reduce_paper_comparison", reduce_comparison)
    builder.add_edge(START, "load_selected_papers")
    builder.add_conditional_edges(
        "load_selected_papers",
        _route_has_documents,
        {"map": "map_comparison_evidence", "finish": END},
    )
    builder.add_conditional_edges(
        "map_comparison_evidence",
        _route_has_mapped_evidence,
        {"reduce": "reduce_paper_comparison", "finish": END},
    )
    builder.add_edge("reduce_paper_comparison", END)
    return builder.compile()


def _route_has_documents(state: ResearchState) -> str:
    return "map" if state.get("retrieved_documents") else "finish"


def _route_has_mapped_evidence(state: ResearchState) -> str:
    return "reduce" if state.get("comparison_map_outputs") else "finish"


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
        "generated_response": INSUFFICIENT_COMPARISON,
        "citations": [],
        "structured_output": None,
        "task_status": "insufficient_evidence",
        "errors": [],
    }
