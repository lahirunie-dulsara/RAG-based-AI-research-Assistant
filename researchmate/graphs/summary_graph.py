"""Hierarchical, evidence-linked single-paper summarization workflow."""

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
from researchmate.prompts.summary_prompts import SUMMARY_MAP_PROMPT, SUMMARY_REDUCE_PROMPT
from researchmate.schemas.research_schemas import PaperSummary, SummaryMapDraft
from researchmate.services.citation_service import build_citation_index
from researchmate.services.llm_service import create_chat_model

logger = logging.getLogger(__name__)
SUMMARY_INSUFFICIENT = "Insufficient extracted evidence was available to summarize this paper."
FIELD_LABELS = {
    "research_objective": "Research objective",
    "research_problem": "Research problem",
    "methodology": "Methodology",
    "dataset": "Dataset",
    "experimental_setup": "Experimental setup",
    "evaluation_metrics": "Evaluation metrics",
    "main_findings": "Main findings",
    "limitations": "Limitations",
    "conclusion": "Conclusion",
}


def build_summary_graph(
    settings: Settings | None = None,
    *,
    paper_service: PaperService | None = None,
    chat_model: BaseChatModel | None = None,
    map_generator: Callable[[dict[str, str]], SummaryMapDraft] | None = None,
    reduce_generator: Callable[[dict[str, str]], PaperSummary] | None = None,
):
    """Build a map-reduce summary graph; model and file access are lazy by default."""
    resolved_settings = settings or get_settings()

    def load_and_chunk(state: ResearchState) -> dict[str, object]:
        selected = state.get("selected_document_ids") or []
        if len(selected) != 1:
            return _failure("Select exactly one paper to summarize.")
        try:
            service = paper_service or PaperService(resolved_settings)
            record = service.repository.get(selected[0])
            if record is None:
                return _failure("The selected paper is not available in the local registry.")
            pages = service.load_pages(selected[0])
            result = chunk_pages(
                pages,
                document_id=record.document_id,
                file_hash=record.file_hash,
                chunk_size=resolved_settings.chunk_size,
                chunk_overlap=resolved_settings.chunk_overlap,
            )
            if not result.chunks:
                return _insufficient([])
            return {
                "retrieved_documents": result.chunks,
                "summary_map_outputs": [],
                "task_status": "summary_source_loaded",
                "errors": [],
            }
        except Exception as exc:
            logger.exception("Summary source loading failed (%s)", type(exc).__name__)
            return _failure("The selected paper could not be loaded for summarization.")

    def map_chunks(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        outputs: list[dict[str, Any]] = []
        try:
            for index, document in enumerate(documents, start=1):
                evidence_id = f"E{index}"
                values = {
                    "paper_title": str(document.metadata.get("paper_title", "Unknown paper")),
                    "page_number": str(document.metadata.get("page_number", "unknown")),
                    "chunk": document.page_content,
                }
                if map_generator is not None:
                    draft = map_generator(values)
                else:
                    model = chat_model or create_chat_model(resolved_settings)
                    structured: Runnable[Any, SummaryMapDraft] = model.with_structured_output(
                        SummaryMapDraft
                    )
                    draft = (SUMMARY_MAP_PROMPT | structured).invoke(values)
                if not isinstance(draft, SummaryMapDraft):
                    draft = SummaryMapDraft.model_validate(draft)
                observations = [item.strip() for item in draft.observations if item.strip()]
                if observations:
                    outputs.append({"evidence_id": evidence_id, "observations": observations})
        except Exception as exc:
            logger.exception("Summary map step failed (%s)", type(exc).__name__)
            return _failure("A paper section could not be summarized. Check model configuration and try again.")
        if not outputs:
            return _insufficient(documents)
        return {"summary_map_outputs": outputs, "task_status": "summary_mapped", "errors": []}

    def reduce_summary(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        evidence_documents = {
            f"E{index}": document for index, document in enumerate(documents, start=1)
        }
        outputs = state.get("summary_map_outputs", [])
        observations = "\n".join(
            f"[{entry['evidence_id']}] {text}"
            for entry in outputs
            for text in entry.get("observations", [])
        )
        title = str(documents[0].metadata.get("paper_title", "Selected paper"))
        values = {"paper_title": title, "observations": observations}
        try:
            if reduce_generator is not None:
                draft = reduce_generator(values)
            else:
                model = chat_model or create_chat_model(resolved_settings)
                structured: Runnable[Any, PaperSummary] = model.with_structured_output(PaperSummary)
                draft = (SUMMARY_REDUCE_PROMPT | structured).invoke(values)
            if not isinstance(draft, PaperSummary):
                draft = PaperSummary.model_validate(draft)
        except Exception as exc:
            logger.exception("Summary reduce step failed (%s)", type(exc).__name__)
            return _failure("The final paper summary could not be generated. Check model configuration and try again.")

        valid_fields: dict[str, dict[str, object]] = {}
        used_evidence: list[str] = []
        for field_name in FIELD_LABELS:
            item = getattr(draft, field_name)
            if item is None:
                continue
            evidence_ids = list(dict.fromkeys(item.evidence_ids))
            if not item.text.strip() or not evidence_ids or any(
                evidence_id not in evidence_documents for evidence_id in evidence_ids
            ):
                continue
            valid_fields[field_name] = {
                "text": item.text.strip(),
                "evidence_ids": evidence_ids,
            }
            used_evidence.extend(evidence_ids)

        citations, citation_by_evidence = build_citation_index(
            list(dict.fromkeys(used_evidence)), evidence_documents
        )
        supported_fields: dict[str, dict[str, object]] = {}
        lines: list[str] = []
        for field_name, item in valid_fields.items():
            labels = list(
                dict.fromkeys(
                    citation_by_evidence[evidence_id]
                    for evidence_id in item["evidence_ids"]
                    if evidence_id in citation_by_evidence
                )
            )
            if not labels:
                continue
            supported_fields[field_name] = item
            lines.append(
                f"**{FIELD_LABELS[field_name]}:** {item['text']} "
                + " ".join(f"[{label}]" for label in labels)
            )
        if not lines:
            return _insufficient(documents)
        return {
            "generated_response": "\n\n".join(lines),
            "citations": citations,
            "structured_output": {"paper_title": title, "summary": supported_fields},
            "task_status": "completed",
            "errors": [],
        }

    builder = StateGraph(ResearchState)
    builder.add_node("load_and_chunk_paper", load_and_chunk)
    builder.add_node("map_paper_chunks", map_chunks)
    builder.add_node("reduce_paper_summary", reduce_summary)
    builder.add_edge(START, "load_and_chunk_paper")
    builder.add_conditional_edges(
        "load_and_chunk_paper",
        _route_after_load,
        {"map": "map_paper_chunks", "finish": END},
    )
    builder.add_conditional_edges(
        "map_paper_chunks",
        _route_after_map,
        {"reduce": "reduce_paper_summary", "finish": END},
    )
    builder.add_edge("reduce_paper_summary", END)
    return builder.compile()


def _route_after_load(state: ResearchState) -> str:
    return "map" if state.get("retrieved_documents") else "finish"


def _route_after_map(state: ResearchState) -> str:
    return "reduce" if state.get("summary_map_outputs") else "finish"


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
        "generated_response": SUMMARY_INSUFFICIENT,
        "citations": [],
        "structured_output": None,
        "task_status": "insufficient_evidence",
        "errors": [],
    }
