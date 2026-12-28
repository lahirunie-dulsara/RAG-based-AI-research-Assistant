"""Grounded question-answering subgraph."""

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
from researchmate.prompts.qa_prompts import QA_PROMPT, format_conversation_history
from researchmate.retrieval.retriever import RetrieverService
from researchmate.schemas.research_schemas import AnswerDraft
from researchmate.services.citation_service import build_citation_index
from researchmate.services.llm_service import create_chat_model

logger = logging.getLogger(__name__)
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence was retrieved from the selected papers to answer this question."
)


def build_qa_graph(
    settings: Settings | None = None,
    *,
    retriever_service: RetrieverService | None = None,
    chat_model: BaseChatModel | None = None,
    answer_generator: Callable[[dict[str, str]], AnswerDraft] | None = None,
):
    """Build QA nodes; real retrieval and model clients are resolved only at invocation."""
    resolved_settings = settings or get_settings()

    def retrieve_evidence(state: ResearchState) -> dict[str, object]:
        query = state.get("user_query", "")
        if not isinstance(query, str) or not query.strip():
            return {
                "retrieved_documents": [],
                "task_status": "failed",
                "errors": ["A non-empty research question is required."],
            }
        try:
            service = retriever_service or RetrieverService(resolved_settings)
            passages = service.retrieve(
                query,
                state.get("selected_document_ids"),
                top_k=resolved_settings.retrieval_top_k,
            )
        except Exception as exc:
            logger.exception("QA retrieval failed (%s)", type(exc).__name__)
            return {
                "retrieved_documents": [],
                "task_status": "failed",
                "errors": ["Evidence retrieval failed. Check model configuration and try again."],
            }

        documents = [passage.document for passage in passages]
        if not documents:
            return {
                "retrieved_documents": [],
                "generated_response": INSUFFICIENT_EVIDENCE_MESSAGE,
                "citations": [],
                "structured_output": {"claims": [], "insufficient_evidence": True},
                "task_status": "insufficient_evidence",
                "errors": [],
            }
        return {
            "retrieved_documents": documents,
            "task_status": "evidence_retrieved",
            "errors": [],
        }

    def generate_grounded_answer(state: ResearchState) -> dict[str, object]:
        documents = state.get("retrieved_documents", [])
        evidence_documents = {
            f"E{index}": document for index, document in enumerate(documents, start=1)
        }
        evidence_text = "\n\n".join(
            _format_evidence(evidence_id, document)
            for evidence_id, document in evidence_documents.items()
        )
        history = format_conversation_history(state.get("conversation_history", []))
        prompt_values = {
            "conversation_history": history,
            "question": state.get("user_query", ""),
            "evidence_ids": ", ".join(evidence_documents),
            "evidence": evidence_text,
        }

        try:
            if answer_generator is not None:
                draft = answer_generator(prompt_values)
            else:
                model = chat_model or create_chat_model(resolved_settings)
                structured_model: Runnable[Any, AnswerDraft] = model.with_structured_output(
                    AnswerDraft
                )
                draft = (QA_PROMPT | structured_model).invoke(prompt_values)
            if not isinstance(draft, AnswerDraft):
                draft = AnswerDraft.model_validate(draft)
        except Exception as exc:
            logger.exception("QA answer generation failed (%s)", type(exc).__name__)
            return {
                "generated_response": None,
                "citations": [],
                "structured_output": None,
                "task_status": "failed",
                "errors": ["Answer generation failed. Check model configuration and try again."],
            }

        supported_claims: list[tuple[str, str, list[str]]] = []
        all_used_evidence: list[str] = []
        for claim in draft.claims:
            refs = list(dict.fromkeys(claim.evidence_ids))
            if not claim.statement.strip() or not refs or any(ref not in evidence_documents for ref in refs):
                continue
            supported_claims.append((claim.statement.strip(), claim.claim_type, refs))
            all_used_evidence.extend(refs)

        citations, citation_by_evidence = build_citation_index(
            list(dict.fromkeys(all_used_evidence)), evidence_documents
        )
        rendered_claims: list[str] = []
        for statement, claim_type, refs in supported_claims:
            labels = list(dict.fromkeys(citation_by_evidence[ref] for ref in refs if ref in citation_by_evidence))
            if not labels:
                continue
            prefix = "Interpretation: " if claim_type == "interpretation" else ""
            citation_text = " ".join(f"[{label}]" for label in labels)
            rendered_claims.append(f"{prefix}{statement} {citation_text}")

        if not rendered_claims:
            return {
                "generated_response": INSUFFICIENT_EVIDENCE_MESSAGE,
                "citations": [],
                "structured_output": draft.model_dump(mode="json"),
                "task_status": "insufficient_evidence",
                "errors": [],
            }

        response = "\n\n".join(rendered_claims)
        if draft.insufficient_evidence:
            response += "\n\nInsufficient evidence was found to answer the remaining parts of the question."
        return {
            "generated_response": response,
            "citations": citations,
            "structured_output": draft.model_dump(mode="json"),
            "task_status": "completed",
            "errors": [],
        }

    builder = StateGraph(ResearchState)
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_node("generate_grounded_answer", generate_grounded_answer)
    builder.add_edge(START, "retrieve_evidence")
    builder.add_conditional_edges(
        "retrieve_evidence",
        _route_after_retrieval,
        {"answer": "generate_grounded_answer", "finish": END},
    )
    builder.add_edge("generate_grounded_answer", END)
    return builder.compile()


def _route_after_retrieval(state: ResearchState) -> str:
    return "answer" if state.get("retrieved_documents") else "finish"


def _format_evidence(evidence_id: str, document: Document) -> str:
    title = document.metadata.get("paper_title", "Unknown paper")
    page_number = document.metadata.get("page_number", "unknown")
    chunk_id = document.metadata.get("chunk_id", "unknown")
    return (
        f"[{evidence_id}] {title} | page {page_number} | chunk {chunk_id}\n"
        f"{document.page_content}"
    )

