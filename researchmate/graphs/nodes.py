"""Deterministic shared graph nodes and evidence validation."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from researchmate.graphs.state import Citation, ResearchState, TaskType

ALLOWED_TASK_TYPES = {"qa", "summary", "comparison", "disagreement"}


def classify_query_node(state: ResearchState) -> dict[str, object]:
    """Normalize user-selected workflow and reset turn-local evidence fields."""
    requested = state.get("task_type")
    errors: list[str] = []
    if requested is None:
        task_type: TaskType = "qa"
    elif isinstance(requested, str) and requested in ALLOWED_TASK_TYPES:
        task_type = requested  # type: ignore[assignment]
    else:
        task_type = "qa"
        errors.append(f"Unsupported task type: {requested!s}.")

    query = state.get("user_query", "")
    history_update = [HumanMessage(content=query)] if isinstance(query, str) and query.strip() else []
    return {
        "task_type": task_type,
        "conversation_history": history_update,
        "retrieved_documents": [],
        "summary_map_outputs": [],
        "comparison_map_outputs": [],
        "disagreement_map_outputs": [],
        "generated_response": None,
        "citations": [],
        "structured_output": None,
        "errors": errors,
        "evidence_validated": False,
        "task_status": "routed",
    }


def workflow_not_ready_node(state: ResearchState) -> dict[str, object]:
    """Report incomplete task branches without creating research content."""
    task = state.get("task_type") or "qa"
    existing_errors = list(state.get("errors", []))
    existing_errors.append(f"The {task} workflow is not implemented yet.")
    return {
        "errors": existing_errors,
        "generated_response": None,
        "task_status": "not_implemented",
    }


def evidence_validation_node(state: ResearchState) -> dict[str, object]:
    """Keep only citations that match actually retrieved document metadata."""
    documents = state.get("retrieved_documents", [])
    citations = state.get("citations", [])
    response = state.get("generated_response")
    valid_sources: set[tuple[str, int, str]] = set()
    for document in documents:
        try:
            document_id = str(document.metadata["document_id"])
            page_number = int(document.metadata["page_number"])
            chunk_id = str(document.metadata["chunk_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if document_id and chunk_id:
            valid_sources.add((document_id, page_number, chunk_id))

    validated: list[Citation] = []
    for citation in citations:
        try:
            source = (
                str(citation["document_id"]),
                int(citation["page_number"]),
                str(citation["chunk_id"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if source in valid_sources:
            validated.append(citation)

    errors = list(state.get("errors", []))
    if (
        response
        and not validated
        and state.get("task_status") != "insufficient_evidence"
    ):
        response = None
        errors.append("Response blocked: no citation matched retrieved evidence.")
    return {
        "citations": validated,
        "generated_response": response,
        "errors": errors,
        "evidence_validated": True,
    }


def response_generation_node(state: ResearchState) -> dict[str, object]:
    """Append an already grounded response or an insufficiency notice to history."""
    response = state.get("generated_response")
    if not response:
        return {"task_status": state.get("task_status", "incomplete")}
    history_update = [AIMessage(content=response)]
    status = state.get("task_status", "completed")
    return {
        "conversation_history": history_update,
        "task_status": status if status == "insufficient_evidence" else "completed",
    }
