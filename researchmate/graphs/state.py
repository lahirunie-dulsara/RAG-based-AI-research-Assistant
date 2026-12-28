"""Typed state shared by ResearchMate LangGraph workflows."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

TaskType = Literal["qa", "summary", "comparison", "disagreement"]


class Citation(TypedDict, total=False):
    citation_id: str
    document_id: str
    paper_title: str
    page_number: int
    chunk_id: str
    quote: str


class ResearchState(TypedDict, total=False):
    """Conversation and evidence state checkpointed per LangGraph thread."""

    user_query: str
    selected_document_ids: list[str]
    task_type: TaskType | None
    retrieved_documents: list[Document]
    summary_map_outputs: list[dict[str, Any]]
    comparison_map_outputs: list[dict[str, Any]]
    disagreement_map_outputs: list[dict[str, Any]]
    conversation_history: Annotated[list[BaseMessage], add_messages]
    generated_response: str | None
    citations: list[Citation]
    structured_output: dict[str, Any] | None
    errors: list[str]
    evidence_validated: bool
    task_status: str
