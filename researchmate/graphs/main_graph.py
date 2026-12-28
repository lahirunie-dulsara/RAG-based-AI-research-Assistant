"""Main LangGraph workflow and durable SQLite conversation runtime."""

from __future__ import annotations

import os
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from researchmate.config import Settings, get_settings
from researchmate.graphs.nodes import (
    classify_query_node,
    evidence_validation_node,
    response_generation_node,
    workflow_not_ready_node,
)
from researchmate.graphs.routing import route_by_task_type
from researchmate.graphs.state import ResearchState


def build_main_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    qa_workflow: Any | None = None,
    summary_workflow: Any | None = None,
    comparison_workflow: Any | None = None,
    disagreement_workflow: Any | None = None,
):
    """Build the main graph, using grounded QA and summary subgraphs by default."""
    if qa_workflow is None:
        from researchmate.graphs.qa_graph import build_qa_graph

        qa_workflow = build_qa_graph()
    if summary_workflow is None:
        from researchmate.graphs.summary_graph import build_summary_graph

        summary_workflow = build_summary_graph()
    if comparison_workflow is None:
        from researchmate.graphs.comparison_graph import build_comparison_graph

        comparison_workflow = build_comparison_graph()
    if disagreement_workflow is None:
        from researchmate.graphs.disagreement_graph import build_disagreement_graph

        disagreement_workflow = build_disagreement_graph()

    builder = StateGraph(ResearchState)
    builder.add_node("query_classification", classify_query_node)
    builder.add_node("qa_workflow", qa_workflow)
    builder.add_node("summary_workflow", summary_workflow)
    builder.add_node("comparison_workflow", comparison_workflow)
    builder.add_node("disagreement_workflow", disagreement_workflow)
    builder.add_node("evidence_validation", evidence_validation_node)
    builder.add_node("response_generation", response_generation_node)

    builder.add_edge(START, "query_classification")
    builder.add_conditional_edges(
        "query_classification",
        route_by_task_type,
        {
            "qa": "qa_workflow",
            "summary": "summary_workflow",
            "comparison": "comparison_workflow",
            "disagreement": "disagreement_workflow",
        },
    )
    for task_node in (
        "qa_workflow",
        "summary_workflow",
        "comparison_workflow",
        "disagreement_workflow",
    ):
        builder.add_edge(task_node, "evidence_validation")
    builder.add_edge("evidence_validation", "response_generation")
    builder.add_edge("response_generation", END)
    return builder.compile(checkpointer=checkpointer)


class GraphRuntime:
    """Own a SQLite checkpointer and require an isolated LangGraph thread ID."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        qa_workflow: Any | None = None,
        summary_workflow: Any | None = None,
        comparison_workflow: Any | None = None,
        disagreement_workflow: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
        self._checkpointer_context = SqliteSaver.from_conn_string(
            str(self.settings.checkpoint_db)
        )
        self.checkpointer = self._checkpointer_context.__enter__()
        try:
            self.checkpointer.setup()
            self.graph = build_main_graph(
                checkpointer=self.checkpointer,
                qa_workflow=qa_workflow,
                summary_workflow=summary_workflow,
                comparison_workflow=comparison_workflow,
                disagreement_workflow=disagreement_workflow,
            )
        except Exception:
            self._checkpointer_context.__exit__(None, None, None)
            raise
        self._closed = False

    def invoke(self, state: ResearchState, *, thread_id: str) -> ResearchState:
        if self._closed:
            raise RuntimeError("The graph runtime is closed.")
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("A non-empty thread_id is required for conversation isolation.")
        return self.graph.invoke(
            state,
            {"configurable": {"thread_id": thread_id}},
        )

    def close(self) -> None:
        if not self._closed:
            self._checkpointer_context.__exit__(None, None, None)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
