"""Tests for LangGraph routing, evidence validation, and thread persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from researchmate.config import Settings
from researchmate.graphs.main_graph import GraphRuntime, build_main_graph
from researchmate.graphs.nodes import evidence_validation_node, workflow_not_ready_node
from researchmate.graphs.routing import route_by_task_type


class GraphTests(unittest.TestCase):
    def test_graph_routes_each_explicit_task_type(self) -> None:
        graph = build_main_graph(
            checkpointer=InMemorySaver(),
            qa_workflow=workflow_not_ready_node,
            summary_workflow=workflow_not_ready_node,
            comparison_workflow=workflow_not_ready_node,
            disagreement_workflow=workflow_not_ready_node,
        )
        expected = {
            "qa": "The qa workflow is not implemented yet.",
            "summary": "The summary workflow is not implemented yet.",
            "comparison": "The comparison workflow is not implemented yet.",
            "disagreement": "The disagreement workflow is not implemented yet.",
        }

        for index, (task_type, message) in enumerate(expected.items()):
            with self.subTest(task_type=task_type):
                result = graph.invoke(
                    {"user_query": "A research question", "task_type": task_type},
                    {"configurable": {"thread_id": f"route-{index}"}},
                )
                self.assertEqual(result["task_type"], task_type)
                self.assertIn(message, result["errors"])
                self.assertIsNone(result["generated_response"])
                self.assertEqual(result["task_status"], "not_implemented")

    def test_default_and_invalid_task_routing_are_deterministic(self) -> None:
        self.assertEqual(route_by_task_type({"task_type": None}), "qa")
        self.assertEqual(route_by_task_type({"task_type": "invalid"}), "qa")
        graph = build_main_graph(
            checkpointer=InMemorySaver(),
            qa_workflow=workflow_not_ready_node,
            summary_workflow=workflow_not_ready_node,
            comparison_workflow=workflow_not_ready_node,
            disagreement_workflow=workflow_not_ready_node,
        )
        result = graph.invoke(
            {"user_query": "Question", "task_type": "made-up"},
            {"configurable": {"thread_id": "invalid-task"}},
        )
        self.assertEqual(result["task_type"], "qa")
        self.assertTrue(any("Unsupported task type" in error for error in result["errors"]))

    def test_evidence_validation_keeps_only_real_retrieved_sources(self) -> None:
        document = Document(
            page_content="Supported passage.",
            metadata={"document_id": "a" * 32, "page_number": 7, "chunk_id": "chunk-1"},
        )
        supported = {"document_id": "a" * 32, "page_number": 7, "chunk_id": "chunk-1"}
        unsupported = {"document_id": "b" * 32, "page_number": 4, "chunk_id": "invented"}
        result = evidence_validation_node(
            {
                "retrieved_documents": [document],
                "citations": [supported, unsupported],
                "generated_response": "A supported finding.",
            }
        )
        self.assertEqual(result["citations"], [supported])
        self.assertEqual(result["generated_response"], "A supported finding.")
        self.assertTrue(result["evidence_validated"])

    def test_uncited_response_is_blocked(self) -> None:
        result = evidence_validation_node(
            {"retrieved_documents": [], "citations": [], "generated_response": "Uncited."}
        )
        self.assertIsNone(result["generated_response"])
        self.assertTrue(any("no citation matched" in error for error in result["errors"]))

    def test_sqlite_checkpoints_persist_by_thread_and_isolate_histories(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(
                uploads_dir=Path(folder) / "uploads",
                chroma_dir=Path(folder) / "chroma",
                checkpoint_db=Path(folder) / "checkpoints.sqlite",
                paper_registry_path=Path(folder) / "papers.json",
            )
            with GraphRuntime(settings, qa_workflow=workflow_not_ready_node) as runtime:
                first = runtime.invoke(
                    {"user_query": "First question", "task_type": "qa"},
                    thread_id="session-a",
                )
                self.assertEqual(len(first["conversation_history"]), 1)

            with GraphRuntime(settings, qa_workflow=workflow_not_ready_node) as restarted_runtime:
                second = restarted_runtime.invoke(
                    {"user_query": "Follow-up", "task_type": "qa"},
                    thread_id="session-a",
                )
                other = restarted_runtime.invoke(
                    {"user_query": "Separate user", "task_type": "qa"},
                    thread_id="session-b",
                )

            self.assertEqual(len(second["conversation_history"]), 2)
            self.assertEqual(len(other["conversation_history"]), 1)
            self.assertEqual(
                [message.content for message in second["conversation_history"]],
                ["First question", "Follow-up"],
            )

    def test_runtime_requires_nonempty_thread_id(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(checkpoint_db=Path(folder) / "checkpoints.sqlite")
            with GraphRuntime(settings, qa_workflow=workflow_not_ready_node) as runtime:
                with self.assertRaisesRegex(ValueError, "thread_id"):
                    runtime.invoke({"user_query": "Question"}, thread_id=" ")


if __name__ == "__main__":
    unittest.main()
