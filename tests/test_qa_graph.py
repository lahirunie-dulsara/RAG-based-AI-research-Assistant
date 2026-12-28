"""Tests for grounded QA graph behavior with local mocked dependencies."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document

from researchmate.config import Settings
from researchmate.graphs.main_graph import GraphRuntime, build_main_graph
from researchmate.graphs.qa_graph import INSUFFICIENT_EVIDENCE_MESSAGE, build_qa_graph
from researchmate.retrieval.retrieval_tools import RetrievedPassage
from researchmate.schemas.research_schemas import AnswerClaim, AnswerDraft


class FakeRetrieverService:
    def __init__(self, passages: Sequence[RetrievedPassage]) -> None:
        self.passages = list(passages)
        self.calls: list[tuple[str, list[str] | None, int | None]] = []

    def retrieve(
        self,
        query: str,
        selected_document_ids: Sequence[str] | None,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append((query, list(selected_document_ids) if selected_document_ids is not None else None, top_k))
        if selected_document_ids is None:
            return self.passages
        return [
            passage
            for passage in self.passages
            if passage.document_id in selected_document_ids
        ][:top_k]


class QAGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.document = Document(
            page_content="The study evaluated the model on Dataset A and reported improved recall.",
            metadata={
                "document_id": "a" * 32,
                "paper_title": "Retrieval Study",
                "page_number": 9,
                "chunk_id": "chunk-actual-9",
            },
        )
        self.passage = RetrievedPassage(self.document, distance=0.12)
        self.retriever = FakeRetrieverService([self.passage])

    def test_answer_is_claim_based_and_cited_from_real_metadata(self) -> None:
        def generate(values: dict[str, str]) -> AnswerDraft:
            self.assertIn("Dataset A", values["evidence"])
            self.assertIn("page 9", values["evidence"])
            return AnswerDraft(
                claims=[
                    AnswerClaim(
                        statement="The study evaluated the model on Dataset A.",
                        evidence_ids=["E1"],
                        claim_type="finding",
                    )
                ]
            )

        graph = build_qa_graph(
            retriever_service=self.retriever,
            answer_generator=generate,
        )
        result = graph.invoke(
            {
                "user_query": "Which dataset did the study use?",
                "selected_document_ids": ["a" * 32],
                "conversation_history": [],
            }
        )

        self.assertIn("[C1]", result["generated_response"])
        self.assertEqual(result["citations"][0]["document_id"], "a" * 32)
        self.assertEqual(result["citations"][0]["paper_title"], "Retrieval Study")
        self.assertEqual(result["citations"][0]["page_number"], 9)
        self.assertEqual(result["citations"][0]["chunk_id"], "chunk-actual-9")
        self.assertEqual(result["citations"][0]["quote"], self.document.page_content)
        self.assertEqual(self.retriever.calls[0][1], ["a" * 32])

    def test_follow_up_history_is_given_to_answer_generator(self) -> None:
        prompt_inputs: list[dict[str, str]] = []

        def generate(values: dict[str, str]) -> AnswerDraft:
            prompt_inputs.append(values)
            return AnswerDraft(
                claims=[AnswerClaim(statement="Supported follow-up.", evidence_ids=["E1"])]
            )

        graph = build_qa_graph(
            retriever_service=self.retriever,
            answer_generator=generate,
        )
        graph.invoke(
            {
                "user_query": "What about recall?",
                "conversation_history": [
                    {"role": "user", "content": "What did the paper measure?"},
                    {"role": "assistant", "content": "It measured retrieval quality."},
                    {"role": "user", "content": "What about recall?"},
                ],
            }
        )

        self.assertIn("retrieval quality", prompt_inputs[0]["conversation_history"])
        self.assertNotIn("What about recall?", prompt_inputs[0]["conversation_history"])
        self.assertEqual(prompt_inputs[0]["question"], "What about recall?")

    def test_no_retrieved_evidence_skips_model_and_reports_insufficiency(self) -> None:
        empty_retriever = FakeRetrieverService([])
        called = False

        def generate(_: dict[str, str]) -> AnswerDraft:
            nonlocal called
            called = True
            return AnswerDraft()

        graph = build_qa_graph(
            retriever_service=empty_retriever,
            answer_generator=generate,
        )
        result = graph.invoke({"user_query": "What did the study conclude?"})

        self.assertEqual(result["generated_response"], INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(result["task_status"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])
        self.assertFalse(called)

    def test_model_cannot_create_a_citation_with_an_unknown_evidence_id(self) -> None:
        graph = build_qa_graph(
            retriever_service=self.retriever,
            answer_generator=lambda _: AnswerDraft(
                claims=[
                    AnswerClaim(
                        statement="An unsupported claim.",
                        evidence_ids=["E999"],
                    )
                ]
            ),
        )
        result = graph.invoke({"user_query": "What happened?"})

        self.assertEqual(result["generated_response"], INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["task_status"], "insufficient_evidence")

    def test_sqlite_graph_checkpoints_retrieved_documents_and_citations(self) -> None:
        qa_graph = build_qa_graph(
            retriever_service=self.retriever,
            answer_generator=lambda _: AnswerDraft(
                claims=[AnswerClaim(statement="Checkpointed evidence.", evidence_ids=["E1"])]
            ),
        )
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(
                uploads_dir=Path(folder) / "uploads",
                chroma_dir=Path(folder) / "chroma",
                checkpoint_db=Path(folder) / "checkpoints.sqlite",
                paper_registry_path=Path(folder) / "papers.json",
            )
            with GraphRuntime(settings, qa_workflow=qa_graph) as runtime:
                result = runtime.invoke(
                    {"user_query": "What was reported?", "task_type": "qa"},
                    thread_id="qa-evidence-thread",
                )

        self.assertEqual(result["task_status"], "completed")
        self.assertEqual(len(result["retrieved_documents"]), 1)
        self.assertEqual(result["citations"][0]["chunk_id"], "chunk-actual-9")
        self.assertEqual(result["conversation_history"][-1].content, result["generated_response"])
    def test_main_graph_uses_qa_subgraph_for_qa_route(self) -> None:
        qa_graph = build_qa_graph(
            retriever_service=self.retriever,
            answer_generator=lambda _: AnswerDraft(
                claims=[AnswerClaim(statement="Grounded in QA subgraph.", evidence_ids=["E1"])]
            ),
        )
        graph = build_main_graph(qa_workflow=qa_graph)
        result = graph.invoke(
            {"user_query": "What did it report?", "task_type": "qa"},
            {"configurable": {"thread_id": "qa-integration"}},
        )

        self.assertEqual(result["task_status"], "completed")
        self.assertIn("Grounded in QA subgraph", result["generated_response"])
        self.assertEqual(len(result["citations"]), 1)


if __name__ == "__main__":
    unittest.main()


