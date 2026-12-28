"""Tests for hierarchical paper summarization with mocked model calls."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

from researchmate.config import Settings
from researchmate.graphs.main_graph import build_main_graph
from researchmate.graphs.summary_graph import SUMMARY_INSUFFICIENT, build_summary_graph
from researchmate.schemas.papers import PaperRecord, PaperStatus
from researchmate.schemas.research_schemas import PaperSummary, SummaryItem, SummaryMapDraft


class FakePaperService:
    def __init__(self, pages: list[Document]) -> None:
        self.pages = pages
        record = PaperRecord(
            document_id="a" * 32,
            paper_title="Evaluation of Retrieval Systems",
            original_filename="evaluation.pdf",
            file_hash="b" * 64,
            status=PaperStatus.PROCESSED,
            page_count=len(pages),
        )
        self.repository = SimpleNamespace(get=lambda paper_id: record if paper_id == record.document_id else None)

    def load_pages(self, document_id: str) -> list[Document]:
        if document_id != "a" * 32:
            raise ValueError("missing paper")
        return self.pages


def make_pages() -> list[Document]:
    common = {"document_id": "a" * 32, "paper_title": "Evaluation of Retrieval Systems"}
    return [
        Document(
            page_content="We investigate whether reranking improves retrieval quality. " * 5,
            metadata={**common, "page_number": 2},
        ),
        Document(
            page_content="The experiment uses Dataset B. Recall is the primary metric. " * 5,
            metadata={**common, "page_number": 8},
        ),
    ]


class SummaryGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FakePaperService(make_pages())
        self.settings = Settings(chunk_size=200, chunk_overlap=20)

    def test_map_reduce_summary_is_structured_and_cited_from_source_pages(self) -> None:
        mapped: list[dict[str, str]] = []

        def map_chunk(values: dict[str, str]) -> SummaryMapDraft:
            mapped.append(values)
            return SummaryMapDraft(observations=[values["chunk"][:75]])

        def reduce(values: dict[str, str]) -> PaperSummary:
            self.assertIn("[E1]", values["observations"])
            self.assertIn("[E3]", values["observations"])
            return PaperSummary(
                research_objective=SummaryItem(
                    text="The paper studies reranking for retrieval quality.", evidence_ids=["E1"]
                ),
                dataset=SummaryItem(text="Dataset B was used.", evidence_ids=["E3"]),
                evaluation_metrics=SummaryItem(
                    text="Recall is the primary metric.", evidence_ids=["E3"]
                ),
            )

        graph = build_summary_graph(
            self.settings,
            paper_service=self.service,
            map_generator=map_chunk,
            reduce_generator=reduce,
        )
        result = graph.invoke(
            {"task_type": "summary", "selected_document_ids": ["a" * 32]}
        )

        self.assertGreaterEqual(len(mapped), 2)
        self.assertEqual(result["task_status"], "completed")
        self.assertIn("Research objective", result["generated_response"])
        self.assertEqual(
            set(result["structured_output"]["summary"]),
            {"research_objective", "dataset", "evaluation_metrics"},
        )
        self.assertEqual({citation["page_number"] for citation in result["citations"]}, {2, 8})
        self.assertTrue(all(citation["document_id"] == "a" * 32 for citation in result["citations"]))

    def test_unreported_fields_remain_absent(self) -> None:
        graph = build_summary_graph(
            self.settings,
            paper_service=self.service,
            map_generator=lambda values: SummaryMapDraft(observations=[values["chunk"][:60]]),
            reduce_generator=lambda _: PaperSummary(
                methodology=SummaryItem(text="A reported method.", evidence_ids=["E1"])
            ),
        )
        result = graph.invoke({"selected_document_ids": ["a" * 32]})
        summary = result["structured_output"]["summary"]

        self.assertEqual(set(summary), {"methodology"})
        self.assertNotIn("dataset", summary)

    def test_invalid_evidence_reference_is_not_returned(self) -> None:
        graph = build_summary_graph(
            self.settings,
            paper_service=self.service,
            map_generator=lambda values: SummaryMapDraft(observations=[values["chunk"][:50]]),
            reduce_generator=lambda _: PaperSummary(
                main_findings=SummaryItem(text="Uncited finding.", evidence_ids=["E999"])
            ),
        )
        result = graph.invoke({"selected_document_ids": ["a" * 32]})

        self.assertEqual(result["generated_response"], SUMMARY_INSUFFICIENT)
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["task_status"], "insufficient_evidence")

    def test_requires_exactly_one_selected_paper(self) -> None:
        graph = build_summary_graph(
            self.settings,
            paper_service=self.service,
            map_generator=lambda _: self.fail("map must not run"),
        )
        result = graph.invoke({"selected_document_ids": ["a" * 32, "c" * 32]})

        self.assertEqual(result["task_status"], "failed")
        self.assertIn("exactly one paper", result["errors"][0])

    def test_main_graph_routes_summary_to_summary_subgraph(self) -> None:
        graph = build_main_graph(
            summary_workflow=build_summary_graph(
                self.settings,
                paper_service=self.service,
                map_generator=lambda values: SummaryMapDraft(observations=[values["chunk"][:60]]),
                reduce_generator=lambda _: PaperSummary(
                    conclusion=SummaryItem(text="A supported conclusion.", evidence_ids=["E1"])
                ),
            )
        )
        result = graph.invoke(
            {"user_query": "Summarize the selected paper", "task_type": "summary", "selected_document_ids": ["a" * 32]},
            {"configurable": {"thread_id": "summary-routing-test"}},
        )

        self.assertEqual(result["task_status"], "completed")
        self.assertIn("A supported conclusion", result["generated_response"])


if __name__ == "__main__":
    unittest.main()
