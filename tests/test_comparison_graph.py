"""Tests for cross-paper comparison with mocked model calls."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

from researchmate.config import Settings
from researchmate.graphs.comparison_graph import NOT_REPORTED, build_comparison_graph
from researchmate.graphs.main_graph import build_main_graph
from researchmate.schemas.papers import PaperRecord, PaperStatus
from researchmate.schemas.research_schemas import (
    ComparisonDimension,
    ComparisonEntry,
    ComparisonMapDraft,
    ComparisonNote,
    PaperComparison,
)

DOC_A = "a" * 32
DOC_B = "b" * 32


class FakePaperService:
    def __init__(self) -> None:
        self.records = {
            DOC_A: PaperRecord(
                document_id=DOC_A,
                paper_title="Reranking Study",
                original_filename="reranking.pdf",
                file_hash="1" * 64,
                status=PaperStatus.PROCESSED,
                page_count=1,
            ),
            DOC_B: PaperRecord(
                document_id=DOC_B,
                paper_title="Dense Retrieval Study",
                original_filename="dense.pdf",
                file_hash="2" * 64,
                status=PaperStatus.PROCESSED,
                page_count=1,
            ),
        }
        self.repository = SimpleNamespace(get=self.records.get)

    def load_pages(self, document_id: str) -> list[Document]:
        record = self.records[document_id]
        text = (
            "Reranking improves recall on Dataset Alpha under the reported evaluation setup."
            if document_id == DOC_A
            else "Dense retrieval uses Dataset Beta and reports a different evaluation setup."
        )
        return [
            Document(
                page_content=text,
                metadata={
                    "document_id": document_id,
                    "paper_title": record.paper_title,
                    "page_number": 4 if document_id == DOC_A else 11,
                },
            )
        ]


class ComparisonGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(chunk_size=500, chunk_overlap=20)
        self.paper_service = FakePaperService()

    @staticmethod
    def map_chunk(values: dict[str, str]) -> ComparisonMapDraft:
        return ComparisonMapDraft(observations=[values["chunk"]])

    def test_comparison_is_per_paper_structured_and_cited(self) -> None:
        def reduce(values: dict[str, str]) -> PaperComparison:
            self.assertIn(DOC_A, values["papers"])
            self.assertIn(DOC_B, values["papers"])
            self.assertIn("[E1]", values["observations"])
            self.assertIn("[E2]", values["observations"])
            return PaperComparison(
                dimensions=[
                    ComparisonDimension(
                        name="dataset",
                        entries=[
                            ComparisonEntry(document_id=DOC_A, value="Dataset Alpha", evidence_ids=["E1"]),
                            ComparisonEntry(document_id=DOC_B, value="Dataset Beta", evidence_ids=["E2"]),
                        ],
                    ),
                    ComparisonDimension(
                        name="reported_results",
                        entries=[
                            ComparisonEntry(document_id=DOC_A, value="Recall improved.", evidence_ids=["E1"]),
                            ComparisonEntry(document_id=DOC_B, value="Different setup reported.", evidence_ids=["E2"]),
                        ],
                    ),
                ],
                comparison_notes=[
                    ComparisonNote(
                        text="The papers use different datasets and evaluation setups, so the results are not directly comparable.",
                        evidence_ids=["E1", "E2"],
                    )
                ],
            )

        graph = build_comparison_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=self.map_chunk,
            reduce_generator=reduce,
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})

        self.assertEqual(result["task_status"], "completed")
        self.assertEqual(len(result["citations"]), 2)
        self.assertEqual(
            {citation["page_number"] for citation in result["citations"]}, {4, 11}
        )
        datasets = next(
            dimension
            for dimension in result["structured_output"]["dimensions"]
            if dimension["name"] == "dataset"
        )
        self.assertEqual([entry["value"] for entry in datasets["entries"]], ["Dataset Alpha", "Dataset Beta"])
        self.assertIn("not directly comparable", result["generated_response"])

    def test_missing_and_invalid_paper_values_are_marked_not_reported(self) -> None:
        graph = build_comparison_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=self.map_chunk,
            reduce_generator=lambda _: PaperComparison(
                dimensions=[
                    ComparisonDimension(
                        name="model_architecture",
                        entries=[
                            ComparisonEntry(document_id=DOC_A, value="Encoder-decoder", evidence_ids=["E999"]),
                            ComparisonEntry(document_id=DOC_B, value=None),
                        ],
                    )
                ]
            ),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})
        dimension = next(
            item
            for item in result["structured_output"]["dimensions"]
            if item["name"] == "model_architecture"
        )

        self.assertEqual([entry["value"] for entry in dimension["entries"]], [NOT_REPORTED, NOT_REPORTED])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["task_status"], "insufficient_evidence")

    def test_requires_at_least_two_unique_papers(self) -> None:
        graph = build_comparison_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=lambda _: self.fail("map must not run"),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_A]})

        self.assertEqual(result["task_status"], "failed")
        self.assertIn("at least two papers", result["errors"][0])

    def test_main_graph_routes_comparison_to_comparison_subgraph(self) -> None:
        graph = build_main_graph(
            comparison_workflow=build_comparison_graph(
                self.settings,
                paper_service=self.paper_service,
                map_generator=self.map_chunk,
                reduce_generator=lambda _: PaperComparison(
                    dimensions=[
                        ComparisonDimension(
                            name="dataset",
                            entries=[
                                ComparisonEntry(document_id=DOC_A, value="Alpha", evidence_ids=["E1"]),
                                ComparisonEntry(document_id=DOC_B, value="Beta", evidence_ids=["E2"]),
                            ],
                        )
                    ]
                ),
            )
        )
        result = graph.invoke(
            {
                "user_query": "Compare these papers",
                "task_type": "comparison",
                "selected_document_ids": [DOC_A, DOC_B],
            },
            {"configurable": {"thread_id": "comparison-routing-test"}},
        )

        self.assertEqual(result["task_status"], "completed")
        self.assertIn("Datasets", result["generated_response"])


if __name__ == "__main__":
    unittest.main()
