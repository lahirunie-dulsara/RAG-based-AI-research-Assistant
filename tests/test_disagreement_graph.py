"""Tests for structured disagreement detection using mocked model calls."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

from researchmate.config import Settings
from researchmate.graphs.disagreement_graph import (
    INSUFFICIENT_DISAGREEMENT,
    build_disagreement_graph,
)
from researchmate.graphs.main_graph import build_main_graph
from researchmate.schemas.papers import PaperRecord, PaperStatus
from researchmate.schemas.research_schemas import (
    DisagreementClaim,
    DisagreementDraft,
    DisagreementFinding,
    DisagreementMapDraft,
    DisagreementType,
)

DOC_A = "a" * 32
DOC_B = "b" * 32


class FakePaperService:
    def __init__(self) -> None:
        self.records = {
            DOC_A: PaperRecord(
                document_id=DOC_A,
                paper_title="Clinical Trial A",
                original_filename="trial_a.pdf",
                file_hash="3" * 64,
                status=PaperStatus.PROCESSED,
                page_count=1,
            ),
            DOC_B: PaperRecord(
                document_id=DOC_B,
                paper_title="Clinical Trial B",
                original_filename="trial_b.pdf",
                file_hash="4" * 64,
                status=PaperStatus.PROCESSED,
                page_count=1,
            ),
        }
        self.repository = SimpleNamespace(get=self.records.get)

    def load_pages(self, document_id: str) -> list[Document]:
        record = self.records[document_id]
        content = (
            "Treatment A improved the primary outcome compared with the control group."
            if document_id == DOC_A
            else "Treatment A did not improve the primary outcome compared with control."
        )
        return [
            Document(
                page_content=content,
                metadata={
                    "document_id": document_id,
                    "paper_title": record.paper_title,
                    "page_number": 3 if document_id == DOC_A else 12,
                },
            )
        ]


class DisagreementGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(chunk_size=500, chunk_overlap=20)
        self.paper_service = FakePaperService()

    @staticmethod
    def map_chunk(values: dict[str, str]) -> DisagreementMapDraft:
        claim = (
            "Treatment A improved the primary outcome."
            if values["document_id"] == DOC_A
            else "Treatment A did not improve the primary outcome."
        )
        return DisagreementMapDraft(research_topic="Treatment A effectiveness", claims=[claim])

    def test_direct_contradiction_has_cited_claims_from_both_papers(self) -> None:
        graph = build_disagreement_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=self.map_chunk,
            reduce_generator=lambda values: self._contradiction_draft(values),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})

        self.assertEqual(result["task_status"], "completed")
        self.assertIn("Direct contradiction", result["generated_response"])
        self.assertEqual(
            {citation["page_number"] for citation in result["citations"]}, {3, 12}
        )
        self.assertEqual(
            result["structured_output"]["findings"][0]["relationship"],
            DisagreementType.DIRECT_CONTRADICTION.value,
        )
        self.assertEqual(
            {claim["document_id"] for claim in result["structured_output"]["findings"][0]["claims"]},
            {DOC_A, DOC_B},
        )

    def test_classifies_different_conditions_and_complementary_findings(self) -> None:
        findings = [
            DisagreementFinding(
                relationship=DisagreementType.DIFFERENT_EXPERIMENTAL_CONDITIONS,
                topic="Treatment outcome",
                claims=[
                    DisagreementClaim(document_id=DOC_A, claim="Outcome improved.", evidence_ids=["E1"]),
                    DisagreementClaim(document_id=DOC_B, claim="No improvement under another setup.", evidence_ids=["E2"]),
                ],
                explanation="The experiments used different follow-up periods.",
                evidence_ids=["E1", "E2"],
            ),
            DisagreementFinding(
                relationship=DisagreementType.COMPLEMENTARY,
                topic="Safety and efficacy",
                claims=[
                    DisagreementClaim(document_id=DOC_A, claim="Efficacy improved.", evidence_ids=["E1"]),
                    DisagreementClaim(document_id=DOC_B, claim="Safety was unchanged.", evidence_ids=["E2"]),
                ],
                explanation="The papers address distinct outcomes that can both hold.",
                evidence_ids=["E1", "E2"],
            ),
        ]
        graph = build_disagreement_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=self.map_chunk,
            reduce_generator=lambda _: DisagreementDraft(findings=findings),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})

        categories = {item["relationship"] for item in result["structured_output"]["findings"]}
        self.assertEqual(
            categories,
            {
                DisagreementType.DIFFERENT_EXPERIMENTAL_CONDITIONS.value,
                DisagreementType.COMPLEMENTARY.value,
            },
        )

    def test_invalid_or_cross_paper_evidence_is_rejected(self) -> None:
        graph = build_disagreement_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=self.map_chunk,
            reduce_generator=lambda _: DisagreementDraft(
                findings=[
                    DisagreementFinding(
                        relationship=DisagreementType.DIRECT_CONTRADICTION,
                        topic="Unsupported conflict",
                        claims=[
                            DisagreementClaim(document_id=DOC_A, claim="Claim A", evidence_ids=["E2"]),
                            DisagreementClaim(document_id=DOC_B, claim="Claim B", evidence_ids=["E999"]),
                        ],
                        explanation="Unsupported comparison.",
                        evidence_ids=["E1"],
                    )
                ]
            ),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})

        self.assertEqual(result["generated_response"], INSUFFICIENT_DISAGREEMENT)
        self.assertEqual(result["structured_output"]["findings"], [])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["task_status"], "insufficient_evidence")

    def test_no_extracted_claims_skips_relationship_model(self) -> None:
        graph = build_disagreement_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=lambda _: DisagreementMapDraft(),
            reduce_generator=lambda _: self.fail("relationship analysis must not run"),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A, DOC_B]})

        self.assertEqual(result["generated_response"], INSUFFICIENT_DISAGREEMENT)
        self.assertEqual(result["task_status"], "insufficient_evidence")

    def test_requires_two_papers(self) -> None:
        graph = build_disagreement_graph(
            self.settings,
            paper_service=self.paper_service,
            map_generator=lambda _: self.fail("map must not run"),
        )
        result = graph.invoke({"selected_document_ids": [DOC_A]})

        self.assertEqual(result["task_status"], "failed")
        self.assertIn("at least two papers", result["errors"][0])

    def test_main_graph_routes_disagreement_to_dedicated_subgraph(self) -> None:
        graph = build_main_graph(
            disagreement_workflow=build_disagreement_graph(
                self.settings,
                paper_service=self.paper_service,
                map_generator=self.map_chunk,
                reduce_generator=lambda _: self._contradiction_draft({}),
            )
        )
        result = graph.invoke(
            {
                "user_query": "Do these papers disagree?",
                "task_type": "disagreement",
                "selected_document_ids": [DOC_A, DOC_B],
            },
            {"configurable": {"thread_id": "disagreement-routing-test"}},
        )

        self.assertEqual(result["task_status"], "completed")
        self.assertIn("Direct contradiction", result["generated_response"])

    @staticmethod
    def _contradiction_draft(_: dict[str, str]) -> DisagreementDraft:
        return DisagreementDraft(
            research_topic="Treatment A effectiveness",
            findings=[
                DisagreementFinding(
                    relationship=DisagreementType.DIRECT_CONTRADICTION,
                    topic="Primary outcome",
                    claims=[
                        DisagreementClaim(
                            document_id=DOC_A,
                            claim="Treatment A improved the outcome.",
                            evidence_ids=["E1"],
                        ),
                        DisagreementClaim(
                            document_id=DOC_B,
                            claim="Treatment A did not improve the outcome.",
                            evidence_ids=["E2"],
                        ),
                    ],
                    explanation="Both papers study the same outcome, but report opposite effects under comparable conditions.",
                    evidence_ids=["E1", "E2"],
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
