"""Unit tests for evaluation datasets, deterministic retrieval metrics, and Ragas mapping."""

from __future__ import annotations

import json
import asyncio
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from researchmate.evaluation.dataset import EvaluationExample, load_evaluation_dataset
from researchmate.config import Settings
from researchmate.evaluation.evaluator import build_ragas_dataset, create_ragas_metric_set
from researchmate.evaluation.metrics import retrieval_metrics_at_k


def make_example(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "question": "What did the paper measure?",
        "expected_answer": "It measured recall.",
        "expected_source_documents": ["paper-a"],
        "expected_relevant_passages": ["The study used recall as its main metric."],
    }
    values.update(overrides)
    return values


class EvaluationTests(unittest.TestCase):
    def test_loads_json_array_and_jsonl_datasets(self) -> None:
        first = EvaluationExample.model_validate(make_example())
        second = EvaluationExample.model_validate(
            make_example(question="Which dataset?", expected_source_documents=["paper-b"])
        )
        with tempfile.TemporaryDirectory() as folder:
            json_path = Path(folder) / "cases.json"
            jsonl_path = Path(folder) / "cases.jsonl"
            json_path.write_text(json.dumps([first.model_dump(), second.model_dump()]), encoding="utf-8")
            jsonl_path.write_text(
                first.model_dump_json() + "\n" + second.model_dump_json() + "\n",
                encoding="utf-8",
            )

            self.assertEqual(len(load_evaluation_dataset(json_path)), 2)
            self.assertEqual(load_evaluation_dataset(jsonl_path)[1].question, "Which dataset?")

    def test_rejects_empty_or_incomplete_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty"):
                load_evaluation_dataset(path)
            path.write_text(json.dumps([{"question": "missing expected fields"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not valid"):
                load_evaluation_dataset(path)

    def test_precision_recall_and_passage_metrics_at_k(self) -> None:
        retrieved = [
            Document(
                page_content="The study used recall as its main metric.",
                metadata={"document_id": "paper-a"},
            ),
            Document(page_content="Unrelated section.", metadata={"document_id": "paper-b"}),
            Document(
                page_content="Recall was measured on Dataset C.",
                metadata={"document_id": "paper-c"},
            ),
        ]
        metrics = retrieval_metrics_at_k(
            retrieved,
            expected_source_documents=["paper-a", "paper-c"],
            expected_relevant_passages=[
                "The study used recall as its main metric.",
                "Recall was measured on Dataset C.",
            ],
            k=3,
        )

        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["passage_precision_at_k"], 2 / 3)
        self.assertEqual(metrics["passage_recall_at_k"], 1.0)

    def test_ragas_dataset_maps_expected_answer_and_passages(self) -> None:
        dataset = build_ragas_dataset(
            [
                {
                    "question": "What did the paper measure?",
                    "expected_answer": "It measured recall.",
                    "expected_relevant_passages": ["Recall was measured."],
                    "response": "It measured recall [C1].",
                    "retrieved_contexts": ["Recall was measured."],
                }
            ]
        )
        sample = dataset.samples[0]

        self.assertEqual(sample.user_input, "What did the paper measure?")
        self.assertEqual(sample.reference, "It measured recall.")
        self.assertEqual(sample.reference_contexts, ["Recall was measured."])
        self.assertEqual(sample.retrieved_contexts, ["Recall was measured."])

    def test_current_ragas_metric_collections_construct_without_api_calls(self) -> None:
        client, metrics = create_ragas_metric_set(Settings(openai_api_key="unit-test-key"))
        try:
            self.assertEqual(
                set(metrics),
                {"context_precision", "context_recall", "faithfulness", "answer_relevancy"},
            )
        finally:
            asyncio.run(client.close())

    def test_invalid_k_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            retrieval_metrics_at_k(
                [],
                expected_source_documents=[],
                expected_relevant_passages=[],
                k=0,
            )


if __name__ == "__main__":
    unittest.main()
