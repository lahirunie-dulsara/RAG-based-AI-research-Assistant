"""Run ResearchMate QA against a curated evaluation dataset."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from researchmate.config import Settings, get_settings
from researchmate.evaluation.dataset import EvaluationExample
from researchmate.evaluation.metrics import retrieval_metrics_at_k
from researchmate.graphs.main_graph import GraphRuntime
from researchmate.services.llm_service import configure_langsmith

logger = logging.getLogger(__name__)


def run_pipeline_evaluation(
    examples: Sequence[EvaluationExample],
    settings: Settings | None = None,
    *,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Invoke the real QA graph and record retrieval plus answer evidence."""
    if not examples:
        raise ValueError("At least one evaluation example is required.")
    resolved = settings or get_settings()
    if top_k is not None:
        from dataclasses import replace

        resolved = replace(resolved, retrieval_top_k=top_k)
    configure_langsmith(resolved)
    run_id = uuid4().hex
    results: list[dict[str, Any]] = []
    with GraphRuntime(resolved) as runtime:
        for index, example in enumerate(examples):
            state = runtime.invoke(
                {
                    "user_query": example.question,
                    "task_type": "qa",
                    "selected_document_ids": example.candidate_document_ids,
                },
                thread_id=f"evaluation-{run_id}-{index}",
            )
            documents = state.get("retrieved_documents", [])
            response = state.get("generated_response") or ""
            metrics = retrieval_metrics_at_k(
                documents,
                expected_source_documents=example.expected_source_documents,
                expected_relevant_passages=example.expected_relevant_passages,
                k=resolved.retrieval_top_k,
            )
            results.append(
                {
                    "question": example.question,
                    "expected_answer": example.expected_answer,
                    "expected_source_documents": example.expected_source_documents,
                    "expected_relevant_passages": example.expected_relevant_passages,
                    "candidate_document_ids": example.candidate_document_ids,
                    "response": response,
                    "task_status": state.get("task_status", "unknown"),
                    "errors": list(state.get("errors", [])),
                    "retrieved_document_ids": [
                        str(document.metadata.get("document_id", "")) for document in documents
                    ],
                    "retrieved_contexts": [document.page_content for document in documents],
                    "retrieved_sources": [
                        {
                            "document_id": str(document.metadata.get("document_id", "")),
                            "paper_title": str(document.metadata.get("paper_title", "Unknown paper")),
                            "page_number": document.metadata.get("page_number"),
                            "chunk_id": str(document.metadata.get("chunk_id", "")),
                        }
                        for document in documents
                    ],
                    "retrieval_metrics": metrics,
                    "ragas_metrics": {},
                }
            )
    return results


def build_ragas_dataset(results: Sequence[dict[str, Any]]):
    """Convert pipeline outputs to the current Ragas EvaluationDataset schema."""
    from ragas import EvaluationDataset

    if not results:
        raise ValueError("At least one pipeline result is required for Ragas evaluation.")
    return EvaluationDataset.from_list(
        [
            {
                "user_input": row["question"],
                "retrieved_contexts": row["retrieved_contexts"],
                "response": row["response"],
                "reference": row["expected_answer"],
                "reference_contexts": row["expected_relevant_passages"],
            }
            for row in results
        ]
    )


def score_with_ragas(
    results: Sequence[dict[str, Any]],
    settings: Settings | None = None,
) -> list[dict[str, float | None]]:
    """Score Ragas context precision/recall, faithfulness, and answer relevancy.

    Uses Ragas 0.4 metric collections and direct metric `ascore` calls. The
    older top-level `ragas.evaluate` API is intentionally avoided because it is
    deprecated in the current Ragas release line.
    """
    resolved = settings or get_settings()
    configure_langsmith(resolved)
    dataset = build_ragas_dataset(results)
    client, metrics = create_ragas_metric_set(resolved)

    async def score_all() -> list[dict[str, float | None]]:
        scores: list[dict[str, float | None]] = []
        try:
            for sample in dataset.samples:
                row_scores: dict[str, float | None] = {}
                for name, metric in metrics.items():
                    try:
                        metric_values = {
                            "user_input": sample.user_input,
                            "response": sample.response or "",
                        }
                        if name != "answer_relevancy":
                            metric_values["retrieved_contexts"] = sample.retrieved_contexts or []
                        if name in {"context_precision", "context_recall"}:
                            metric_values["reference"] = sample.reference or ""
                        result = await metric.ascore(**metric_values)
                        value = getattr(result, "value", result)
                        row_scores[name] = float(value) if value is not None else None
                    except Exception as exc:
                        logger.exception("Ragas metric %s failed (%s)", name, type(exc).__name__)
                        row_scores[name] = None
                scores.append(row_scores)
        finally:
            await client.close()
        return scores

    try:
        return asyncio.run(score_all())
    except RuntimeError as exc:
        raise RuntimeError(
            "Ragas evaluation must run outside an active asyncio event loop. Use the provided CLI."
        ) from exc


def create_ragas_metric_set(settings: Settings) -> tuple[Any, dict[str, Any]]:
    """Construct Ragas 0.4 native OpenAI adapters and current metric collections."""
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    client = AsyncOpenAI(api_key=settings.require_openai_api_key())
    evaluator_llm = llm_factory(settings.openai_model, client=client)
    evaluator_embeddings = RagasOpenAIEmbeddings(
        client=client,
        model=settings.openai_embedding_model,
    )
    metrics = {
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
    }

    return client, metrics
