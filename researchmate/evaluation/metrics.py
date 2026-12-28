"""Deterministic retrieval metrics for document and passage ground truth."""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.documents import Document


def retrieval_metrics_at_k(
    retrieved_documents: Sequence[Document],
    *,
    expected_source_documents: Sequence[str],
    expected_relevant_passages: Sequence[str],
    k: int,
) -> dict[str, float]:
    """Compute document Precision@K/Recall@K and passage metrics when provided."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    expected_docs = {item.strip() for item in expected_source_documents if item.strip()}
    expected_passages = [
        _normalize(item) for item in expected_relevant_passages if _normalize(item)
    ]
    top_documents = list(retrieved_documents[:k])
    relevant_documents = [
        str(document.metadata.get("document_id", "")) in expected_docs
        for document in top_documents
    ]
    found_docs = {
        str(document.metadata.get("document_id", ""))
        for document, relevant in zip(top_documents, relevant_documents)
        if relevant
    }
    result = {
        "precision_at_k": sum(relevant_documents) / k,
        "recall_at_k": len(found_docs) / len(expected_docs) if expected_docs else 0.0,
    }
    if expected_passages:
        retrieved_texts = [_normalize(document.page_content) for document in top_documents]
        matched_passages = [
            any(expected in context or context in expected for context in retrieved_texts if context)
            for expected in expected_passages
        ]
        relevant_chunks = [
            any(expected in text or text in expected for expected in expected_passages) if text else False
            for text in retrieved_texts
        ]
        result["passage_precision_at_k"] = sum(relevant_chunks) / k
        result["passage_recall_at_k"] = sum(matched_passages) / len(expected_passages)
    return result


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()
