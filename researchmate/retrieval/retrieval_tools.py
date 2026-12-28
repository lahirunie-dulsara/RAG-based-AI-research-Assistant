"""Typed retrieval results and metadata filter helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from langchain_core.documents import Document


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """A retrieved LangChain document plus its Chroma distance, when available."""

    document: Document
    distance: float | None

    @property
    def document_id(self) -> str:
        return str(self.document.metadata.get("document_id", ""))

    @property
    def paper_title(self) -> str:
        return str(self.document.metadata.get("paper_title", "Unknown paper"))

    @property
    def page_number(self) -> int | None:
        value = self.document.metadata.get("page_number")
        return int(value) if value is not None else None

    @property
    def chunk_id(self) -> str:
        return str(self.document.metadata.get("chunk_id", ""))


def build_document_filter(document_ids: Sequence[str] | None) -> dict[str, object] | None:
    """Build a Chroma metadata filter; an empty selection matches nothing."""
    if document_ids is None:
        return None
    normalized = list(dict.fromkeys(item.strip() for item in document_ids if item.strip()))
    if not normalized:
        return {"document_id": {"$in": []}}
    if len(normalized) == 1:
        return {"document_id": normalized[0]}
    return {"document_id": {"$in": normalized}}


def to_retrieved_passages(documents: Sequence[Document]) -> list[RetrievedPassage]:
    """Convert retriever documents into UI-friendly evidence records."""
    passages: list[RetrievedPassage] = []
    for document in documents:
        raw_distance = document.metadata.get("retrieval_distance")
        distance = float(raw_distance) if raw_distance is not None else None
        passages.append(RetrievedPassage(document=document, distance=distance))
    return passages
