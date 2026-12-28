"""Resolve model-proposed evidence IDs to citations from retrieved metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from langchain_core.documents import Document

from researchmate.graphs.state import Citation


def build_citation_index(
    evidence_ids: Sequence[str],
    evidence_documents: Mapping[str, Document],
) -> tuple[list[Citation], dict[str, str]]:
    """Create deduplicated citations and evidence-ID to citation-ID mappings."""
    citations: list[Citation] = []
    evidence_to_citation: dict[str, str] = {}
    source_to_citation: dict[tuple[str, int, str], str] = {}

    for evidence_id in evidence_ids:
        document = evidence_documents.get(evidence_id)
        if document is None:
            continue
        metadata = document.metadata
        document_id = metadata.get("document_id")
        page_number = metadata.get("page_number")
        chunk_id = metadata.get("chunk_id")
        paper_title = metadata.get("paper_title")
        if not document_id or page_number is None or not chunk_id:
            continue
        try:
            page_number = int(page_number)
        except (TypeError, ValueError):
            continue

        source_key = (str(document_id), page_number, str(chunk_id))
        citation_id = source_to_citation.get(source_key)
        if citation_id is None:
            citation_id = f"C{len(citations) + 1}"
            source_to_citation[source_key] = citation_id
            citations.append(
                {
                    "citation_id": citation_id,
                    "document_id": str(document_id),
                    "paper_title": str(paper_title or "Unknown paper"),
                    "page_number": page_number,
                    "chunk_id": str(chunk_id),
                    "quote": document.page_content,
                }
            )
        evidence_to_citation[evidence_id] = citation_id

    return citations, evidence_to_citation
