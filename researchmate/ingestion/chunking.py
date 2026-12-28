"""Page-bounded chunking with stable IDs and source metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    chunks: list[Document]
    chunk_ids: list[str]
    index_fingerprint: str


def chunk_pages(
    pages: Sequence[Document],
    *,
    document_id: str,
    file_hash: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_identity: str = "",
) -> ChunkingResult:
    """Split each source page independently, preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    fingerprint_material = (
        f"{file_hash}:recursive-character-v1:{chunk_size}:{chunk_overlap}:{embedding_identity}"
    )
    fingerprint = hashlib.sha256(fingerprint_material.encode("utf-8")).hexdigest()
    chunks: list[Document] = []
    chunk_ids: list[str] = []

    for page_position, source_page in enumerate(pages, start=1):
        if not source_page.page_content.strip():
            continue
        page_number = int(source_page.metadata.get("page_number", page_position))
        page_chunks = splitter.split_documents([source_page])
        for chunk_index, chunk in enumerate(page_chunks):
            if not chunk.page_content.strip():
                continue
            chunk_id_material = "\x00".join(
                (
                    document_id,
                    str(page_number),
                    str(chunk_index),
                    fingerprint,
                    chunk.page_content,
                )
            )
            chunk_id = hashlib.sha256(chunk_id_material.encode("utf-8")).hexdigest()
            chunk.metadata.update(
                {
                    "document_id": document_id,
                    "page_number": page_number,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "index_fingerprint": fingerprint,
                }
            )
            chunk.metadata = _chroma_safe_metadata(chunk.metadata)
            chunks.append(chunk)
            chunk_ids.append(chunk_id)

    return ChunkingResult(chunks, chunk_ids, fingerprint)


def _chroma_safe_metadata(metadata: dict[str, object]) -> dict[str, str | int | float | bool]:
    """Keep Chroma metadata scalar and deterministic."""
    safe: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            safe[key] = value
        elif isinstance(value, (list, tuple, dict)):
            safe[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        else:
            safe[key] = str(value)
    return safe
