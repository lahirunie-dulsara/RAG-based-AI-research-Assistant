"""Idempotent LangChain chunk embedding and persistent Chroma indexing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from researchmate.config import Settings, get_settings
from researchmate.ingestion.chunking import chunk_pages
from researchmate.ingestion.paper_repository import PaperRepository
from researchmate.retrieval.vector_store import COLLECTION_NAME, create_vector_store
from researchmate.schemas.papers import PaperRecord, PaperStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexingResult:
    document_id: str
    chunk_count: int
    index_fingerprint: str
    skipped_unchanged: bool


class IndexingService:
    """Index source pages with stable chunk IDs and avoid unnecessary embeddings."""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: PaperRepository | None = None,
        *,
        embedding_function: Embeddings | None = None,
        vector_store: Chroma | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or PaperRepository(self.settings.paper_registry_path)
        self._embedding_function = embedding_function
        self._vector_store = vector_store
        self._delete_store: Chroma | None = vector_store

    def index_paper(
        self,
        paper: PaperRecord,
        pages: Sequence[Document],
    ) -> IndexingResult:
        if paper.status != PaperStatus.PROCESSED:
            raise ValueError("Only successfully extracted papers can be indexed.")
        if not pages:
            raise ValueError("No extracted pages were provided for indexing.")

        tracked_paper = self.repository.get(paper.document_id) or paper
        if tracked_paper.file_hash != paper.file_hash:
            raise ValueError("The paper record changed while indexing was prepared.")

        chunking = chunk_pages(
            pages,
            document_id=paper.document_id,
            file_hash=paper.file_hash,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            embedding_identity=self.settings.embedding_identity,
        )
        if not chunking.chunks:
            raise ValueError("The paper has no text chunks to index.")

        store = self._get_index_store()
        existing = store.get(
            where={"document_id": paper.document_id},
            include=["metadatas"],
        )
        existing_ids = list(existing.get("ids", []))
        existing_metadatas = existing.get("metadatas") or []
        existing_fingerprints = {
            metadata.get("index_fingerprint")
            for metadata in existing_metadatas
            if metadata is not None
        }
        if (
            existing_ids
            and len(existing_ids) == len(chunking.chunks)
            and existing_fingerprints == {chunking.index_fingerprint}
        ):
            if (
                tracked_paper.index_fingerprint != chunking.index_fingerprint
                or tracked_paper.indexed_chunk_count != len(chunking.chunks)
            ):
                self.repository.upsert(
                    tracked_paper.model_copy(
                        update={
                            "indexed_chunk_count": len(chunking.chunks),
                            "index_fingerprint": chunking.index_fingerprint,
                            "indexed_at": datetime.now(timezone.utc),
                        }
                    )
                )
            return IndexingResult(
                paper.document_id,
                len(chunking.chunks),
                chunking.index_fingerprint,
                True,
            )

        # Add new vectors before deleting stale ones, so a failed embedding call
        # does not remove the currently usable index for this paper.
        store.add_documents(documents=chunking.chunks, ids=chunking.chunk_ids)
        new_ids = set(chunking.chunk_ids)
        stale_ids = [item_id for item_id in existing_ids if item_id not in new_ids]
        if stale_ids:
            store.delete(ids=stale_ids)

        self.repository.upsert(
            tracked_paper.model_copy(
                update={
                    "indexed_chunk_count": len(chunking.chunks),
                    "index_fingerprint": chunking.index_fingerprint,
                    "indexed_at": datetime.now(timezone.utc),
                }
            )
        )
        logger.info("Indexed %d chunks for paper %s", len(chunking.chunks), paper.document_id)
        return IndexingResult(
            paper.document_id,
            len(chunking.chunks),
            chunking.index_fingerprint,
            False,
        )

    def delete_paper_chunks(self, document_id: str) -> int:
        """Delete this paper's vectors from every provider-specific collection."""
        store = self._get_delete_store()
        client = getattr(store, "_client", None)
        deleted_count = 0
        if client is not None and hasattr(client, "list_collections"):
            for listed in client.list_collections():
                name = listed if isinstance(listed, str) else getattr(listed, "name", "")
                if not name.startswith(COLLECTION_NAME):
                    continue
                collection = client.get_collection(name=name)
                existing = collection.get(
                    where={"document_id": document_id}, include=["metadatas"]
                )
                ids = list(existing.get("ids", []))
                if ids:
                    collection.delete(ids=ids)
                    deleted_count += len(ids)
        else:
            existing = store.get(where={"document_id": document_id}, include=["metadatas"])
            ids = list(existing.get("ids", []))
            if ids:
                store.delete(ids=ids)
                deleted_count = len(ids)

        paper = self.repository.get(document_id)
        if paper is not None and (paper.indexed_chunk_count or paper.index_fingerprint):
            self.repository.upsert(
                paper.model_copy(
                    update={
                        "indexed_chunk_count": 0,
                        "index_fingerprint": None,
                        "indexed_at": None,
                    }
                )
            )
        return deleted_count

    def count_chunks(self, document_id: str | None = None) -> int:
        store = self._get_delete_store()
        where = {"document_id": document_id} if document_id else None
        result = store.get(where=where, include=["metadatas"])
        return len(result.get("ids", []))

    def close(self) -> None:
        """Release Chroma clients for tests and short-lived indexing jobs."""
        seen_clients: set[int] = set()
        for store in (self._vector_store, self._delete_store):
            client = getattr(store, "_client", None) if store is not None else None
            if client is not None and id(client) not in seen_clients:
                client.close()
                seen_clients.add(id(client))

    def _get_index_store(self) -> Chroma:
        if self._vector_store is None:
            self._vector_store = create_vector_store(
                self.settings,
                embedding_function=self._embedding_function,
                with_embeddings=True,
            )
            self._delete_store = self._vector_store
        return self._vector_store

    def _get_delete_store(self) -> Chroma:
        if self._delete_store is None:
            self._delete_store = create_vector_store(
                self.settings,
                with_embeddings=False,
            )
        return self._delete_store
