"""Tests for page-bounded chunking and idempotent Chroma indexing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from researchmate.config import Settings
from researchmate.ingestion.chunking import chunk_pages
from researchmate.ingestion.indexing import IndexingService
from researchmate.ingestion.paper_repository import PaperRepository
from researchmate.ingestion.paper_service import PaperService
from researchmate.schemas.papers import PaperRecord, PaperStatus


class CountingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.document_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        vectors = []
        for text in texts:
            score = float(sum(text.encode("utf-8")) % 997) / 997.0
            vectors.append([score, 1.0 - score, 0.5])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        score = float(sum(text.encode("utf-8")) % 997) / 997.0
        return [score, 1.0 - score, 0.5]


class IndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.settings = Settings(
            chunk_size=80,
            chunk_overlap=12,
            uploads_dir=self.root / "uploads",
            chroma_dir=self.root / "chroma",
            checkpoint_db=self.root / "checkpoints.sqlite",
            paper_registry_path=self.root / "papers.json",
        )
        self.repository = PaperRepository(self.root / "papers.json")
        self.embeddings = CountingEmbeddings()
        self.indexer = IndexingService(
            self.settings,
            self.repository,
            embedding_function=self.embeddings,
        )
        self.paper = PaperRecord(
            document_id="b" * 32,
            paper_title="Indexing test",
            original_filename="indexing-test.pdf",
            file_hash="c" * 64,
            status=PaperStatus.PROCESSED,
            page_count=2,
            text_page_count=2,
        )
        self.repository.upsert(self.paper)
        self.pages = [
            Document(
                page_content="Alpha page. " * 24,
                metadata={
                    "document_id": self.paper.document_id,
                    "paper_title": self.paper.paper_title,
                    "page_number": 1,
                    "page_id": f"{self.paper.document_id}:p1",
                    "source": "alpha.pdf",
                },
            ),
            Document(
                page_content="Beta page. " * 24,
                metadata={
                    "document_id": self.paper.document_id,
                    "paper_title": self.paper.paper_title,
                    "page_number": 2,
                    "page_id": f"{self.paper.document_id}:p2",
                    "source": "beta.pdf",
                },
            ),
        ]

    def tearDown(self) -> None:
        self.indexer.close()
        self.temp_dir.cleanup()

    def test_chunks_keep_page_metadata_and_do_not_cross_pages(self) -> None:
        result = chunk_pages(
            self.pages,
            document_id=self.paper.document_id,
            file_hash=self.paper.file_hash,
            chunk_size=80,
            chunk_overlap=12,
        )

        self.assertGreater(len(result.chunks), 2)
        self.assertEqual(len(result.chunks), len(result.chunk_ids))
        self.assertEqual(
            {chunk.metadata["page_number"] for chunk in result.chunks}, {1, 2}
        )
        self.assertTrue(all(chunk.metadata["document_id"] == self.paper.document_id for chunk in result.chunks))
        self.assertTrue(all(chunk.metadata["chunk_id"] in result.chunk_ids for chunk in result.chunks))
        self.assertTrue(all("Alpha page" not in chunk.page_content or "Beta page" not in chunk.page_content for chunk in result.chunks))

    def test_indexing_is_persistent_and_skips_unchanged_embeddings(self) -> None:
        first = self.indexer.index_paper(self.paper, self.pages)
        calls_after_first = self.embeddings.document_calls
        second = self.indexer.index_paper(self.paper, self.pages)

        self.assertGreater(first.chunk_count, 2)
        self.assertFalse(first.skipped_unchanged)
        self.assertTrue(second.skipped_unchanged)
        self.assertEqual(calls_after_first, self.embeddings.document_calls)
        self.assertEqual(self.indexer.count_chunks(self.paper.document_id), first.chunk_count)
        self.assertEqual(
            self.repository.get(self.paper.document_id).indexed_chunk_count,
            first.chunk_count,
        )

    def test_deleting_paper_chunks_leaves_other_papers(self) -> None:
        first = self.indexer.index_paper(self.paper, self.pages)
        other = PaperRecord(
            document_id="d" * 32,
            paper_title="Other paper",
            original_filename="other.pdf",
            file_hash="e" * 64,
            status=PaperStatus.PROCESSED,
        )
        self.repository.upsert(other)
        other_pages = [
            Document(
                page_content="A completely separate paper. " * 5,
                metadata={"document_id": other.document_id, "paper_title": other.paper_title, "page_number": 1},
            )
        ]
        self.indexer.index_paper(other, other_pages)

        deleted = self.indexer.delete_paper_chunks(self.paper.document_id)

        self.assertEqual(deleted, first.chunk_count)
        self.assertEqual(self.indexer.count_chunks(self.paper.document_id), 0)
        self.assertGreater(self.indexer.count_chunks(other.document_id), 0)
        refreshed = self.repository.get(self.paper.document_id)
        self.assertEqual(refreshed.indexed_chunk_count, 0)
        self.assertIsNone(refreshed.index_fingerprint)

    def test_deleting_paper_removes_chunks_from_other_embedding_collections(self) -> None:
        local_settings = self.settings.__class__(
            model_provider="ollama",
            ollama_embedding_model="nomic-embed-text",
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            uploads_dir=self.settings.uploads_dir,
            chroma_dir=self.settings.chroma_dir,
            checkpoint_db=self.settings.checkpoint_db,
            paper_registry_path=self.settings.paper_registry_path,
        )
        local_indexer = IndexingService(
            local_settings,
            self.repository,
            embedding_function=CountingEmbeddings(),
        )
        try:
            self.indexer.index_paper(self.paper, self.pages)
            local_indexer.index_paper(self.paper, self.pages)
            deleted = self.indexer.delete_paper_chunks(self.paper.document_id)
            self.assertGreater(deleted, 0)
            self.assertEqual(self.indexer.count_chunks(self.paper.document_id), 0)
            self.assertEqual(local_indexer.count_chunks(self.paper.document_id), 0)
        finally:
            local_indexer.close()

    def test_paper_service_removal_deletes_vectors_and_source_file(self) -> None:
        upload_path = self.settings.uploads_dir / f"{self.paper.document_id}.pdf"
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(b"stored test pdf")
        self.indexer.index_paper(self.paper, self.pages)
        service = PaperService(self.settings, self.repository)

        self.assertTrue(service.remove_paper(self.paper.document_id))
        self.assertFalse(upload_path.exists())
        self.assertIsNone(self.repository.get(self.paper.document_id))

        verifier = IndexingService(self.settings, self.repository)
        try:
            self.assertEqual(verifier.count_chunks(self.paper.document_id), 0)
        finally:
            verifier.close()
    def test_only_processed_papers_can_be_indexed(self) -> None:
        failed = self.paper.model_copy(update={"status": PaperStatus.NEEDS_OCR})
        with self.assertRaisesRegex(ValueError, "successfully extracted"):
            self.indexer.index_paper(failed, self.pages)


if __name__ == "__main__":
    unittest.main()






