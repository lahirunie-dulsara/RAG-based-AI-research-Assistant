"""Tests for selected-paper semantic retrieval and evidence metadata."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from researchmate.config import Settings
from researchmate.ingestion.indexing import IndexingService
from researchmate.ingestion.paper_repository import PaperRepository
from researchmate.retrieval.retrieval_tools import build_document_filter
from researchmate.retrieval.retriever import RetrieverService
from researchmate.schemas.papers import PaperRecord, PaperStatus


class TopicEmbeddings(Embeddings):
    """Small deterministic vectors for isolated retrieval tests."""

    @staticmethod
    def _vector(text: str) -> list[float]:
        normalized = text.lower()
        if "alpha" in normalized:
            return [1.0, 0.0]
        if "beta" in normalized:
            return [0.0, 1.0]
        return [0.5, 0.5]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.settings = Settings(
            chunk_size=500,
            chunk_overlap=50,
            retrieval_top_k=3,
            uploads_dir=self.root / "uploads",
            chroma_dir=self.root / "chroma",
            checkpoint_db=self.root / "checkpoints.sqlite",
            paper_registry_path=self.root / "papers.json",
        )
        self.repository = PaperRepository(self.root / "papers.json")
        self.indexer = IndexingService(
            self.settings,
            self.repository,
            embedding_function=TopicEmbeddings(),
        )
        self.alpha = PaperRecord(
            document_id="a" * 32,
            paper_title="Alpha Study",
            original_filename="alpha.pdf",
            file_hash="1" * 64,
            status=PaperStatus.PROCESSED,
        )
        self.beta = PaperRecord(
            document_id="b" * 32,
            paper_title="Beta Study",
            original_filename="beta.pdf",
            file_hash="2" * 64,
            status=PaperStatus.PROCESSED,
        )
        self.repository.upsert(self.alpha)
        self.repository.upsert(self.beta)
        self.indexer.index_paper(self.alpha, [_page(self.alpha, 1, "alpha methods and alpha results")])
        self.indexer.index_paper(self.beta, [_page(self.beta, 2, "beta methods and beta results")])
        self.service = RetrieverService(
            self.settings,
            vector_store=self.indexer._get_index_store(),
        )

    def tearDown(self) -> None:
        self.indexer.close()
        self.temp_dir.cleanup()

    def test_retriever_uses_langchain_interface_and_returns_distance(self) -> None:
        retriever = self.service.get_retriever([self.alpha.document_id], top_k=2)
        docs = retriever.invoke("alpha methods")

        self.assertIsInstance(retriever, BaseRetriever)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["document_id"], self.alpha.document_id)
        self.assertEqual(docs[0].metadata["page_number"], 1)
        self.assertIsInstance(docs[0].metadata["retrieval_distance"], float)
        self.assertIn("alpha methods", docs[0].page_content)

    def test_selected_document_filter_excludes_other_papers(self) -> None:
        passages = self.service.retrieve(
            "alpha results",
            [self.alpha.document_id],
            top_k=5,
        )

        self.assertEqual([item.document_id for item in passages], [self.alpha.document_id])
        self.assertEqual(passages[0].paper_title, "Alpha Study")
        self.assertEqual(passages[0].page_number, 1)
        self.assertTrue(passages[0].chunk_id)
        self.assertIsNotNone(passages[0].distance)

    def test_top_k_and_multi_paper_selection_are_applied(self) -> None:
        passages = self.service.retrieve(
            "methods",
            [self.alpha.document_id, self.beta.document_id],
            top_k=1,
        )

        self.assertLessEqual(len(passages), 1)
        self.assertTrue(passages)

    def test_empty_selection_and_empty_query_do_not_leak_all_papers(self) -> None:
        self.assertEqual(self.service.get_retriever([], top_k=2).invoke("alpha"), [])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.service.retrieve("  ")

    def test_invalid_top_k_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k"):
            self.service.get_retriever(top_k=0)

    def test_filter_builder_preserves_selection_semantics(self) -> None:
        self.assertIsNone(build_document_filter(None))
        self.assertEqual(
            build_document_filter([self.alpha.document_id]),
            {"document_id": self.alpha.document_id},
        )
        self.assertEqual(
            build_document_filter([self.alpha.document_id, self.beta.document_id]),
            {"document_id": {"$in": [self.alpha.document_id, self.beta.document_id]}},
        )
        self.assertEqual(build_document_filter([]), {"document_id": {"$in": []}})


def _page(paper: PaperRecord, page_number: int, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "document_id": paper.document_id,
            "paper_title": paper.paper_title,
            "original_filename": paper.original_filename,
            "page_number": page_number,
            "page_id": f"{paper.document_id}:p{page_number}",
        },
    )


if __name__ == "__main__":
    unittest.main()
