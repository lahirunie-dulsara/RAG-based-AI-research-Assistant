"""Tests for PDF extraction, upload lifecycle, and paper metadata."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from researchmate.config import Settings
from researchmate.ingestion.paper_repository import PaperRepository
from researchmate.ingestion.paper_service import PaperService
from researchmate.ingestion.pdf_loader import load_pdf_pages
from researchmate.schemas.papers import PaperStatus


class PdfIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.uploads_dir = self.root / "uploads"
        self.repository = PaperRepository(self.root / "papers.json")
        self.service = PaperService(
            settings=Settings(
                uploads_dir=self.uploads_dir,
                chroma_dir=self.root / "chroma",
                checkpoint_db=self.root / "checkpoints.sqlite",
            ),
            repository=self.repository,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_loader_preserves_each_page_and_metadata(self) -> None:
        source = self.root / "two-pages.pdf"
        _write_pdf(source, ["First page methods.", "Second page results."])

        pages = load_pdf_pages(
            source,
            document_id="a" * 32,
            paper_title="Example Research",
            original_filename="two-pages.pdf",
        )

        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0].metadata["page_number"], 1)
        self.assertEqual(pages[1].metadata["page_number"], 2)
        self.assertEqual(pages[1].metadata["page_id"], f"{'a' * 32}:p2")
        self.assertEqual(pages[0].metadata["document_id"], "a" * 32)
        self.assertEqual(pages[0].metadata["paper_title"], "Example Research")
        self.assertIn("First page methods", pages[0].page_content)
        self.assertIn("Second page results", pages[1].page_content)

    def test_duplicate_upload_is_detected_by_content_hash(self) -> None:
        content = _make_pdf_bytes(["Repeated research content."])
        first = self.service.ingest_pdf("paper.pdf", content)
        second = self.service.ingest_pdf("renamed-copy.pdf", content)

        self.assertFalse(first.duplicate)
        self.assertTrue(second.duplicate)
        self.assertEqual(first.record.document_id, second.record.document_id)
        self.assertEqual(len(self.service.list_papers()), 1)
        self.assertEqual(len(list(self.uploads_dir.glob("*.pdf"))), 1)

    def test_corrupted_pdf_is_recorded_as_failed(self) -> None:
        result = self.service.ingest_pdf("corrupt.pdf", b"not a valid PDF")

        self.assertEqual(result.record.status, PaperStatus.FAILED)
        self.assertIn("corrupted", result.record.error or "")
        self.assertEqual(len(self.service.list_papers()), 1)

    def test_empty_pdf_is_not_treated_as_a_valid_paper(self) -> None:
        result = self.service.ingest_pdf("blank.pdf", _make_pdf_bytes([""]))

        self.assertEqual(result.record.status, PaperStatus.EMPTY)
        self.assertEqual(result.record.text_char_count, 0)
        self.assertEqual(result.record.page_count, 1)

    def test_scanned_image_pdf_is_flagged_for_ocr(self) -> None:
        result = self.service.ingest_pdf("scan.pdf", _make_scanned_pdf_bytes())

        self.assertEqual(result.record.status, PaperStatus.NEEDS_OCR)
        self.assertEqual(result.record.ocr_required_pages, [1])
        self.assertIn("OCR", result.message)

    def test_remove_paper_deletes_registry_entry_and_pdf(self) -> None:
        result = self.service.ingest_pdf("remove-me.pdf", _make_pdf_bytes(["Removable paper."]))
        stored_pdf = self.uploads_dir / f"{result.record.document_id}.pdf"

        self.assertTrue(stored_pdf.exists())
        self.assertTrue(self.service.remove_paper(result.record.document_id))
        self.assertFalse(stored_pdf.exists())
        self.assertEqual(self.service.list_papers(), [])
        self.assertFalse(self.service.remove_paper(result.record.document_id))

    def test_registry_persists_metadata_but_not_extracted_text(self) -> None:
        result = self.service.ingest_pdf("private.pdf", _make_pdf_bytes(["Distinctive text in this paper."]))
        registry_json = (self.root / "papers.json").read_text(encoding="utf-8")

        self.assertIn(result.record.document_id, registry_json)
        self.assertIn("private.pdf", registry_json)
        self.assertNotIn("Distinctive text in this paper", registry_json)
        self.assertEqual(json.loads(registry_json)[0]["status"], "processed")

    def test_invalid_extension_and_empty_upload_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Only PDF"):
            self.service.ingest_pdf("paper.txt", b"text")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.service.ingest_pdf("paper.pdf", b"")


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.pdf"
        _write_pdf(path, page_texts)
        return path.read_bytes()


def _write_pdf(path: Path, page_texts: list[str]) -> None:
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


def _make_scanned_pdf_bytes() -> bytes:
    image_buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(image_buffer, format="PNG")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(page.rect, stream=image_buffer.getvalue())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "scan.pdf"
        pdf.save(path)
        pdf.close()
        return path.read_bytes()


if __name__ == "__main__":
    unittest.main()
