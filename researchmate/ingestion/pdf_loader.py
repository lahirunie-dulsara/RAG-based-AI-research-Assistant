"""Page-aware PDF extraction through LangChain's maintained PyMuPDF loader."""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

logger = logging.getLogger(__name__)


class PdfProcessingError(RuntimeError):
    """Raised when a PDF cannot be read or converted into page documents."""


def load_pdf_pages(
    file_path: str | Path,
    *,
    document_id: str,
    paper_title: str,
    original_filename: str | None = None,
) -> list[Document]:
    """Load a PDF as LangChain Documents while retaining one-based page metadata."""
    path = Path(file_path)
    if not path.is_file():
        raise PdfProcessingError("The uploaded PDF file is not available.")

    try:
        loaded_pages = PyMuPDF4LLMLoader(path, mode="page").load()
        with pymupdf.open(path) as pdf:
            page_count = pdf.page_count
    except Exception as exc:
        logger.warning("PDF extraction failed for %s (%s)", path.name, type(exc).__name__)
        raise PdfProcessingError(
            "The PDF could not be read. It may be corrupted, encrypted, or unsupported."
        ) from exc

    if not loaded_pages and page_count:
        raise PdfProcessingError("The PDF loader returned no page documents.")

    source_name = original_filename or path.name
    documents: list[Document] = []
    for position, page_document in enumerate(loaded_pages):
        raw_page = page_document.metadata.get("page", position)
        try:
            page_number = int(raw_page) + 1
        except (TypeError, ValueError):
            page_number = position + 1

        metadata = {
            **page_document.metadata,
            "document_id": document_id,
            "paper_title": paper_title,
            "original_filename": source_name,
            "page_number": page_number,
            "page_id": f"{document_id}:p{page_number}",
        }
        documents.append(Document(page_content=page_document.page_content, metadata=metadata))

    return documents


def inspect_pdf_pages(file_path: str | Path, documents: list[Document]) -> tuple[int, list[int]]:
    """Return PDF page count and image-only page numbers for OCR guidance."""
    try:
        with pymupdf.open(file_path) as pdf:
            page_count = pdf.page_count
            image_only_pages: list[int] = []
            by_page = {doc.metadata["page_number"]: doc.page_content for doc in documents}
            for page_number, page in enumerate(pdf, start=1):
                has_images = bool(page.get_images(full=True))
                page_text = by_page.get(page_number, "").strip()
                if has_images and not page_text:
                    image_only_pages.append(page_number)
    except Exception as exc:
        raise PdfProcessingError("The PDF page structure could not be inspected.") from exc
    return page_count, image_only_pages
