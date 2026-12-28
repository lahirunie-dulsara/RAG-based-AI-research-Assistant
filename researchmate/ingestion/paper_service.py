"""Upload validation, duplicate detection, extraction, and paper removal."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from researchmate.config import Settings, get_settings
from researchmate.ingestion.paper_repository import PaperRepository
from researchmate.ingestion.pdf_loader import inspect_pdf_pages, load_pdf_pages
from researchmate.schemas.papers import PaperRecord, PaperStatus

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestionOutcome:
    record: PaperRecord
    pages: list[Document] = field(default_factory=list)
    duplicate: bool = False
    message: str = ""


class PaperService:
    """Manage local PDF uploads and their page-level extracted documents."""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: PaperRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.uploads_dir = self.settings.uploads_dir
        self.repository = repository or PaperRepository(self.settings.paper_registry_path)

    def ingest_pdf(self, filename: str, content: bytes) -> IngestionOutcome:
        safe_filename = _safe_filename(filename)
        if not safe_filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files can be uploaded.")
        if not content:
            raise ValueError("The uploaded file is empty.")

        file_hash = hashlib.sha256(content).hexdigest()
        existing = self.repository.find_by_hash(file_hash)
        if existing is not None:
            return IngestionOutcome(
                record=existing,
                duplicate=True,
                message=f"This file is already registered as {existing.paper_title}.",
            )

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        document_id = uuid.uuid4().hex
        stored_path = self.uploads_dir / f"{document_id}.pdf"
        record = PaperRecord(
            document_id=document_id,
            paper_title=Path(safe_filename).stem,
            original_filename=safe_filename,
            file_hash=file_hash,
            status=PaperStatus.PROCESSING,
        )
        self.repository.upsert(record)

        try:
            _atomic_write_bytes(stored_path, content)
            pages = load_pdf_pages(
                stored_path,
                document_id=document_id,
                paper_title=record.paper_title,
                original_filename=safe_filename,
            )
            page_count, image_only_pages = inspect_pdf_pages(stored_path, pages)
            text_page_count = sum(bool(page.page_content.strip()) for page in pages)
            text_char_count = sum(len(page.page_content.strip()) for page in pages)

            if text_char_count == 0 and image_only_pages:
                status = PaperStatus.NEEDS_OCR
                message = "No selectable text was extracted. This appears to be a scanned PDF and needs OCR."
            elif text_char_count == 0:
                status = PaperStatus.EMPTY
                message = "The PDF contains no extractable text."
            else:
                status = PaperStatus.PROCESSED
                message = "PDF pages extracted successfully."
                if image_only_pages:
                    message += " Some image-only pages may need OCR."

            record = record.model_copy(
                update={
                    "paper_title": _title_from_pages(pages, safe_filename),
                    "status": status,
                    "page_count": page_count,
                    "text_page_count": text_page_count,
                    "text_char_count": text_char_count,
                    "ocr_required_pages": image_only_pages,
                }
            )
            for page in pages:
                page.metadata["paper_title"] = record.paper_title
            self.repository.upsert(record)
            return IngestionOutcome(record=record, pages=pages, message=message)
        except Exception as exc:
            logger.error("Paper ingestion failed for %s (%s)", safe_filename, type(exc).__name__)
            failed = record.model_copy(
                update={
                    "status": PaperStatus.FAILED,
                    "error": "The PDF could not be processed. It may be corrupted or password-protected.",
                }
            )
            self.repository.upsert(failed)
            return IngestionOutcome(record=failed, message=failed.error or "PDF processing failed.")

    def load_pages(self, document_id: str) -> list[Document]:
        """Reload page documents for indexing after an application restart."""
        record = self.repository.get(document_id)
        if record is None:
            raise ValueError("The requested paper is not registered.")
        if record.status != PaperStatus.PROCESSED:
            raise ValueError("Only successfully extracted papers can be indexed.")
        stored_path = (self.uploads_dir / f"{document_id}.pdf").resolve()
        if not stored_path.is_relative_to(self.uploads_dir.resolve()) or not stored_path.is_file():
            raise FileNotFoundError("The stored PDF for this paper is not available.")
        return load_pdf_pages(
            stored_path,
            document_id=record.document_id,
            paper_title=record.paper_title,
            original_filename=record.original_filename,
        )

    def list_papers(self) -> list[PaperRecord]:
        return sorted(self.repository.list_all(), key=lambda paper: paper.created_at, reverse=True)

    def remove_paper(self, document_id: str) -> bool:
        if not re.fullmatch(r"[a-f0-9]{32}", document_id):
            raise ValueError("Invalid paper ID.")
        record = self.repository.get(document_id)
        if record is None:
            return False

        from researchmate.ingestion.indexing import IndexingService

        indexer = IndexingService(self.settings, self.repository)
        try:
            indexer.delete_paper_chunks(document_id)
        finally:
            indexer.close()

        stored_path = (self.uploads_dir / f"{document_id}.pdf").resolve()
        if not stored_path.is_relative_to(self.uploads_dir.resolve()):
            raise ValueError("Paper storage path is outside the upload directory.")
        try:
            stored_path.unlink(missing_ok=True)
            self.repository.delete(document_id)
        except OSError as exc:
            logger.exception("Could not remove paper %s", document_id)
            raise RuntimeError("The paper could not be removed from local storage.") from exc
        return True


def _safe_filename(filename: str) -> str:
    cleaned = filename.replace("\\", "/").split("/")[-1].strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("A valid filename is required.")
    return cleaned


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def _title_from_pages(pages: list[Document], filename: str) -> str:
    for page in pages:
        candidate = page.metadata.get("title")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return Path(filename).stem
