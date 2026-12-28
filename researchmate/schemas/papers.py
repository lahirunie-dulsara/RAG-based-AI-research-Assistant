"""Pydantic models for paper ingestion and document lifecycle."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class PaperStatus(StrEnum):
    PROCESSING = "processing"
    PROCESSED = "processed"
    NEEDS_OCR = "needs_ocr"
    EMPTY = "empty"
    FAILED = "failed"


class PaperRecord(BaseModel):
    """Persistent metadata for one uploaded paper; never stores PDF contents."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=32, max_length=32)
    paper_title: str = Field(min_length=1)
    original_filename: str = Field(min_length=1)
    file_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    status: PaperStatus
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    page_count: int = Field(default=0, ge=0)
    text_page_count: int = Field(default=0, ge=0)
    text_char_count: int = Field(default=0, ge=0)
    ocr_required_pages: list[int] = Field(default_factory=list)
    indexed_chunk_count: int = Field(default=0, ge=0)
    index_fingerprint: str | None = None
    indexed_at: datetime | None = None
    error: str | None = None
