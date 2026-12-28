"""Small atomic JSON repository for uploaded-paper metadata."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from pydantic import ValidationError

from researchmate.schemas.papers import PaperRecord

logger = logging.getLogger(__name__)


class PaperRegistryError(RuntimeError):
    """Raised when the local paper registry cannot be read or written safely."""


class PaperRepository:
    """Persist paper records without storing extracted text or secrets."""

    def __init__(self, registry_path: str | Path) -> None:
        self.path = Path(registry_path)
        self._lock = threading.RLock()

    def list_all(self) -> list[PaperRecord]:
        with self._lock:
            return self._read()

    def get(self, document_id: str) -> PaperRecord | None:
        return next((paper for paper in self.list_all() if paper.document_id == document_id), None)

    def find_by_hash(self, file_hash: str) -> PaperRecord | None:
        return next((paper for paper in self.list_all() if paper.file_hash == file_hash), None)

    def upsert(self, record: PaperRecord) -> None:
        with self._lock:
            records = self._read()
            for index, current in enumerate(records):
                if current.document_id == record.document_id:
                    records[index] = record
                    break
            else:
                records.append(record)
            self._write(records)

    def delete(self, document_id: str) -> PaperRecord | None:
        with self._lock:
            records = self._read()
            removed = next((paper for paper in records if paper.document_id == document_id), None)
            if removed is None:
                return None
            self._write([paper for paper in records if paper.document_id != document_id])
            return removed

    def _read(self) -> list[PaperRecord]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("registry root must be a list")
            return [PaperRecord.model_validate(item) for item in raw]
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            logger.exception("Could not load the paper registry at %s", self.path)
            raise PaperRegistryError(
                "The local paper registry is unreadable. Preserve the file and inspect it before continuing."
            ) from exc

    def _write(self, records: list[PaperRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(
                    [record.model_dump(mode="json") for record in records],
                    temporary_file,
                    ensure_ascii=False,
                    indent=2,
                )
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.path)
        except OSError as exc:
            logger.exception("Could not write the paper registry at %s", self.path)
            raise PaperRegistryError("The paper registry could not be saved.") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink(missing_ok=True)
