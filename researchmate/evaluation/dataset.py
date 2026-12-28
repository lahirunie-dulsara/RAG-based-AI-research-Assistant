"""Validated JSON and JSONL formats for curated RAG evaluation cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class EvaluationExample(BaseModel):
    """One manually curated question, answer, source set, and relevant passages."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    expected_source_documents: list[str] = Field(min_length=1)
    expected_relevant_passages: list[str] = Field(min_length=1)
    candidate_document_ids: list[str] | None = None


def load_evaluation_dataset(path: str | Path) -> list[EvaluationExample]:
    """Load a JSON array, an object with `examples`, or newline-delimited JSON."""
    dataset_path = Path(path)
    try:
        source = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read evaluation dataset: {dataset_path}") from exc
    try:
        if dataset_path.suffix.lower() == ".jsonl":
            raw: Any = [json.loads(line) for line in source.splitlines() if line.strip()]
        else:
            raw = json.loads(source)
        if isinstance(raw, dict):
            raw = raw.get("examples")
        if not isinstance(raw, list) or not raw:
            raise ValueError("The evaluation dataset must contain a non-empty array of examples.")
        return [EvaluationExample.model_validate(item) for item in raw]
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"The evaluation dataset is not valid: {exc}") from exc


def write_example_dataset(path: str | Path, examples: list[EvaluationExample]) -> None:
    """Write curated cases as UTF-8 JSONL, one case per line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(example.model_dump_json() + "\n" for example in examples),
        encoding="utf-8",
    )
