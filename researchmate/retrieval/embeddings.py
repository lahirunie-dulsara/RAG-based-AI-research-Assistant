"""Embedding integration boundary."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from researchmate.config import Settings
from researchmate.services.llm_service import create_embeddings


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Create the configured LangChain embedding integration."""
    return create_embeddings(settings)
