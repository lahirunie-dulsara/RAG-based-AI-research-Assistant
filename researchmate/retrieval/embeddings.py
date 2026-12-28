"""Embedding integration boundary."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from researchmate.config import Settings
from researchmate.services.llm_service import create_embeddings


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Create the configured LangChain OpenAI embedding integration."""
    return create_embeddings(settings)
