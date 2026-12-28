"""Factories for LangChain chat and embedding integrations."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from researchmate.config import Settings, get_settings


def create_chat_model(settings: Settings | None = None) -> ChatOpenAI:
    """Create a configured chat model; no network call occurs until invocation."""
    resolved = settings or get_settings()
    return ChatOpenAI(
        model=resolved.openai_model,
        api_key=resolved.require_openai_api_key(),
        temperature=0,
        timeout=60,
        max_retries=3,
    )


def create_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Create a configured OpenAI embedding integration."""
    resolved = settings or get_settings()
    return OpenAIEmbeddings(
        model=resolved.openai_embedding_model,
        api_key=resolved.require_openai_api_key(),
        request_timeout=60,
        max_retries=3,
    )


def configure_langsmith(settings: Settings | None = None) -> None:
    """Apply opt-in LangSmith environment settings without logging credentials."""
    resolved = settings or get_settings()
    os.environ["LANGSMITH_TRACING"] = str(resolved.langsmith_tracing).lower()
    if resolved.langsmith_tracing:
        os.environ["LANGSMITH_API_KEY"] = resolved.langsmith_api_key or ""
        os.environ["LANGSMITH_PROJECT"] = resolved.langsmith_project
