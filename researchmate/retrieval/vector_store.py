"""Persistent Chroma vector-store construction through LangChain."""

from __future__ import annotations

import hashlib

from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from researchmate.config import Settings, get_settings
from researchmate.retrieval.embeddings import get_embeddings

COLLECTION_NAME = "researchmate_papers"


def collection_name_for(settings: Settings) -> str:
    """Use a separate Chroma collection per embedding space/dimension."""
    suffix = hashlib.sha256(settings.embedding_identity.encode("utf-8")).hexdigest()[:12]
    return f"{COLLECTION_NAME}_{suffix}"


def create_vector_store(
    settings: Settings | None = None,
    *,
    embedding_function: Embeddings | None = None,
    with_embeddings: bool = True,
) -> Chroma:
    """Open the persistent Chroma collection, optionally without an embedder."""
    resolved = settings or get_settings()
    embeddings = embedding_function
    if with_embeddings and embeddings is None:
        embeddings = get_embeddings(resolved)
    return Chroma(
        collection_name=collection_name_for(resolved),
        embedding_function=embeddings,
        persist_directory=str(resolved.chroma_dir),
    )
