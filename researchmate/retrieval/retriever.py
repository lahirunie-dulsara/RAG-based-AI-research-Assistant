"""LangChain retriever and application retrieval service for Chroma."""

from __future__ import annotations

from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from researchmate.config import Settings, get_settings
from researchmate.retrieval.retrieval_tools import (
    RetrievedPassage,
    build_document_filter,
    to_retrieved_passages,
)
from researchmate.retrieval.vector_store import create_vector_store


class ScoredChromaRetriever(BaseRetriever):
    """BaseRetriever implementation that retains Chroma distances in metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: Chroma
    top_k: int = Field(gt=0)
    selected_document_ids: list[str] | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not query.strip() or self.selected_document_ids == []:
            return []

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=self.top_k,
            filter=build_document_filter(self.selected_document_ids),
        )
        documents: list[Document] = []
        for document, distance in results:
            metadata = {**document.metadata, "retrieval_distance": float(distance)}
            documents.append(Document(page_content=document.page_content, metadata=metadata))
        return documents


class RetrieverService:
    """Construct scoped LangChain retrievers and expose inspectable evidence."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        vector_store: Chroma | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store or create_vector_store(self.settings)

    def get_retriever(
        self,
        selected_document_ids: Sequence[str] | None = None,
        *,
        top_k: int | None = None,
    ) -> ScoredChromaRetriever:
        resolved_top_k = self.settings.retrieval_top_k if top_k is None else top_k
        if resolved_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        normalized_ids = (
            None
            if selected_document_ids is None
            else list(dict.fromkeys(item.strip() for item in selected_document_ids if item.strip()))
        )
        return ScoredChromaRetriever(
            vector_store=self.vector_store,
            top_k=resolved_top_k,
            selected_document_ids=normalized_ids,
        )

    def retrieve(
        self,
        query: str,
        selected_document_ids: Sequence[str] | None = None,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        if not query.strip():
            raise ValueError("A non-empty research question is required.")
        retriever = self.get_retriever(selected_document_ids, top_k=top_k)
        return to_retrieved_passages(retriever.invoke(query))
