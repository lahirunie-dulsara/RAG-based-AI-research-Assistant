"""Opt-in local Ollama checks; they do not use OpenAI or other hosted APIs."""

from __future__ import annotations

import math
import os
import unittest
from dataclasses import replace

from langchain_core.documents import Document

from researchmate.config import get_settings
from researchmate.graphs.qa_graph import build_qa_graph
from researchmate.retrieval.retrieval_tools import RetrievedPassage
from researchmate.services.llm_service import create_chat_model, create_embeddings


_RUN_LOCAL = os.getenv("RESEARCHMATE_RUN_OLLAMA_INTEGRATION", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
_SETTINGS = replace(get_settings(), model_provider="ollama")
_SKIP_REASON = (
    "Set RESEARCHMATE_RUN_OLLAMA_INTEGRATION=true after starting Ollama and pulling both configured models."
)


@unittest.skipUnless(_RUN_LOCAL, _SKIP_REASON)
class OllamaIntegrationTests(unittest.TestCase):
    """Live local chat, embedding, and structured QA checks."""

    def test_chat_model_returns_a_real_response(self) -> None:
        response = create_chat_model(_SETTINGS).invoke(
            "Reply with one short word confirming you are ready."
        )
        self.assertTrue(str(response.content).strip())

    def test_embedding_model_returns_finite_vector_values(self) -> None:
        vector = create_embeddings(_SETTINGS).embed_query(
            "A research paper about retrieval evaluation."
        )
        self.assertGreater(len(vector), 0)
        self.assertTrue(all(math.isfinite(value) for value in vector))

    def test_grounded_qa_graph_returns_a_cited_answer(self) -> None:
        document = Document(
            page_content="The trial measured recall as its primary outcome.",
            metadata={
                "document_id": "a" * 32,
                "paper_title": "QA integration fixture",
                "page_number": 2,
                "chunk_id": "ollama-integration-chunk-2",
            },
        )

        class OnePassageRetriever:
            def retrieve(self, query, selected_document_ids=None, *, top_k=None):
                return [RetrievedPassage(document, distance=0.0)]

        graph = build_qa_graph(
            settings=_SETTINGS,
            retriever_service=OnePassageRetriever(),  # type: ignore[arg-type]
        )
        result = graph.invoke(
            {
                "user_query": "What outcome did the trial measure?",
                "selected_document_ids": ["a" * 32],
            }
        )
        self.assertEqual(result["task_status"], "completed")
        self.assertTrue(result["citations"])
        self.assertIn("recall", result["generated_response"].lower())


if __name__ == "__main__":
    unittest.main()
