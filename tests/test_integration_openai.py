"""Credential-gated OpenAI integration checks (never run in the default suite)."""

from __future__ import annotations

import math
import os
import unittest

from langchain_core.documents import Document

from researchmate.config import get_settings
from researchmate.graphs.qa_graph import build_qa_graph
from researchmate.retrieval.retrieval_tools import RetrievedPassage
from researchmate.services.llm_service import create_chat_model, create_embeddings


_SETTINGS = get_settings()
_INTEGRATION_ENABLED = os.getenv("RESEARCHMATE_RUN_INTEGRATION", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
_SKIP_REASON = (
    "Set RESEARCHMATE_RUN_INTEGRATION=true and configure OPENAI_API_KEY to run paid API integration checks."
)


@unittest.skipUnless(_INTEGRATION_ENABLED and _SETTINGS.openai_api_key, _SKIP_REASON)
class OpenAIIntegrationTests(unittest.TestCase):
    """Small live checks for configured LangChain OpenAI integrations."""

    def setUp(self) -> None:
        self.settings = _SETTINGS

    def test_chat_model_returns_a_real_response(self) -> None:
        response = create_chat_model(self.settings).invoke(
            "Reply with a short confirmation that the integration is connected."
        )

        self.assertTrue(str(response.content).strip())

    def test_embedding_model_returns_finite_vector_values(self) -> None:
        vector = create_embeddings(self.settings).embed_query(
            "A research paper about retrieval evaluation."
        )

        self.assertGreater(len(vector), 0)
        self.assertTrue(all(math.isfinite(value) for value in vector))

    def test_grounded_qa_graph_invokes_structured_chat_model(self) -> None:
        document = Document(
            page_content="The trial measured recall as its primary outcome.",
            metadata={
                "document_id": "a" * 32,
                "paper_title": "QA integration fixture",
                "page_number": 2,
                "chunk_id": "integration-chunk-2",
            },
        )

        class OnePassageRetriever:
            def retrieve(self, query, selected_document_ids=None, *, top_k=None):
                return [RetrievedPassage(document, distance=0.0)]

        graph = build_qa_graph(
            settings=self.settings,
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
        self.assertIn("trial measured recall", result["generated_response"].lower())


if __name__ == "__main__":
    unittest.main()
