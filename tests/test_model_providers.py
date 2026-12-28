"""Provider selection tests that never contact OpenAI or Ollama."""

from unittest import TestCase
from unittest.mock import patch

from researchmate.config import Settings
from researchmate.schemas.research_schemas import AnswerDraft
from researchmate.services.llm_service import create_chat_model, create_embeddings


class LocalProviderTests(TestCase):
    def test_ollama_chat_does_not_require_an_openai_key(self) -> None:
        settings = Settings(
            model_provider="ollama",
            ollama_base_url="http://localhost:11434",
            ollama_chat_model="qwen2.5:3b",
        )
        with patch("researchmate.services.llm_service.ChatOllama") as factory:
            create_chat_model(settings)
        factory.assert_called_once_with(
            model="qwen2.5:3b",
            base_url="http://localhost:11434",
            temperature=0,
            num_predict=4096,
        )

    def test_ollama_embeddings_use_local_model_without_openai_key(self) -> None:
        settings = Settings(
            model_provider="ollama",
            ollama_base_url="http://localhost:11434",
            ollama_embedding_model="nomic-embed-text",
        )
        with patch("researchmate.services.llm_service.OllamaEmbeddings") as factory:
            create_embeddings(settings)
        factory.assert_called_once_with(
            model="nomic-embed-text",
            base_url="http://localhost:11434",
        )

    def test_embedding_identity_tracks_provider_and_embedding_model(self) -> None:
        openai_settings = Settings(openai_embedding_model="text-embedding-3-small")
        ollama_settings = Settings(
            model_provider="ollama", ollama_embedding_model="nomic-embed-text"
        )
        self.assertNotEqual(openai_settings.embedding_identity, ollama_settings.embedding_identity)

    def test_ollama_model_builds_langchain_structured_output_runnable(self) -> None:
        model = create_chat_model(Settings(model_provider="ollama"))
        structured = model.with_structured_output(AnswerDraft)
        self.assertIsNotNone(structured)


if __name__ == "__main__":
    import unittest

    unittest.main()
