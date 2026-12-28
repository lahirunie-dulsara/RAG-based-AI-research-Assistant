"""Tests for environment settings and model configuration validation."""

import os
import unittest
from unittest.mock import patch

from researchmate.config import ConfigurationError, Settings


class SettingsTests(unittest.TestCase):
    def test_environment_values_are_loaded_and_paths_resolved(self) -> None:
        env = {
            "OPENAI_API_KEY": "test-secret",
            "OPENAI_MODEL": "test-chat-model",
            "OPENAI_EMBEDDING_MODEL": "test-embedding-model",
            "MODEL_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "OLLAMA_CHAT_MODEL": "qwen-test",
            "OLLAMA_EMBEDDING_MODEL": "embed-test",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "trace-secret",
            "CHUNK_SIZE": "900",
            "CHUNK_OVERLAP": "100",
            "RETRIEVAL_TOP_K": "8",
            "UPLOADS_DIR": "tmp/papers",
            "PAPER_REGISTRY_PATH": "tmp/registry.json",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(env_file=None)

        self.assertEqual(settings.openai_model, "test-chat-model")
        self.assertEqual(settings.openai_embedding_model, "test-embedding-model")
        self.assertEqual(settings.model_provider, "ollama")
        self.assertEqual(settings.ollama_chat_model, "qwen-test")
        self.assertEqual(settings.embedding_identity, "ollama:embed-test")
        self.assertTrue(settings.langsmith_tracing)
        self.assertEqual(settings.chunk_size, 900)
        self.assertEqual(settings.chunk_overlap, 100)
        self.assertEqual(settings.retrieval_top_k, 8)
        self.assertTrue(settings.uploads_dir.is_absolute())
        self.assertEqual(settings.paper_registry_path.name, "registry.json")
        self.assertNotIn("test-secret", repr(settings))
        self.assertNotIn("trace-secret", repr(settings))

    def test_invalid_chunk_overlap_is_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            Settings(chunk_size=100, chunk_overlap=100)

    def test_tracing_requires_a_key(self) -> None:
        with self.assertRaises(ConfigurationError):
            Settings(langsmith_tracing=True)

    def test_missing_openai_key_has_actionable_error(self) -> None:
        settings = Settings()
        with self.assertRaisesRegex(ConfigurationError, "OPENAI_API_KEY"):
            settings.require_openai_api_key()

    def test_invalid_model_provider_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "MODEL_PROVIDER"):
            Settings(model_provider="unknown")


if __name__ == "__main__":
    unittest.main()
