"""Validated environment-backed settings for ResearchMate AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(ValueError):
    """Raised when application configuration is invalid or incomplete."""


def _read_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean value (true or false).")


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc


def _project_path(env_name: str, default: str) -> Path:
    path = Path(os.getenv(env_name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings; secrets are excluded from repr output."""

    openai_api_key: str | None = field(default=None, repr=False)
    openai_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    model_provider: str = "openai"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = field(default=None, repr=False)
    langsmith_project: str = "researchmate-ai"
    chunk_size: int = 1200
    chunk_overlap: int = 180
    retrieval_top_k: int = 5
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma_db"
    checkpoint_db: Path = PROJECT_ROOT / "data" / "checkpoints.sqlite"
    paper_registry_path: Path = PROJECT_ROOT / "data" / "papers.json"

    def __post_init__(self) -> None:
        if self.model_provider not in {"openai", "ollama"}:
            raise ConfigurationError("MODEL_PROVIDER must be 'openai' or 'ollama'.")
        if not self.ollama_base_url.strip():
            raise ConfigurationError("OLLAMA_BASE_URL cannot be empty.")
        if not self.ollama_chat_model.strip():
            raise ConfigurationError("OLLAMA_CHAT_MODEL cannot be empty.")
        if not self.ollama_embedding_model.strip():
            raise ConfigurationError("OLLAMA_EMBEDDING_MODEL cannot be empty.")
        if not self.openai_model.strip():
            raise ConfigurationError("OPENAI_MODEL cannot be empty.")
        if not self.openai_embedding_model.strip():
            raise ConfigurationError("OPENAI_EMBEDDING_MODEL cannot be empty.")
        if self.chunk_size <= 0:
            raise ConfigurationError("CHUNK_SIZE must be greater than zero.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigurationError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE.")
        if self.retrieval_top_k <= 0:
            raise ConfigurationError("RETRIEVAL_TOP_K must be greater than zero.")
        if self.langsmith_tracing and not self.langsmith_api_key:
            raise ConfigurationError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true.")

    @classmethod
    def from_env(cls, env_file: str | Path | None = ".env") -> "Settings":
        """Load settings from environment variables and an optional dotenv file."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)

        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip(),
            openai_embedding_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ).strip(),
            model_provider=os.getenv("MODEL_PROVIDER", "openai").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b").strip(),
            ollama_embedding_model=os.getenv(
                "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"
            ).strip(),
            langsmith_tracing=_read_bool("LANGSMITH_TRACING", False),
            langsmith_api_key=os.getenv("LANGSMITH_API_KEY") or None,
            langsmith_project=os.getenv("LANGSMITH_PROJECT", "researchmate-ai").strip(),
            chunk_size=_read_int("CHUNK_SIZE", 1200),
            chunk_overlap=_read_int("CHUNK_OVERLAP", 180),
            retrieval_top_k=_read_int("RETRIEVAL_TOP_K", 5),
            uploads_dir=_project_path("UPLOADS_DIR", "data/uploads"),
            chroma_dir=_project_path("CHROMA_DIR", "data/chroma_db"),
            checkpoint_db=_project_path("CHECKPOINT_DB", "data/checkpoints.sqlite"),
            paper_registry_path=_project_path("PAPER_REGISTRY_PATH", "data/papers.json"),
        )

    def require_openai_api_key(self) -> str:
        """Return the API key or raise a clear error without exposing its value."""
        if not self.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not configured. Add it to your environment or .env file."
            )
        return self.openai_api_key

    @property
    def embedding_identity(self) -> str:
        """Identify the embedding space so indexes cannot be reused across models."""
        if self.model_provider == "ollama":
            return f"ollama:{self.ollama_embedding_model}"
        return f"openai:{self.openai_embedding_model}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings.from_env()
