"""AI Providers for RAGSQL (embeddings, rerankers, LLMs)."""

from ragsql.providers.base import EmbeddingProvider, LLMProvider, RerankerProvider
from ragsql.providers.local import (
    DEFAULT_LOCAL_MODEL,
    LOCAL_MODEL_PRESETS,
    LocalEmbeddingProvider,
    resolve_local_model,
)
from ragsql.providers.mock import (
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
)
from ragsql.providers.openai_compat import (
    HTTPRerankerProvider,
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)

__all__ = [
    "DEFAULT_LOCAL_MODEL",
    "EmbeddingProvider",
    "HTTPRerankerProvider",
    "LLMProvider",
    "LOCAL_MODEL_PRESETS",
    "LocalEmbeddingProvider",
    "MockEmbeddingProvider",
    "MockLLMProvider",
    "MockRerankerProvider",
    "OpenAICompatEmbeddingProvider",
    "OpenAICompatLLMProvider",
    "RerankerProvider",
    "resolve_local_model",
]
