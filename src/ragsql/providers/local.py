"""In-process embeddings with fastembed (ONNX Runtime, no PyTorch): the `local` extra."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_LOCAL_MODEL = "google/embeddinggemma-300m"
LOCAL_MODEL_PRESETS: dict[str, str] = {
    "default": DEFAULT_LOCAL_MODEL,
    "fast": "minishlab/potion-multilingual-128M",
    "en-small": "BAAI/bge-small-en-v1.5",
}
_EXTRA_HINT = "local embeddings need the 'local' extra: pip install \"ragsql[local]\""


def resolve_local_model(name: str) -> str:
    """Resolve a short preset name ('fast', 'en-small', 'default') to its model id."""
    return LOCAL_MODEL_PRESETS.get(name, name)


def default_model_cache() -> Path:
    """Where models are kept: FASTEMBED_CACHE_PATH, else a per-user cache directory.

    fastembed's own default is the system temp directory, which is cleared on reboot and
    would download the model again.
    """
    env = os.environ.get("FASTEMBED_CACHE_PATH")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "ragsql" / "models"


def fastembed_available() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    return True


class LocalEmbeddingProvider:
    """Embeds in-process with fastembed; the model is downloaded once on first use.

    `record_model` is the model id an `INGEST` without `EMBED USING` records on the
    collection, so a later change of the default model is caught instead of silently
    mixing embeddings.
    """

    def __init__(
        self,
        *,
        default_model: str = DEFAULT_LOCAL_MODEL,
        cache_dir: str | Path | None = None,
        batch_size: int = 32,
    ) -> None:
        if not fastembed_available():
            raise RuntimeError(_EXTRA_HINT)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        resolved = resolve_local_model(default_model)
        self.default_model = resolved
        self.record_model = resolved
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_model_cache()
        self.batch_size = batch_size
        self._models: dict[str, Any] = {}  # ONNX session start-up is slow: load once per name
        self._lock = threading.Lock()

    def _load(self, name: str) -> Any:
        name = resolve_local_model(name)
        with self._lock:
            model = self._models.get(name)
            if model is not None:
                return model
            from fastembed import TextEmbedding

            try:
                model = TextEmbedding(name, cache_dir=str(self.cache_dir))
            except Exception as exc:  # unknown model, no network on first use, corrupt cache
                raise RuntimeError(
                    f"could not load local embedding model {name!r} (cache: {self.cache_dir}). "
                    "The first use downloads it, so it needs network access once; set "
                    f"FASTEMBED_CACHE_PATH to use another cache. Cause: {exc}"
                ) from exc
            self._models[name] = model
            return model

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> list[tuple[float, ...]]:
        if not texts:
            return []
        embedder = self._load(model or self.default_model)
        return [
            tuple(float(x) for x in vec)
            for vec in embedder.embed(list(texts), batch_size=self.batch_size)
        ]
