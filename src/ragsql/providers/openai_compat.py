"""Zero-dependency HTTP providers: OpenAI-compatible (OpenAI, Ollama /v1, vLLM) and rerank APIs."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

OPENAI_BASE_URL = "https://api.openai.com/v1"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_ERROR_BYTES = 4096


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, host, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block cross-origin and scheme-downgrade redirects so bearer tokens never leak."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _ = (fp, code, msg, headers)
        old_scheme, old_host, old_port = _origin(req.full_url)
        new_scheme, new_host, new_port = _origin(newurl)
        if (
            new_scheme not in ("http", "https")
            or (old_scheme == "https" and new_scheme != "https")
            or (old_host, old_port, old_scheme) != (new_host, new_port, new_scheme)
        ):
            raise RuntimeError(f"Refusing cross-origin redirect from {req.full_url} to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler())


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # The body carries the API's reason (e.g. unknown model); HTTPError's message drops it.
        try:
            detail = exc.read(_MAX_ERROR_BYTES).decode("utf-8", errors="replace")[:500]
        finally:
            exc.close()
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def _checked_base_url(base_url: str) -> str:
    if urlparse(base_url).scheme not in ("http", "https"):
        raise ValueError(f"base_url must use http or https, got {base_url!r}")
    return base_url.rstrip("/")


def _resolve_api_key(base_url: str, api_key: str | None) -> str | None:
    """Explicit key wins; OPENAI_API_KEY is only ever sent to the official OpenAI endpoint."""
    if api_key is not None:
        return api_key
    return os.environ.get("OPENAI_API_KEY") if base_url == OPENAI_BASE_URL else None


def _ensure_auth(
    base_url: str,
    api_key: str | None,
    hint: str = "set OPENAI_API_KEY for the OpenAI API, or pass api_key= for a custom base_url",
) -> None:
    is_local = urlparse(base_url).hostname in _LOCAL_HOSTS
    if not api_key and not is_local:
        raise RuntimeError(f"API key is required ({hint}).")


class OpenAICompatEmbeddingProvider:
    """Embedding provider for OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        default_model: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = _resolve_api_key(self.base_url, api_key)
        self.default_model = default_model
        self.timeout = timeout

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        batch_size: int = 64,
    ) -> list[tuple[float, ...]]:
        """Embed texts in requests of at most `batch_size` inputs (APIs cap inputs per call)."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if not texts:
            return []
        _ensure_auth(self.base_url, self._api_key)
        vectors: list[tuple[float, ...]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            body = {
                "model": model or self.default_model,
                "input": batch,
            }
            resp = _post_json(
                f"{self.base_url}/embeddings",
                body,
                api_key=self._api_key,
                timeout=self.timeout,
            )
            data = resp.get("data") if isinstance(resp, dict) else None
            if not isinstance(data, list) or len(data) != len(batch):
                got = len(data) if isinstance(data, list) else type(data).__name__
                raise RuntimeError(
                    f"Embedding response from {self.base_url} returned {got} item(s) "
                    f"for batch of {len(batch)}"
                )
            by_index: dict[int, tuple[float, ...]] = {}
            for item in data:
                if not isinstance(item, dict):
                    raise RuntimeError(f"Embedding response item from {self.base_url} is invalid")
                idx = item.get("index")
                raw_vec = item.get("embedding")
                if type(idx) is not int or not 0 <= idx < len(batch) or idx in by_index:
                    raise RuntimeError(
                        f"Embedding response from {self.base_url} has invalid index {idx!r}"
                    )
                if not isinstance(raw_vec, list) or not raw_vec:
                    raise RuntimeError(
                        f"Embedding response from {self.base_url} has invalid embedding vector"
                    )
                vec: list[float] = []
                for v in raw_vec:
                    if isinstance(v, bool) or not isinstance(v, int | float):
                        raise RuntimeError(
                            f"Embedding response from {self.base_url} has non-numeric value {v!r}"
                        )
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise RuntimeError(
                            f"Embedding response from {self.base_url} has non-finite value {fv!r}"
                        )
                    vec.append(fv)
                by_index[idx] = tuple(vec)
            vectors.extend(by_index[i] for i in range(len(batch)))
        return vectors


class OpenAICompatLLMProvider:
    """Chat completion provider for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        default_model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = _resolve_api_key(self.base_url, api_key)
        self.default_model = default_model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        contexts: Sequence[str],
        *,
        model: str | None = None,
    ) -> str:
        _ensure_auth(self.base_url, self._api_key)
        context_block = "\n\n".join(f"[{i + 1}] {ctx}" for i, ctx in enumerate(contexts))
        body = {
            "model": model or self.default_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer the user question concisely using only the provided context. "
                        "If the context does not contain the answer, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                },
            ],
            "temperature": 0.0,
        }
        resp = _post_json(
            f"{self.base_url}/chat/completions",
            body,
            api_key=self._api_key,
            timeout=self.timeout,
        )
        choices = resp.get("choices") if isinstance(resp, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"LLM response from {self.base_url} has no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError(f"LLM response from {self.base_url} has no text content")
        return content.strip()


class HTTPRerankerProvider:
    """Reranker for Cohere-style `/rerank` endpoints (Cohere v2, Jina, vLLM, Infinity).

    Sends `{model, query, documents, top_n}` and reads `results[].{index, relevance_score}`.
    The API key is only what you pass: no environment variable is read here.
    """

    def __init__(
        self,
        *,
        base_url: str,
        default_model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = _checked_base_url(base_url)
        self._api_key = api_key
        self.default_model = default_model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        model: str | None = None,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or not documents:
            return []
        _ensure_auth(
            self.base_url,
            self._api_key,
            hint="set COHERE_API_KEY / JINA_API_KEY for --reranker cohere / jina, "
            "or pass api_key= for a custom base_url",
        )
        resp = _post_json(
            f"{self.base_url}/rerank",
            {
                "model": model or self.default_model,
                "query": query,
                "documents": list(documents),
                "top_n": top_k,
            },
            api_key=self._api_key,
            timeout=self.timeout,
        )
        results = resp.get("results") if isinstance(resp, dict) else None
        if not isinstance(results, list):
            raise RuntimeError(f"Rerank response from {self.base_url} has no results list")
        ranked: list[tuple[int, float]] = []
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                raise RuntimeError(f"Rerank response item from {self.base_url} is invalid")
            idx = item.get("index")
            if type(idx) is not int or not 0 <= idx < len(documents):
                raise ValueError(f"Rerank API returned out-of-range document index {idx!r}")
            if idx in seen:
                raise ValueError(f"Rerank API returned duplicate document index {idx}")
            raw_score = item.get("relevance_score")
            if (
                isinstance(raw_score, bool)
                or not isinstance(raw_score, int | float)
                or not math.isfinite(float(raw_score))
            ):
                raise RuntimeError(f"Rerank API returned invalid relevance_score {raw_score!r}")
            seen.add(idx)
            ranked.append((idx, float(raw_score)))
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked[:top_k]
