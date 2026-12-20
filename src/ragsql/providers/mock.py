"""Deterministic offline mock providers for testing and local demos without API keys."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")


def _extract_weighted_features(text: str) -> list[tuple[str, float]]:
    features: list[tuple[str, float]] = []
    for word in _TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower()):
        features.append((word, 2.0))
        if len(word) >= 3 and _HANGUL_RE.search(word):
            for i in range(len(word) - 1):
                features.append((word[i : i + 2], 1.0))
    return features


def _extract_features(text: str) -> list[str]:
    return [feat for feat, _ in _extract_weighted_features(text)]


class MockEmbeddingProvider:
    """Deterministic feature-hashing embedding provider (L2-normalized, Korean/English aware)."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self.dim = dim

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> list[tuple[float, ...]]:
        _ = model
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat, weight in _extract_weighted_features(text):
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
            vectors.append(tuple(vec))
        return vectors


class MockRerankerProvider:
    """Deterministic lexical-overlap reranker for offline testing and benchmarks."""

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        model: str | None = None,
    ) -> list[tuple[int, float]]:
        _ = model
        if top_k <= 0 or not documents:
            return []
        q_feats = set(_extract_features(query))
        q_lower = query.strip().lower()
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            if not q_feats:
                scored.append((idx, 0.0))
                continue
            d_feats = set(_extract_features(doc))
            overlap = len(q_feats & d_feats) / len(q_feats)
            phrase_bonus = 0.2 if q_lower and q_lower in doc.lower() else 0.0
            score = min(1.0, overlap + phrase_bonus)
            scored.append((idx, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


class MockLLMProvider:
    """Deterministic extractive mock LLM for offline end-to-end ASK queries."""

    def generate(
        self,
        question: str,
        contexts: Sequence[str],
        *,
        model: str | None = None,
    ) -> str:
        _ = model
        first = next((context.strip() for context in contexts if context.strip()), "")
        if not first:
            return f"관련 문서를 찾지 못했습니다: {question}"
        lead = first.splitlines()[0]
        return f"[Mock Answer] {lead}"
