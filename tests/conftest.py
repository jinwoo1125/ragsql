"""Shared fixtures: a fake fastembed, so local-embedding tests never download a model."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

DIM = 8


class FakeTextEmbedding:
    """Records how fastembed is used; vectors depend only on (model, text)."""

    loads: list[tuple[str, str]] = []
    calls: list[tuple[str, list[str], int]] = []
    fail: Exception | None = None

    def __init__(self, model_name: str, *, cache_dir: str | None = None) -> None:
        if FakeTextEmbedding.fail is not None:
            raise FakeTextEmbedding.fail
        FakeTextEmbedding.loads.append((model_name, str(cache_dir)))
        self.model_name = model_name

    def embed(self, texts: list[str], batch_size: int = 256) -> Any:
        FakeTextEmbedding.calls.append((self.model_name, list(texts), batch_size))
        for text in texts:
            seed = sum(map(ord, self.model_name + text))
            yield [float((seed * (i + 3)) % 17 + 1) for i in range(DIM)]


@pytest.fixture
def fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> type[FakeTextEmbedding]:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    FakeTextEmbedding.loads, FakeTextEmbedding.calls, FakeTextEmbedding.fail = [], [], None
    return FakeTextEmbedding


@pytest.fixture
def no_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)  # import raises ImportError
