"""`--provider local` / LocalEmbeddingProvider (#81), against a fake fastembed: no download."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ragsql import Engine
from ragsql.backends import DuckDBBackend
from ragsql.cli import _build_providers, main
from ragsql.providers import (
    DEFAULT_LOCAL_MODEL,
    LocalEmbeddingProvider,
    MockEmbeddingProvider,
    MockLLMProvider,
)
from ragsql.providers import local as local_mod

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


def test_embed_loads_the_default_model_once(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    provider = LocalEmbeddingProvider(cache_dir=tmp_path, batch_size=4)
    first = provider.embed(["a", "b"])
    again = provider.embed(["a"])
    assert len(first) == 2 and all(len(v) == DIM for v in first)
    assert all(isinstance(x, float) for x in first[0])
    assert again[0] == first[0]
    assert fake_fastembed.loads == [(DEFAULT_LOCAL_MODEL, str(tmp_path))]
    assert fake_fastembed.calls[0] == (DEFAULT_LOCAL_MODEL, ["a", "b"], 4)
    assert provider.embed([]) == []


def test_embed_with_another_model_loads_it_separately(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    provider = LocalEmbeddingProvider(cache_dir=tmp_path)
    provider.embed(["a"])
    other = provider.embed(["a"], model="minishlab/potion-multilingual-128M")
    provider.embed(["b"], model="minishlab/potion-multilingual-128M")
    assert [name for name, _ in fake_fastembed.loads] == [
        DEFAULT_LOCAL_MODEL,
        "minishlab/potion-multilingual-128M",
    ]
    assert other != provider.embed(["a"])


def test_load_failure_names_the_model_and_cache(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    fake_fastembed.fail = OSError("no network")
    provider = LocalEmbeddingProvider(cache_dir=tmp_path)
    with pytest.raises(RuntimeError) as exc:
        provider.embed(["a"])
    message = str(exc.value)
    assert DEFAULT_LOCAL_MODEL in message and str(tmp_path) in message
    assert "no network" in message and "FASTEMBED_CACHE_PATH" in message


def test_missing_extra_is_reported(no_fastembed: None) -> None:
    with pytest.raises(RuntimeError, match=r"ragsql\[local\]"):
        LocalEmbeddingProvider()


def test_batch_size_is_validated(fake_fastembed: type[FakeTextEmbedding]) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        LocalEmbeddingProvider(batch_size=0)


def test_model_cache_location(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "env"))
    assert local_mod.default_model_cache() == tmp_path / "env"
    monkeypatch.delenv("FASTEMBED_CACHE_PATH")
    default = local_mod.default_model_cache()
    assert default.parts[-2:] == ("ragsql", "models")
    assert "fastembed_cache" not in str(default)  # not fastembed's temp-dir default


def test_ingest_records_the_local_model_id(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    (tmp_path / "a.md").write_text("연차 이월은 최대 5일까지 가능합니다.", encoding="utf-8")
    backend = DuckDBBackend()
    engine = Engine(
        backend=backend, embedder=LocalEmbeddingProvider(cache_dir=tmp_path), base_dir=tmp_path
    )
    result = engine.execute("INGEST FROM '*.md' INTO kb")
    assert result.embed_model == DEFAULT_LOCAL_MODEL  # type: ignore[union-attr]
    assert backend.collection_embed_model("kb") == DEFAULT_LOCAL_MODEL
    rows = engine.execute("SELECT chunk_id FROM kb WHERE content SIMILAR TO '연차' LIMIT 1")
    assert len(rows.rows) == 1  # type: ignore[union-attr]
    assert {name for name, _, _ in fake_fastembed.calls} == {DEFAULT_LOCAL_MODEL}


def test_a_changed_default_model_is_rejected_on_upsert(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    (tmp_path / "a.md").write_text("first", encoding="utf-8")
    backend = DuckDBBackend()
    old = LocalEmbeddingProvider(cache_dir=tmp_path, default_model="old/model")
    Engine(backend=backend, embedder=old, base_dir=tmp_path).execute("INGEST FROM '*.md' INTO kb")
    # Reopened later with another default: the stored id wins, so embeddings never mix.
    new = LocalEmbeddingProvider(cache_dir=tmp_path, default_model="new/model")
    engine = Engine(backend=backend, embedder=new, base_dir=tmp_path)
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    engine.execute("INGEST FROM 'b.md' INTO kb")
    assert backend.collection_embed_model("kb") == "old/model"
    assert {name for name, _, _ in fake_fastembed.calls} == {"old/model"}


def test_a_mock_collection_is_not_silently_extended_with_local_vectors(
    fake_fastembed: type[FakeTextEmbedding], tmp_path: Path
) -> None:
    (tmp_path / "a.md").write_text("first", encoding="utf-8")
    backend = DuckDBBackend()
    Engine(backend=backend, embedder=MockEmbeddingProvider(), base_dir=tmp_path).execute(
        "INGEST FROM '*.md' INTO kb"
    )
    engine = Engine(
        backend=backend, embedder=LocalEmbeddingProvider(cache_dir=tmp_path), base_dir=tmp_path
    )
    with pytest.raises(ValueError, match="DROP the collection"):
        engine.execute("INGEST FROM '*.md' INTO kb")


def test_providers_without_record_model_keep_recording_default(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("first", encoding="utf-8")
    backend = DuckDBBackend()
    engine = Engine(backend=backend, base_dir=tmp_path)
    assert engine.execute("INGEST FROM '*.md' INTO kb").embed_model == "default"  # type: ignore[union-attr]
    assert backend.collection_embed_model("kb") is None


def test_cli_builds_the_local_embedder_and_keeps_the_mock_llm(
    fake_fastembed: type[FakeTextEmbedding],
) -> None:
    kwargs = _build_providers("local", None, None)
    assert isinstance(kwargs["embedder"], LocalEmbeddingProvider)
    assert kwargs["embedder"].default_model == DEFAULT_LOCAL_MODEL
    assert "llm" not in kwargs  # Engine falls back to the mock LLM
    picked = _build_providers("local", "minishlab/potion-multilingual-128M", None)
    assert picked["embedder"].default_model == "minishlab/potion-multilingual-128M"
    assert isinstance(Engine(**kwargs).llm, MockLLMProvider)


def test_cli_local_accepts_embed_model_and_rejects_llm_model(
    fake_fastembed: type[FakeTextEmbedding], capsys: pytest.CaptureFixture[str]
) -> None:
    out = io.StringIO()
    rc = main(["--provider", "local", "--embed-model", "x/y", "-c", "SHOW COLLECTIONS;"], out=out)
    assert rc == 0
    with pytest.raises(SystemExit) as exc:
        main(["--provider", "local", "--llm-model", "l", "-c", "SHOW COLLECTIONS;"])
    assert exc.value.code == 2
    assert "local embeds only" in capsys.readouterr().err


def test_cli_local_without_the_extra_fails_cleanly(no_fastembed: None) -> None:
    err = io.StringIO()
    assert main(["--provider", "local", "-c", "SHOW COLLECTIONS;"], err=err) == 1
    assert err.getvalue().startswith("Error: ") and "ragsql[local]" in err.getvalue()
