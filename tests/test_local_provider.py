"""`--provider local` / LocalEmbeddingProvider (#81), against a fake fastembed: no download."""

from __future__ import annotations

import io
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


def test_embed_loads_the_default_model_once(fake_fastembed: Any, tmp_path: Path) -> None:
    provider = LocalEmbeddingProvider(cache_dir=tmp_path, batch_size=4)
    first = provider.embed(["a", "b"])
    again = provider.embed(["a"])
    assert len(first) == 2 and all(len(v) == 8 for v in first)
    assert all(isinstance(x, float) for x in first[0])
    assert again[0] == first[0]
    assert fake_fastembed.loads == [(DEFAULT_LOCAL_MODEL, str(tmp_path))]
    assert fake_fastembed.calls[0] == (DEFAULT_LOCAL_MODEL, ["a", "b"], 4)
    assert provider.embed([]) == []


def test_embed_with_another_model_loads_it_separately(fake_fastembed: Any, tmp_path: Path) -> None:
    provider = LocalEmbeddingProvider(cache_dir=tmp_path)
    provider.embed(["a"])
    other = provider.embed(["a"], model="minishlab/potion-multilingual-128M")
    provider.embed(["b"], model="minishlab/potion-multilingual-128M")
    assert [name for name, _ in fake_fastembed.loads] == [
        DEFAULT_LOCAL_MODEL,
        "minishlab/potion-multilingual-128M",
    ]
    assert other != provider.embed(["a"])


def test_load_failure_names_the_model_and_cache(fake_fastembed: Any, tmp_path: Path) -> None:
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


def test_batch_size_is_validated(fake_fastembed: Any) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        LocalEmbeddingProvider(batch_size=0)


def test_model_cache_location(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "env"))
    assert local_mod.default_model_cache() == tmp_path / "env"
    monkeypatch.delenv("FASTEMBED_CACHE_PATH")
    default = local_mod.default_model_cache()
    assert default.parts[-2:] == ("ragsql", "models")
    assert "fastembed_cache" not in str(default)  # not fastembed's temp-dir default


def test_ingest_records_the_local_model_id(fake_fastembed: Any, tmp_path: Path) -> None:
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


def test_a_changed_default_model_is_rejected_on_upsert(fake_fastembed: Any, tmp_path: Path) -> None:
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
    fake_fastembed: Any, tmp_path: Path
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
    fake_fastembed: Any,
) -> None:
    kwargs = _build_providers("local", None, None)
    assert isinstance(kwargs["embedder"], LocalEmbeddingProvider)
    assert kwargs["embedder"].default_model == DEFAULT_LOCAL_MODEL
    assert "llm" not in kwargs  # Engine falls back to the mock LLM
    picked = _build_providers("local", "minishlab/potion-multilingual-128M", None)
    assert picked["embedder"].default_model == "minishlab/potion-multilingual-128M"
    assert isinstance(Engine(**kwargs).llm, MockLLMProvider)


def test_cli_local_accepts_embed_model_and_rejects_llm_model(
    fake_fastembed: Any, capsys: pytest.CaptureFixture[str]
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


def test_concurrent_load_initializes_model_once(fake_fastembed: Any, tmp_path: Path) -> None:
    import threading
    import time

    orig_init = fake_fastembed.__init__

    def slow_init(self: Any, model_name: str, cache_dir: str | None = None) -> None:
        time.sleep(0.05)
        orig_init(self, model_name, cache_dir=cache_dir)

    fake_fastembed.__init__ = slow_init
    try:
        provider = LocalEmbeddingProvider(cache_dir=tmp_path)
        barrier = threading.Barrier(4)
        results: list[Any] = []

        def worker() -> None:
            barrier.wait()
            results.append(provider.embed(["hello"]))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 4
        assert len(fake_fastembed.loads) == 1
    finally:
        fake_fastembed.__init__ = orig_init


def test_local_model_presets_resolve_to_full_ids(fake_fastembed: Any, tmp_path: Path) -> None:
    provider = LocalEmbeddingProvider(default_model="fast", cache_dir=tmp_path)
    assert provider.default_model == "minishlab/potion-multilingual-128M"
    assert provider.record_model == "minishlab/potion-multilingual-128M"
    provider.embed(["hello"])
    provider.embed(["world"], model="en-small")
    assert [name for name, _ in fake_fastembed.loads] == [
        "minishlab/potion-multilingual-128M",
        "BAAI/bge-small-en-v1.5",
    ]
