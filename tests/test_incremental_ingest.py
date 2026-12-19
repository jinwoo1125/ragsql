"""INGEST re-embeds only chunks whose text changed (#79)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from ragsql import Engine, ExplainResult, IngestResult
from ragsql.backends import DuckDBBackend
from ragsql.providers import MockEmbeddingProvider


class CountingEmbedder:
    """Mock embeddings, counting every text sent to the model."""

    def __init__(self, dim: int = 64, sign: float = 1.0) -> None:
        self.inner = MockEmbeddingProvider(dim=dim)
        self.sign = sign
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        self.texts.extend(texts)
        return [tuple(self.sign * x for x in v) for v in self.inner.embed(texts, model=model)]


def _write(root: Path, n: int) -> None:
    for i in range(n):
        body = " ".join(f"문서{i} 문장{j} 연차 재택 보안 예산 {i * j}" for j in range(12))
        (root / f"doc{i:02d}.md").write_text(body, encoding="utf-8")


def _ingest(engine: Engine, pattern: str = "*.md") -> IngestResult:
    result = engine.execute(f"INGEST FROM '{pattern}' INTO kb CHUNK BY (size = 120, overlap = 20)")
    assert isinstance(result, IngestResult)
    return result


def _rows(backend: DuckDBBackend) -> list[tuple[object, ...]]:
    return backend._conn.execute(
        "SELECT chunk_id, doc_id, source, content, embedding, chunk_index FROM col_kb "
        "ORDER BY chunk_id"
    ).fetchall()


def _engine(root: Path, embedder: CountingEmbedder, backend: DuckDBBackend | None = None):
    backend = backend or DuckDBBackend()
    return Engine(backend=backend, embedder=embedder, base_dir=root), backend


def test_an_unchanged_reingest_embeds_one_probe_only(tmp_path: Path) -> None:
    _write(tmp_path, 6)
    embedder = CountingEmbedder()
    engine, backend = _engine(tmp_path, embedder)
    first = _ingest(engine)
    before = _rows(backend)
    embedder.texts.clear()
    again = _ingest(engine)
    assert len(embedder.texts) == 1  # the probe that checks the embedder still agrees
    assert again.chunks_reused == again.chunks_inserted == first.chunks_inserted
    assert first.chunks_reused == 0
    assert _rows(backend) == before


def test_only_changed_chunks_are_embedded_and_the_result_equals_a_full_ingest(
    tmp_path: Path,
) -> None:
    _write(tmp_path, 6)
    embedder = CountingEmbedder()
    engine, backend = _engine(tmp_path, embedder)
    total = _ingest(engine).chunks_inserted
    # Edit one file at the end (its tail chunks change) and one at the start (boundaries shift).
    tail = tmp_path / "doc01.md"
    tail.write_text(tail.read_text(encoding="utf-8") + " 마지막 문단 추가", encoding="utf-8")
    head = tmp_path / "doc04.md"
    head.write_text("머리말 " + head.read_text(encoding="utf-8"), encoding="utf-8")
    embedder.texts.clear()
    result = _ingest(engine)
    changed = set(embedder.texts)
    assert 0 < len(changed) < total
    assert result.chunks_reused == result.chunks_inserted - (len(changed) - 1)

    fresh_backend = DuckDBBackend()
    _ingest(Engine(backend=fresh_backend, embedder=CountingEmbedder(), base_dir=tmp_path))
    assert _rows(backend) == _rows(fresh_backend)


def test_a_renamed_file_reuses_its_embeddings(tmp_path: Path) -> None:
    _write(tmp_path, 3)
    embedder = CountingEmbedder()
    engine, _ = _engine(tmp_path, embedder)
    _ingest(engine)
    (tmp_path / "doc02.md").rename(tmp_path / "renamed.md")
    embedder.texts.clear()
    result = engine.execute("INGEST FROM '*.md' INTO kb CHUNK BY (size = 120, overlap = 20) SYNC")
    assert isinstance(result, IngestResult)
    assert result.documents_pruned == 1
    assert len(embedder.texts) == 1 and result.chunks_reused == result.chunks_inserted


def test_a_different_embedder_behind_the_same_model_name_re_embeds_everything(
    tmp_path: Path,
) -> None:
    _write(tmp_path, 3)
    backend = DuckDBBackend()
    _ingest(Engine(backend=backend, embedder=CountingEmbedder(), base_dir=tmp_path))
    flipped = CountingEmbedder(sign=-1.0)  # same dimension and model name, other vectors
    result = _ingest(Engine(backend=backend, embedder=flipped, base_dir=tmp_path))
    assert result.chunks_reused == 0
    reference = MockEmbeddingProvider(dim=64)
    for _, _, _, content, vec, _ in _rows(backend):
        assert list(vec) == pytest.approx([-x for x in reference.embed([content])[0]])


def test_explicit_model_switch_still_fails_and_reuses_nothing(tmp_path: Path) -> None:
    _write(tmp_path, 2)
    embedder = CountingEmbedder()
    engine, _ = _engine(tmp_path, embedder)
    engine.execute("INGEST FROM '*.md' INTO kb CHUNK BY (size = 120, overlap = 20) EMBED USING 'a'")
    embedder.texts.clear()
    with pytest.raises(ValueError, match="DROP the collection"):
        engine.execute(
            "INGEST FROM '*.md' INTO kb CHUNK BY (size = 120, overlap = 20) EMBED USING 'b'"
        )


def test_explain_analyze_reports_embedded_and_reused(tmp_path: Path) -> None:
    _write(tmp_path, 2)
    engine, _ = _engine(tmp_path, CountingEmbedder())
    total = _ingest(engine).chunks_inserted
    explained = engine.execute(
        "EXPLAIN ANALYZE INGEST FROM '*.md' INTO kb CHUNK BY (size = 120, overlap = 20)"
    )
    assert isinstance(explained, ExplainResult)
    step = next(s for s in explained.steps if s.name == "EmbedChunks")
    assert f"embedded=1, reused={total}" in step.detail


def test_duplicate_texts_in_one_batch_are_embedded_once(tmp_path: Path) -> None:
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text("같은 내용의 문서입니다.", encoding="utf-8")
    embedder = CountingEmbedder()
    engine, _ = _engine(tmp_path, embedder)
    result = _ingest(engine)
    assert result.chunks_inserted == 2 and embedder.texts == ["같은 내용의 문서입니다."]


def test_a_backend_without_the_lookup_embeds_everything(tmp_path: Path) -> None:
    class PlainBackend(DuckDBBackend):
        stored_embeddings = None  # type: ignore[assignment]

    _write(tmp_path, 2)
    embedder = CountingEmbedder()
    engine, _ = _engine(tmp_path, embedder, PlainBackend())
    total = _ingest(engine).chunks_inserted
    embedder.texts.clear()
    assert _ingest(engine).chunks_reused == 0
    assert len(embedder.texts) == total


def test_the_probe_runs_once_per_engine_and_collection(tmp_path: Path) -> None:
    _write(tmp_path, 3)
    embedder = CountingEmbedder()
    engine, _ = _engine(tmp_path, embedder)
    _ingest(engine)
    embedder.texts.clear()
    _ingest(engine)
    assert len(embedder.texts) == 1  # the probe
    embedder.texts.clear()
    _ingest(engine)
    assert embedder.texts == []  # already verified for this engine
    engine.execute("DROP COLLECTION kb")
    _ingest(engine)
    embedder.texts.clear()
    _ingest(engine)
    assert len(embedder.texts) == 1  # a dropped collection is verified again
