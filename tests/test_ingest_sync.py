"""INGEST ... SYNC (#40): prune documents under the pattern whose files were deleted."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import duckdb
import pytest

from ragsql import Engine, ExplainResult, IngestResult, QueryResult, parse
from ragsql.backends import DuckDBBackend
from ragsql.chunker import doc_id_for, is_in_root_document
from ragsql.cli import format_result
from ragsql.parser import ParseError


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _sources(engine: Engine) -> list[str]:
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    return [source for _, source in backend.list_documents("kb")]


def _postings_docs(engine: Engine) -> set[str]:
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    postings = backend._conn.execute('SELECT DISTINCT doc_id FROM "bm25_kb"').fetchall()
    chunks = backend._conn.execute('SELECT DISTINCT doc_id FROM "col_kb"').fetchall()
    assert set(postings) == set(chunks)  # no orphan postings
    return {r[0] for r in postings}


def _ingest(engine: Engine, sql: str) -> IngestResult:
    result = engine.execute(sql)
    assert isinstance(result, IngestResult)
    return result


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    _write(
        tmp_path,
        {
            "docs/leave.md": "연차 이월은 최대 5일까지 가능합니다.",
            "docs/remote.md": "재택근무는 주 2회까지 신청할 수 있습니다.",
            "docs/sub/expense.md": "식대와 교통비 경비 청구 규정입니다.",
            "docs/notes.txt": "회의록 메모입니다.",
            "hr/policy.md": "인사 규정 문서입니다.",
            "eng/guide.md": "개발 가이드 문서입니다.",
        },
    )
    return tmp_path


# --- grammar ---------------------------------------------------------------------------------


def test_sync_parses_last_and_case_insensitively() -> None:
    assert parse("INGEST FROM 'a/*.md' INTO kb SYNC").sync is True  # type: ignore[union-attr]
    assert parse("ingest from 'a' into kb sync;").sync is True  # type: ignore[union-attr]
    stmt = parse("INGEST FROM 'a' INTO kb CHUNK BY (size = 10) WITH METADATA (k = 1) SYNC")
    assert stmt.sync is True  # type: ignore[union-attr]
    assert parse("INGEST FROM 'a' INTO kb").sync is False  # type: ignore[union-attr]
    # `sync` stays usable as a collection, column or metadata key name.
    assert parse("INGEST FROM 'a' INTO sync SYNC").collection == "sync"  # type: ignore[union-attr]
    parse("SELECT sync FROM sync WHERE sync = 1")
    parse("INGEST FROM 'a' INTO kb WITH METADATA (sync = TRUE)")
    with pytest.raises(ParseError):
        parse("INGEST FROM 'a' INTO kb SYNC CHUNK BY (size = 10)")


# --- pruning ---------------------------------------------------------------------------------


def test_sync_prunes_only_deleted_files_under_the_pattern(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/**/*.md' INTO kb")
    _ingest(engine, "INGEST FROM 'hr/*.md' INTO kb")
    _ingest(engine, "INGEST FROM 'docs/*.txt' INTO kb")
    (tree / "docs/leave.md").unlink()
    (tree / "docs/sub/expense.md").unlink()
    (tree / "hr/policy.md").unlink()  # another pattern: must survive
    (tree / "docs/notes.txt").unlink()  # same directory, not matched by *.md: must survive

    result = _ingest(engine, "INGEST FROM 'docs/**/*.md' INTO kb SYNC")
    assert result.documents_pruned == 2
    assert result.files_loaded == 1
    assert _sources(engine) == ["docs/notes.txt", "docs/remote.md", "hr/policy.md"]
    assert _postings_docs(engine) == {
        doc_id_for(s) for s in ("docs/notes.txt", "docs/remote.md", "hr/policy.md")
    }
    res = engine.execute("SELECT source FROM kb WHERE content KEYWORD MATCH '연차 경비'")
    assert isinstance(res, QueryResult)
    assert all(r["source"] not in ("docs/leave.md", "docs/sub/expense.md") for r in res.rows)
    engine.close()


def test_without_sync_deleted_files_stay(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    assert _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb").documents_pruned == 0
    assert "docs/leave.md" in _sources(engine)
    engine.close()


@pytest.mark.parametrize(
    "pattern",
    ["docs/*.md", "./docs/*.md", "docs//*.md", "docs/sub/../*.md", "d?cs/[lr]*.md", "ABS"],
)
def test_pattern_spellings_prune_the_same(tree: Path, pattern: str) -> None:
    if pattern == "ABS":
        pattern = (tree / "docs" / "*.md").as_posix()
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    assert _ingest(engine, f"INGEST FROM '{pattern}' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == ["docs/remote.md"]
    engine.close()


def test_trailing_double_star_and_hidden_files(tree: Path) -> None:
    _write(tree, {"docs/.draft.md": "숨김 초안", "docs/.cache/x.md": "숨김 폴더"})
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/.draft.md' INTO kb")
    _ingest(engine, "INGEST FROM 'docs/.cache/x.md' INTO kb")
    _ingest(engine, "INGEST FROM 'docs/**' INTO kb")
    for name in ("docs/.draft.md", "docs/.cache/x.md", "docs/sub/expense.md"):
        (tree / name).unlink()
    # glob's `**` skips hidden names, so SYNC must not prune them either.
    assert _ingest(engine, "INGEST FROM 'docs/**' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == [
        "docs/.cache/x.md",
        "docs/.draft.md",
        "docs/leave.md",
        "docs/notes.txt",
        "docs/remote.md",
    ]
    engine.close()


def test_emptied_and_deleted_files_together(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    (tree / "docs/remote.md").write_text("", encoding="utf-8")
    _write(tree, {"docs/new.md": "새 문서 연차"})
    result = _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC")
    assert (result.files_loaded, result.documents_pruned) == (2, 1)
    assert _sources(engine) == ["docs/new.md"]
    assert _postings_docs(engine) == {doc_id_for("docs/new.md")}
    engine.close()


def test_sync_into_a_new_collection_prunes_nothing(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    assert _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC").documents_pruned == 0
    assert _sources(engine) == ["docs/leave.md", "docs/remote.md"]
    engine.close()


def test_no_matching_files_is_still_an_error_and_prunes_nothing(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'hr/*.md' INTO kb")
    (tree / "hr/policy.md").unlink()
    with pytest.raises(FileNotFoundError, match="No files matched"):
        engine.execute("INGEST FROM 'hr/*.md' INTO kb SYNC")
    with pytest.raises(FileNotFoundError, match="No files matched"):
        engine.execute("EXPLAIN INGEST FROM 'hr/*.md' INTO kb SYNC")
    assert _sources(engine) == ["hr/policy.md"]
    engine.close()


def test_sync_is_atomic_with_the_upsert(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    with pytest.raises(ValueError):  # a different embedding model is rejected on upsert
        engine.execute("INGEST FROM 'docs/*.md' INTO kb EMBED USING 'other-model' SYNC")
    assert _sources(engine) == ["docs/leave.md", "docs/remote.md"]
    engine.close()


# --- documents from outside the root ---------------------------------------------------------


def test_outside_root_documents_are_never_pruned(tmp_path: Path) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    _write(root, {"readme.md": "루트 안 문서", "keep.md": "남는 문서"})
    _write(outside, {"readme.md": "루트 밖 문서"})
    engine = Engine(base_dir=root, allow_outside_root=True)
    _ingest(engine, f"INGEST FROM '{(outside / 'readme.md').as_posix()}' INTO kb")
    _ingest(engine, "INGEST FROM '*.md' INTO kb")
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    docs = backend.list_documents("kb")
    assert sorted(s for _, s in docs) == ["keep.md", "readme.md", "readme.md"]
    assert sorted(is_in_root_document(d, s) for d, s in docs) == [False, True, True]

    (outside / "readme.md").unlink()
    (root / "readme.md").unlink()
    # '*.md' matches the stored name `readme.md` of the outside file too, but only the
    # in-root readme.md is pruned.
    assert _ingest(engine, "INGEST FROM '*.md' INTO kb SYNC").documents_pruned == 1
    assert sorted(s for _, s in backend.list_documents("kb")) == ["keep.md", "readme.md"]
    assert not any(
        is_in_root_document(d, s) for d, s in backend.list_documents("kb") if s == "readme.md"
    )

    # A pattern pointing outside the root prunes nothing (no stored source is under it).
    _write(outside, {"other.md": "다른 문서"})
    pattern = (outside / "*.md").as_posix()
    assert _ingest(engine, f"INGEST FROM '{pattern}' INTO kb SYNC").documents_pruned == 0
    engine.close()


# --- EXPLAIN, cache, CLI ---------------------------------------------------------------------


def test_explain_previews_and_analyze_prunes(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/**/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    (tree / "docs/sub/expense.md").unlink()

    plan = engine.execute("EXPLAIN INGEST FROM 'docs/**/*.md' INTO kb SYNC")
    assert isinstance(plan, ExplainResult)
    assert [s.name for s in plan.steps] == ["LoadAndChunk", "Prune", "EmbedChunks", "UpsertChunks"]
    prune = plan.steps[1]
    assert prune.output_count == 2
    assert prune.detail == (
        "collection=kb, pattern='docs/**/*.md', documents=2: docs/leave.md, docs/sub/expense.md"
    )
    assert len(_sources(engine)) == 3  # EXPLAIN changed nothing

    plain = engine.execute("EXPLAIN INGEST FROM 'docs/**/*.md' INTO kb")
    assert isinstance(plain, ExplainResult)
    assert "Prune" not in [s.name for s in plain.steps]

    analyzed = engine.execute("EXPLAIN ANALYZE INGEST FROM 'docs/**/*.md' INTO kb SYNC")
    assert isinstance(analyzed, ExplainResult)
    assert [s.name for s in analyzed.steps] == [
        "LoadAndChunk",
        "Prune",
        "EmbedChunks",
        "UpsertChunks",
    ]
    assert analyzed.steps[1].output_count == 2
    assert isinstance(analyzed.result, IngestResult)
    assert analyzed.result.documents_pruned == 2
    assert _sources(engine) == ["docs/remote.md"]
    engine.close()


def test_prune_detail_lists_at_most_ten_sources(tmp_path: Path) -> None:
    _write(tmp_path, {f"d/{i:02d}.md": f"문서 {i}" for i in range(13)})
    engine = Engine(base_dir=tmp_path)
    _ingest(engine, "INGEST FROM 'd/*.md' INTO kb")
    for i in range(12):
        (tmp_path / f"d/{i:02d}.md").unlink()
    plan = engine.execute("EXPLAIN INGEST FROM 'd/*.md' INTO kb SYNC")
    assert isinstance(plan, ExplainResult)
    detail = plan.steps[1].detail
    assert detail.endswith("d/09.md, ... (+2 more)")
    assert "documents=12" in detail
    engine.close()


def test_sync_invalidates_the_cache(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    sql = "SELECT source FROM kb WHERE content SIMILAR TO '연차 이월' LIMIT 5"
    first = engine.execute(sql)
    assert isinstance(first, QueryResult)
    assert "docs/leave.md" in [r["source"] for r in first.rows]
    (tree / "docs/leave.md").unlink()
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC")
    again = engine.execute(sql)
    assert isinstance(again, QueryResult)
    assert again.cache_hit is False
    assert "docs/leave.md" not in [r["source"] for r in again.rows]
    engine.close()


def test_cli_reports_pruned_documents() -> None:
    result = IngestResult("kb", files_loaded=2, chunks_inserted=3, embed_model="m")
    assert "Pruned" not in format_result(result)
    pruned = IngestResult(
        "kb", files_loaded=2, chunks_inserted=3, embed_model="m", documents_pruned=4
    )
    assert format_result(pruned).endswith(
        " Pruned 4 document(s) whose files were deleted or are now ignored."
    )


# --- review round 1 (Neon): patterns glob resolves differently, backends, rollback ----------


def test_wildcard_then_dotdot_never_prunes_a_live_file(tmp_path: Path) -> None:
    # glob expands `docs/**` to existing directories, then `..` climbs out: it finds
    # root.md, not docs/keep.md. SYNC must not treat docs/keep.md as deleted.
    _write(tmp_path, {"docs/keep.md": "살아 있는 문서", "root.md": "루트 문서"})
    engine = Engine(base_dir=tmp_path)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    for pattern in ("docs/**/../*.md", "docs/*/../*.md"):
        if "/*/" in pattern:
            _write(tmp_path, {"docs/sub/x.md": "하위"})
        assert _ingest(engine, f"INGEST FROM '{pattern}' INTO kb SYNC").documents_pruned == 0
        assert "docs/keep.md" in _sources(engine)
    engine.close()


def test_pattern_reentering_the_root_prunes(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    result = _ingest(engine, f"INGEST FROM '../{tree.name}/docs/*.md' INTO kb SYNC")
    assert result.documents_pruned == 1
    assert _sources(engine) == ["docs/remote.md"]
    engine.close()


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")


def test_symlinked_directory_prunes_its_deleted_files(tmp_path: Path) -> None:
    _write(tmp_path, {"real/a.md": "에이 문서", "real/b.md": "비 문서"})
    _symlink(tmp_path / "link", tmp_path / "real")
    engine = Engine(base_dir=tmp_path)
    _ingest(engine, "INGEST FROM 'link/*.md' INTO kb")
    assert _sources(engine) == ["real/a.md", "real/b.md"]  # sources are resolved paths
    (tmp_path / "real/b.md").unlink()
    assert _ingest(engine, "INGEST FROM 'link/*.md' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == ["real/a.md"]
    engine.close()


def test_symlinked_root_with_an_absolute_pattern(tmp_path: Path) -> None:
    real = tmp_path / "real"
    _write(real, {"docs/a.md": "에이", "docs/b.md": "비"})
    _symlink(tmp_path / "alias", real)
    engine = Engine(base_dir=tmp_path / "alias", allow_outside_root=True)
    pattern = (tmp_path / "alias" / "docs" / "*.md").as_posix()
    _ingest(engine, f"INGEST FROM '{pattern}' INTO kb")
    assert _sources(engine) == ["docs/a.md", "docs/b.md"]
    (real / "docs/b.md").unlink()
    assert _ingest(engine, f"INGEST FROM '{pattern}' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == ["docs/a.md"]
    engine.close()


class _NoListBackend:
    """A StorageBackend written before list_documents existed."""

    def __init__(self) -> None:
        self._inner = DuckDBBackend()

    def __getattr__(self, name: str) -> Any:
        if name == "list_documents":
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_backend_without_list_documents(tree: Path) -> None:
    engine = Engine(base_dir=tree, backend=_NoListBackend())  # type: ignore[arg-type]
    assert _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb").files_loaded == 2  # still works
    for sql in (
        "INGEST FROM 'docs/*.md' INTO kb SYNC",
        "EXPLAIN INGEST FROM 'docs/*.md' INTO kb SYNC",
    ):
        with pytest.raises(NotImplementedError, match="does not support INGEST ... SYNC"):
            engine.execute(sql)
    assert isinstance(NotImplementedError(), RuntimeError)  # caught by the CLI and MCP


def test_sync_when_every_remaining_file_is_empty(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()
    (tree / "docs/remote.md").write_text("  \n", encoding="utf-8")
    result = _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC")
    assert (result.files_loaded, result.chunks_inserted, result.documents_pruned) == (1, 0, 1)
    assert _sources(engine) == []
    engine.close()


def test_sync_on_a_legacy_unindexed_collection(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    backend._conn.execute('UPDATE "_ragsql_collections" SET bm25_version = NULL')
    (tree / "docs/leave.md").unlink()
    assert _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == ["docs/remote.md"]
    assert _postings_docs(engine) == {doc_id_for("docs/remote.md")}
    engine.close()


class _FailingInsertConn:
    """Fails the chunk INSERT, which runs after the upsert's DELETE of pruned documents."""

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def executemany(self, *args: Any, **kwargs: Any) -> Any:
        raise duckdb.Error("insert failed")


def test_prune_rolls_back_when_the_upsert_fails_after_deleting(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    backend = engine.backend
    assert isinstance(backend, DuckDBBackend)
    (tree / "docs/leave.md").unlink()
    real = backend._conn
    backend._conn = _FailingInsertConn(real)  # type: ignore[assignment]
    with pytest.raises(duckdb.Error, match="insert failed"):
        engine.execute("INGEST FROM 'docs/*.md' INTO kb SYNC")
    backend._conn = real
    assert _sources(engine) == ["docs/leave.md", "docs/remote.md"]
    assert _postings_docs(engine) == {doc_id_for("docs/leave.md"), doc_id_for("docs/remote.md")}
    engine.close()


def test_explain_sync_keeps_the_cache(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    sql = "SELECT source FROM kb WHERE content SIMILAR TO '연차 이월' LIMIT 5"
    engine.execute(sql)
    (tree / "docs/leave.md").unlink()
    engine.execute("EXPLAIN INGEST FROM 'docs/*.md' INTO kb SYNC")
    again = engine.execute(sql)
    assert isinstance(again, QueryResult)
    assert again.cache_hit is True
    engine.close()


def test_ingest_result_positional_construction_is_unchanged() -> None:
    result = IngestResult("kb", 2, 3, "m")
    assert (result.files_loaded, result.chunks_inserted, result.documents_pruned) == (2, 3, 0)


# --- review round 2 (Neon): unreadable directories, case-only renames -----------------------


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)
@pytest.mark.parametrize("mode", [0o000, 0o111])
def test_unreadable_directory_never_prunes_its_files(tree: Path, mode: int) -> None:
    # glob silently skips a directory it cannot list, so its files look deleted. SYNC must
    # check the disk before pruning: they still exist.
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/**/*.md' INTO kb")
    (tree / "docs/leave.md").unlink()  # really deleted: still pruned
    os.chmod(tree / "docs/sub", mode)
    try:
        result = _ingest(engine, "INGEST FROM 'docs/**/*.md' INTO kb SYNC")
        preview = engine.execute("EXPLAIN INGEST FROM 'docs/**/*.md' INTO kb SYNC")
    finally:
        os.chmod(tree / "docs/sub", 0o755)
    assert result.documents_pruned == 1
    assert _sources(engine) == ["docs/remote.md", "docs/sub/expense.md"]
    assert isinstance(preview, ExplainResult)
    assert preview.steps[1].output_count == 0
    engine.close()


def test_case_only_rename_replaces_the_old_document(tree: Path) -> None:
    engine = Engine(base_dir=tree)
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tree / "docs/leave.md").rename(tree / "docs/Leave.md")
    assert _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb SYNC").documents_pruned == 1
    assert _sources(engine) == ["docs/Leave.md", "docs/remote.md"]
    engine.close()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows collapses `..` before following a symlink"
)
def test_symlink_then_dotdot_and_symlink_loops(tmp_path: Path) -> None:
    _write(tmp_path, {"real/sub/a.md": "에이", "real/b.md": "비", "docs/c.md": "씨"})
    _symlink(tmp_path / "docs" / "link", tmp_path / "real" / "sub")
    engine = Engine(base_dir=tmp_path)
    # docs/link/.. is real/ on disk (glob and the OS follow the link first), not docs/.
    _ingest(engine, "INGEST FROM 'docs/link/../*.md' INTO kb")
    assert _sources(engine) == ["real/b.md"]
    _ingest(engine, "INGEST FROM 'docs/*.md' INTO kb")
    (tmp_path / "real/b.md").unlink()
    _write(tmp_path, {"real/new.md": "새 문서"})
    result = _ingest(engine, "INGEST FROM 'docs/link/../*.md' INTO kb SYNC")
    assert result.documents_pruned == 1
    assert _sources(engine) == ["docs/c.md", "real/new.md"]
    # A self-referencing link in the literal prefix matches nothing and prunes nothing.
    try:
        (tmp_path / "loop").symlink_to(tmp_path / "loop")
    except OSError:
        pytest.skip("symlinks are not available")
    with pytest.raises(FileNotFoundError):
        engine.execute("INGEST FROM 'loop/*.md' INTO kb SYNC")
    engine.close()


def test_hidden_directory_named_after_double_star(tmp_path: Path) -> None:
    _write(tmp_path, {"docs/a/.hidden/x.md": "엑스", "docs/a/.hidden/y.md": "와이"})
    engine = Engine(base_dir=tmp_path)
    _ingest(engine, "INGEST FROM 'docs/**/.hidden/*.md' INTO kb")
    assert _sources(engine) == ["docs/a/.hidden/x.md", "docs/a/.hidden/y.md"]
    (tmp_path / "docs/a/.hidden/y.md").unlink()
    assert _ingest(engine, "INGEST FROM 'docs/**/.hidden/*.md' INTO kb SYNC").documents_pruned == 1
    engine.close()
