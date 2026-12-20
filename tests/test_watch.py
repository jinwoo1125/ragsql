"""Folder watcher behind `ragsql mcp --watch` (#82), driven tick by tick."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from ragsql import Engine
from ragsql.backends import DuckDBBackend
from ragsql.watch import FolderWatcher


def _sources(engine: Engine) -> list[str]:
    return sorted(s for _, s in engine.backend.list_documents("files"))  # type: ignore[attr-defined]


def _watcher(root: Path) -> tuple[FolderWatcher, Engine, io.StringIO]:
    engine = Engine(backend=DuckDBBackend(), base_dir=root)
    log = io.StringIO()
    return FolderWatcher(engine, root, "files", interval=0.05, log=log), engine, log


def _touch(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    # Some file systems keep a coarse mtime: make every write visible to the snapshot.
    stamp = time.time_ns() + 1_000_000_000 * (len(text) % 7 + 1)
    os.utime(path, ns=(stamp, stamp))


def _settle(watcher: FolderWatcher) -> None:
    """Two ticks: the first sees the change, the second applies it once it is stable."""
    watcher.tick()
    watcher.tick()


def test_first_sync_indexes_and_skips_ignored_and_unsupported(tmp_path: Path) -> None:
    _touch(tmp_path / "notes/a.md", "연차 이월은 최대 5일까지 가능합니다.")
    _touch(tmp_path / "src/app.py", "def main():\n    return 1\n")
    _touch(tmp_path / "node_modules/x/readme.md", "ignored")
    _touch(tmp_path / ".gitignore", "drafts/\n")
    _touch(tmp_path / "drafts/wip.md", "ignored")
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\x00\xff")
    watcher, engine, _ = _watcher(tmp_path)
    assert watcher.tick() is True
    assert _sources(engine) == ["notes/a.md", "src/app.py"]


def test_edits_creates_and_deletes_are_mirrored(tmp_path: Path) -> None:
    _touch(tmp_path / "a.md", "첫 번째 문서")
    _touch(tmp_path / "b.md", "두 번째 문서")
    watcher, engine, _ = _watcher(tmp_path)
    watcher.tick()
    _touch(tmp_path / "a.md", "고친 첫 번째 문서: 재택근무 규정")
    _touch(tmp_path / "c.md", "새 문서")
    (tmp_path / "b.md").unlink()
    _settle(watcher)
    assert _sources(engine) == ["a.md", "c.md"]
    hits = engine.execute("SELECT source FROM files WHERE content KEYWORD MATCH '재택근무' LIMIT 1")
    assert [r["source"] for r in hits.rows] == ["a.md"]  # type: ignore[union-attr]


def test_a_rename_moves_the_document(tmp_path: Path) -> None:
    _touch(tmp_path / "old.md", "이름이 바뀔 문서")
    watcher, engine, _ = _watcher(tmp_path)
    watcher.tick()
    (tmp_path / "old.md").rename(tmp_path / "new.md")
    _settle(watcher)
    assert _sources(engine) == ["new.md"]


def test_a_burst_of_saves_is_applied_once_it_settles(tmp_path: Path) -> None:
    _touch(tmp_path / "a.md", "v1")
    watcher, engine, _ = _watcher(tmp_path)
    watcher.tick()
    _touch(tmp_path / "a.md", "v2 내용")
    assert watcher.tick() is False  # changed: wait one tick
    _touch(tmp_path / "a.md", "v3 최종 내용")
    assert watcher.tick() is False  # still changing
    assert watcher.tick() is True  # stable now
    rows = engine.execute("SELECT content FROM files LIMIT 5").rows  # type: ignore[union-attr]
    assert [r["content"] for r in rows] == ["v3 최종 내용"]


def test_a_bad_file_is_reported_once_and_does_not_stop_the_rest(tmp_path: Path) -> None:
    _touch(tmp_path / "good.md", "정상 문서")
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe not utf-8 \xc3")
    watcher, engine, log = _watcher(tmp_path)
    watcher.tick()
    assert _sources(engine) == ["good.md"]
    assert log.getvalue().count("skipped bad.md") == 1
    _touch(tmp_path / "other.md", "다른 문서")
    _settle(watcher)
    assert log.getvalue().count("skipped bad.md") == 1  # not retried while unchanged
    _touch(tmp_path / "bad.md", "이제 정상")
    _settle(watcher)
    assert _sources(engine) == ["bad.md", "good.md", "other.md"]


def test_restart_prunes_files_deleted_while_stopped(tmp_path: Path) -> None:
    _touch(tmp_path / "a.md", "남는 문서")
    _touch(tmp_path / "b.md", "지워질 문서")
    backend = DuckDBBackend()
    first = FolderWatcher(Engine(backend=backend, base_dir=tmp_path), tmp_path, "files")
    first.tick()
    (tmp_path / "b.md").unlink()
    engine = Engine(backend=backend, base_dir=tmp_path)
    FolderWatcher(engine, tmp_path, "files").tick()
    assert _sources(engine) == ["a.md"]


def test_an_empty_folder_is_fine(tmp_path: Path) -> None:
    watcher, engine, _ = _watcher(tmp_path)
    assert watcher.tick() is True
    _touch(tmp_path / "late.md", "나중에 생긴 문서")
    _settle(watcher)
    assert _sources(engine) == ["late.md"]


def test_names_with_glob_and_quote_characters(tmp_path: Path) -> None:
    # Windows forbids '*' in file names; '[ ]' and "'" still exercise both kinds of escaping.
    name = "it's [draft] v1.md" if sys.platform == "win32" else "it's [draft] *.md"
    _touch(tmp_path / name, "특수 문자 이름")
    watcher, engine, _ = _watcher(tmp_path)
    watcher.tick()
    assert _sources(engine) == [name]
    (tmp_path / name).unlink()
    _settle(watcher)
    assert _sources(engine) == []


def test_the_background_thread_picks_up_a_change(tmp_path: Path) -> None:
    lock = threading.Lock()  # shared with readers, as the MCP server does
    engine = Engine(backend=DuckDBBackend(), base_dir=tmp_path)
    watcher = FolderWatcher(engine, tmp_path, "files", lock=lock, interval=0.05)
    watcher.start()
    try:
        _touch(tmp_path / "live.md", "실시간 문서")
        deadline = time.monotonic() + 10
        found: list[str] = []
        while time.monotonic() < deadline and not found:
            with lock:
                found = _sources(engine)
            time.sleep(0.05)
    finally:
        watcher.stop()
    assert found == ["live.md"]


def test_interval_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="interval"):
        FolderWatcher(Engine(), tmp_path, "files", interval=0)


@pytest.mark.parametrize("name", ["bad-name", "files\n"])
def test_collection_name_is_validated(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="Invalid collection name"):
        FolderWatcher(Engine(), tmp_path, name)


def test_stop_during_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    watcher, engine, _ = _watcher(tmp_path)
    for name in ("a.md", "b.md"):
        _touch(tmp_path / name, "watched")
    execute = watcher._execute

    def stop_after_first(sql: str) -> None:
        execute(sql)
        watcher.stop()

    monkeypatch.setattr(watcher, "_execute", stop_after_first)
    watcher.tick()
    assert _sources(engine) == ["a.md"]
    assert watcher._applied is None


def test_initial_sync_keeps_manually_ingested_yaml(tmp_path: Path) -> None:
    watcher, engine, _ = _watcher(tmp_path)
    _touch(tmp_path / "manual.yaml", "key: value")
    engine.execute("INGEST FROM 'manual.yaml' INTO files")
    watcher.tick()
    assert _sources(engine) == ["manual.yaml"]


@pytest.mark.parametrize("error", [RuntimeError, OSError, ValueError])
def test_retry_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type) -> None:
    watcher, engine, _ = _watcher(tmp_path)
    _touch(tmp_path / "a.md", "watched")
    execute = watcher._execute
    attempts = 0

    def fail_once(sql: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error("ingest failed")
        execute(sql)

    monkeypatch.setattr(watcher, "_execute", fail_once)
    watcher.tick()
    watcher.tick()
    assert attempts == (1 if error is ValueError else 2)
    assert _sources(engine) == ([] if error is ValueError else ["a.md"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX filename")
@pytest.mark.parametrize("name", [r"a\'b.md", r"a\\b.md"])
def test_backslash_in_filename(tmp_path: Path, name: str) -> None:
    watcher, engine, _ = _watcher(tmp_path)
    _touch(tmp_path / name, "watched")
    watcher.tick()
    assert _sources(engine) == [name]
    (tmp_path / name).unlink()
    _settle(watcher)
    assert _sources(engine) == []
