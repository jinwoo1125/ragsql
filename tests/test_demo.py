"""`ragsql demo` (#81): the shipped corpus, provider choice and the guided steps."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from ragsql.cli import main
from ragsql.demo import COLLECTION, DOCS_DIR, SEMANTIC_QUERIES
from ragsql.providers import DEFAULT_LOCAL_MODEL


def _demo(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main(["demo", *args], out=out, err=err)
    return rc, out.getvalue(), err.getvalue()


def test_the_corpus_ships_inside_the_package() -> None:
    files = sorted(p.relative_to(DOCS_DIR).as_posix() for p in DOCS_DIR.glob("*/*.md"))
    assert len(files) >= 16
    assert {f.split("/")[0] for f in files} == {"hr", "engineering", "security", "finance"}
    assert {expected for _, expected in SEMANTIC_QUERIES} <= set(files)


def test_demo_runs_on_the_mock_without_the_extra(
    no_fastembed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the corpus is found from any working directory
    rc, out, err = _demo()
    assert rc == 0, err
    assert "embeddings: mock" in out and 'pip install "ragsql[local]"' in out
    for step in ("1) Ingest", "2) Keyword search", "3) Hybrid search", "4) ASK"):
        assert step in out
    assert "EXPLAIN ANALYZE" in out and "MISS" in out  # a fresh plan, not a cache hit
    assert "Citations:" in out and "Done in" in out


def test_demo_uses_local_embeddings_when_installed(
    fake_fastembed: Any,
) -> None:
    rc, out, err = _demo()
    assert rc == 0, err
    assert f"embeddings: local {DEFAULT_LOCAL_MODEL}" in out
    assert "pip install" not in out
    assert "--provider local --db" in out
    assert {name for name, _, _ in fake_fastembed.calls} == {DEFAULT_LOCAL_MODEL}


def test_an_explicit_provider_wins_over_local(fake_fastembed: Any) -> None:
    rc, out, _ = _demo("--provider", "mock")
    assert rc == 0 and "embeddings: mock" in out
    assert fake_fastembed.calls == []


def _chunks(db: str) -> int:
    out = io.StringIO()
    assert main(["--db", db, "-c", "SHOW COLLECTIONS;"], out=out) == 0
    row = next(line for line in out.getvalue().splitlines() if COLLECTION in line)
    return int(row.split("|")[2])


def test_demo_reruns_on_the_same_database(no_fastembed: None, tmp_path: Path) -> None:
    db = str(tmp_path / "demo.duckdb")
    assert _demo("--db", db)[0] == 0
    first = _chunks(db)
    assert first >= len(list(DOCS_DIR.glob("*/*.md")))
    assert _demo("--db", db)[0] == 0
    assert _chunks(db) == first  # rebuilt, not duplicated


def test_demo_takes_no_script(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["demo", "-c", "SHOW COLLECTIONS;"])
    assert exc.value.code == 2
    assert "demo takes no" in capsys.readouterr().err
