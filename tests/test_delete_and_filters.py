"""IS [NOT] NULL, [NOT] LIKE and NOT filters (SQL == Python), and DELETE FROM (#41)."""

from __future__ import annotations

import asyncio
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import duckdb
import pytest

from ragsql import (
    DeleteResult,
    Engine,
    ExplainResult,
    QueryResult,
    build_plan,
    parse,
)
from ragsql.ast import LikePredicate, NotExpr, NullPredicate
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.backends import duckdb as duckdb_backend
from ragsql.cli import format_result, main
from ragsql.parser import ParseError
from ragsql.planner import DeletePlan, PlanError, SelectPlan
from ragsql.providers import MockEmbeddingProvider

EMB = MockEmbeddingProvider(dim=32)
MISSING = object()

# Values of metadata key `k`: absent, JSON null, strings with LIKE/regex specials, Unicode,
# numbers, booleans and nested values.
K_VALUES: list[Any] = [
    MISSING,
    None,
    "abc",
    "ABC",
    "a%c",
    "a_c",
    "a\\c",
    "50%",
    "",
    "가나다",
    "😀",
    "line\nbreak",
    "a.c",
    "(a)[b]^$*+?{}|",
    1,
    0,
    1.5,
    True,
    False,
    [1],
    {"x": 1},
]
SOURCES = ["docs/a.md", "docs/b.txt", "archive/old.md", "x_y.md", "100%.md"]


def _records() -> list[ChunkRecord]:
    out = []
    for i, value in enumerate(K_VALUES):
        meta: dict[str, Any] = {} if value is MISSING else {"k": value}
        if i % 3:
            meta["tag"] = "x" if i % 2 else "y"
        text = f"연차 휴가 규정 문서 {i} " + ("재택근무 " * (i % 4))
        out.append(
            ChunkRecord(
                chunk_id=f"c{i:02d}",
                doc_id=f"d{i % 7}",
                source=SOURCES[i % len(SOURCES)],
                content=text,
                embedding=EMB.embed([text])[0],
                metadata=meta,  # type: ignore[arg-type]
            )
        )
    return out


FILTERS = [
    "k IS NULL",
    "k IS NOT NULL",
    "tag IS NULL",
    "metadata IS NULL",
    "chunk_id IS NULL",
    "chunk_id IS NOT NULL",
    "k LIKE '%'",
    "k LIKE '_'",
    "k LIKE '__'",
    "k LIKE ''",
    "k LIKE 'a%'",
    "k LIKE 'A%'",
    "k LIKE 'abc'",
    "k LIKE 'a_c'",
    r"k LIKE 'a\_c'",
    r"k LIKE 'a\%c'",
    "k LIKE 'a%c'",
    r"k LIKE '%\\\\%'",
    r"k LIKE '50\%'",
    "k LIKE '50%'",
    "k LIKE '가_다'",
    "k LIKE '가%'",
    "k LIKE '%break'",
    "k LIKE 'line_break'",
    "k LIKE 'a.c'",
    "k LIKE '(a)[b]^$*+?{}|'",
    "k LIKE '%[b]%'",
    "k NOT LIKE 'a%'",
    "k NOT LIKE '%'",
    "k NOT LIKE '_'",
    "NOT k LIKE 'a%'",
    "NOT k NOT LIKE 'a%'",
    "source LIKE 'docs/%'",
    "source NOT LIKE '%.md'",
    r"source LIKE '100\%%'",
    r"source LIKE 'x\_y.md'",
    "source LIKE 'x_y.md'",
    "content LIKE '%재택근무%'",
    "NOT (k = 1)",
    "NOT k = 'abc'",
    "k != 'abc'",
    "NOT (k != 'abc')",
    "NOT k IS NULL",
    "NOT NOT k = 'abc'",
    "NOT (k = 'abc' OR k IS NULL)",
    "NOT (tag IN ('x', 'y'))",
    "NOT (k > 0)",
    "NOT (k = TRUE)",
    "(k LIKE 'a%' AND NOT tag IS NULL) OR k IS NULL",
    "NOT (k LIKE 'a%' AND tag = 'x') AND source NOT LIKE 'archive/%'",
    "NOT (NOT (k IS NULL OR k LIKE '%c'))",
]


def _backend() -> DuckDBBackend:
    backend = DuckDBBackend()
    backend.upsert_chunks("c", _records())
    return backend


def _sql_ids(backend: DuckDBBackend, filt: str) -> set[str]:
    plan = build_plan(parse(f"SELECT * FROM c WHERE {filt}"))
    assert isinstance(plan, SelectPlan)
    return {h.chunk_id for h in backend.query(plan)}  # no search: the filter runs in SQL


def _python_ids(backend: DuckDBBackend, filt: str) -> set[str]:
    plan = build_plan(parse(f"SELECT * FROM c WHERE {filt}"))
    assert isinstance(plan, SelectPlan) and plan.metadata_filter is not None
    everything = build_plan(parse("SELECT * FROM c"))
    assert isinstance(everything, SelectPlan)
    hits = backend.query(everything)
    return {
        h.chunk_id
        for h in hits
        if duckdb_backend._matches_predicate_in_memory(plan.metadata_filter, h)
    }


# --- parser / planner ------------------------------------------------------------------------


def test_new_operators_parse() -> None:
    plan = build_plan(
        parse(
            "SELECT * FROM c WHERE a is null AND b IS NOT NULL AND c like 'x%' "
            "AND d NOT LIKE '_' AND not (e = 1)"
        )
    )
    assert isinstance(plan, SelectPlan)
    assert plan.metadata_filter is not None
    assert plan.metadata_filter.operands == (  # type: ignore[union-attr]
        NullPredicate("a"),
        NullPredicate("b", negated=True),
        LikePredicate("c", "x%"),
        LikePredicate("d", "_", negated=True),
        NotExpr(build_plan(parse("SELECT * FROM c WHERE e = 1")).metadata_filter),  # type: ignore[union-attr,arg-type]
    )


@pytest.mark.parametrize("pattern", ["1", "1.5", "TRUE"])
@pytest.mark.parametrize("op", ["LIKE", "NOT LIKE"])
@pytest.mark.parametrize("stmt", ["SELECT * FROM c WHERE", "DELETE FROM c WHERE NOT"])
def test_non_string_like_pattern_is_a_plan_error(stmt: str, op: str, pattern: str) -> None:
    with pytest.raises(PlanError, match=f"{op} pattern must be a string"):
        build_plan(parse(f"{stmt} k {op} {pattern}"))


def test_not_cannot_wrap_a_search_predicate() -> None:
    with pytest.raises(PlanError, match="cannot be negated"):
        build_plan(parse("SELECT * FROM c WHERE NOT content SIMILAR TO 'x'"))


@pytest.mark.parametrize(
    "where",
    [
        "content SIMILAR TO 'x'",
        "content KEYWORD MATCH 'x'",
        "content HYBRID MATCH 'x'",
        "k = 1 AND content KEYWORD MATCH 'x'",
        "k = 1 OR content SIMILAR TO 'x'",
        "NOT content HYBRID MATCH 'x'",
    ],
)
def test_delete_rejects_search_predicates(where: str) -> None:
    with pytest.raises(PlanError, match="DELETE supports metadata filters only"):
        build_plan(parse(f"DELETE FROM c WHERE {where}"))


def test_delete_plans() -> None:
    assert build_plan(parse("delete from Docs;")) == DeletePlan("docs", None)
    plan = build_plan(parse("DELETE FROM c WHERE k IS NULL"))
    assert plan == DeletePlan("c", NullPredicate("k"))


@pytest.mark.parametrize(
    "sql",
    ["DELETE c", "DELETE FROM c WHERE", "DELETE FROM c LIMIT 1", "SELECT * FROM c WHERE k IS"],
)
def test_malformed_statements_are_parse_errors(sql: str) -> None:
    with pytest.raises(ParseError):
        parse(sql)


# --- prefilter (SQL) == postfilter (Python) ---------------------------------------------------


@pytest.mark.parametrize("filt", FILTERS)
def test_sql_and_python_filters_agree(filt: str) -> None:
    backend = _backend()
    assert _sql_ids(backend, filt) == _python_ids(backend, filt)


def test_filters_are_not_vacuous() -> None:
    backend = _backend()
    total = len(K_VALUES)
    sizes = {f: len(_sql_ids(backend, f)) for f in FILTERS}
    assert sum(0 < n < total for n in sizes.values()) >= len(FILTERS) - 6
    assert sizes["k IS NULL"] == 2  # absent + JSON null
    assert sizes["k IS NOT NULL"] == total - 2
    assert sizes["k LIKE '%'"] == 12  # every string value, the empty string included
    assert sizes["k NOT LIKE '%'"] == 0  # NOT LIKE never matches non-strings either
    assert _sql_ids(backend, "k LIKE '_'") == {"c10"}  # one character: the emoji only
    assert _sql_ids(backend, r"k LIKE 'a\_c'") == {"c05"}
    assert _sql_ids(backend, "k LIKE 'a_c'") == {"c02", "c04", "c05", "c06", "c12"}
    assert _sql_ids(backend, r"k LIKE '%\\\\%'") == {"c06"}
    assert _sql_ids(backend, r"k LIKE '50\%'") == {"c07"}
    assert _sql_ids(backend, "k LIKE 'line_break'") == {"c11"}
    assert _sql_ids(backend, "k LIKE 'A%'") == {"c03"}  # case-sensitive
    assert _sql_ids(backend, "chunk_id IS NULL") == set()


@pytest.mark.parametrize("filt", FILTERS)
@pytest.mark.parametrize(
    "search", ["SIMILAR TO '연차 휴가'", "KEYWORD MATCH '재택근무'", "HYBRID MATCH '재택근무 규정'"]
)
def test_prefilter_equals_postfilter(filt: str, search: str) -> None:
    sql = f"SELECT chunk_id, SCORE() AS s FROM c WHERE ({filt}) AND content {search} LIMIT 8"
    rows = []
    for optimize in (False, True):
        engine = Engine(backend=_backend(), embedder=EMB, optimize=optimize)
        res = engine.execute(sql)
        assert isinstance(res, QueryResult)
        rows.append(res.rows)
        engine.close()
    assert rows[0] == rows[1]


# --- DELETE FROM ------------------------------------------------------------------------------


def _engine() -> Engine:
    return Engine(backend=_backend(), embedder=EMB)


def _ids(engine: Engine, collection: str = "c") -> set[str]:
    res = engine.execute(f"SELECT chunk_id FROM {collection}")
    assert isinstance(res, QueryResult)
    return {str(r["chunk_id"]) for r in res.rows}


@pytest.mark.parametrize("filt", FILTERS)
def test_delete_removes_exactly_the_matching_chunks(filt: str) -> None:
    engine = _engine()
    before = _ids(engine)
    expected = _python_ids(engine.backend, filt)  # type: ignore[arg-type]
    res = engine.execute(f"DELETE FROM c WHERE {filt}")
    assert res == DeleteResult("c", len(expected))
    assert _ids(engine) == before - expected


def test_delete_without_where_empties_but_keeps_the_collection(tmp_path: Path) -> None:
    engine = _engine()
    assert engine.execute("DELETE FROM C;") == DeleteResult("c", len(K_VALUES))
    assert _ids(engine) == set()
    assert engine.backend._conn.execute('SELECT COUNT(*) FROM "bm25_c"').fetchone() == (0,)  # type: ignore[attr-defined]
    collections = engine.execute("SHOW COLLECTIONS")
    assert [(c.name, c.chunk_count) for c in collections.collections] == [("c", 0)]  # type: ignore[union-attr]
    assert engine.execute("DELETE FROM c") == DeleteResult("c", 0)
    engine.backend.upsert_chunks("c", _records()[:3])  # still usable afterwards
    assert _ids(engine) == {"c00", "c01", "c02"}


def test_delete_matching_nothing() -> None:
    engine = _engine()
    assert engine.execute("DELETE FROM c WHERE k = 'no such value'") == DeleteResult("c", 0)
    assert len(_ids(engine)) == len(K_VALUES)


def test_delete_from_missing_collection_matches_select_error() -> None:
    engine = _engine()
    with pytest.raises(KeyError) as select_err:
        engine.execute("SELECT * FROM nope")
    with pytest.raises(KeyError) as delete_err:
        engine.execute("DELETE FROM nope WHERE k IS NULL")
    assert str(select_err.value) == str(delete_err.value) == "\"Collection 'nope' does not exist\""


SEARCHES = [
    "SELECT chunk_id, SCORE() AS s FROM c WHERE content KEYWORD MATCH '재택근무 문서' LIMIT 10",
    "SELECT chunk_id, SCORE() AS s FROM c WHERE content HYBRID MATCH '재택근무 규정' LIMIT 10",
    "SELECT chunk_id, SCORE() AS s FROM c WHERE content HYBRID MATCH '연차 재택근무' "
    "(fusion = 'rrf') LIMIT 10",
    "SELECT chunk_id, SCORE() AS s FROM c WHERE tag = 'x' AND content KEYWORD MATCH '휴가' LIMIT 5",
]


@pytest.mark.parametrize("postings_min", [0, 10_000])  # postings path / re-tokenizing fallback
@pytest.mark.parametrize("filt", ["k IS NULL OR k LIKE 'a%'", "tag = 'x'", "NOT (k IS NOT NULL)"])
def test_bm25_after_delete_equals_a_fresh_collection(
    monkeypatch: pytest.MonkeyPatch, postings_min: int, filt: str
) -> None:
    monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", postings_min)
    engine = _engine()
    engine.execute(f"DELETE FROM c WHERE {filt}")
    kept = _ids(engine)
    stored = {
        r[0]
        for r in engine.backend._conn.execute('SELECT DISTINCT chunk_id FROM "bm25_c"').fetchall()  # type: ignore[attr-defined]
    }
    assert stored <= kept  # no postings left for deleted chunks
    fresh = Engine(backend=DuckDBBackend(), embedder=EMB)
    fresh.backend.upsert_chunks("c", [r for r in _records() if r.chunk_id in kept])
    for sql in SEARCHES:
        got, want = engine.execute(sql), fresh.execute(sql)
        assert isinstance(got, QueryResult) and isinstance(want, QueryResult)
        assert got.rows == want.rows, sql


def test_delete_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend()
    real = duckdb_backend._build_delete_sql

    def broken(plan: DeletePlan) -> list[tuple[str, list[Any]]]:
        first, _ = real(plan)
        return [first, ("DELETE FROM no_such_table", [])]

    monkeypatch.setattr(duckdb_backend, "_build_delete_sql", broken)
    plan = build_plan(parse("DELETE FROM c WHERE k IS NULL"))
    assert isinstance(plan, DeletePlan)
    with pytest.raises(duckdb.Error):
        backend.delete_chunks(plan)
    postings = backend._conn.execute('SELECT COUNT(DISTINCT chunk_id) FROM "bm25_c"').fetchone()
    assert postings == (len(K_VALUES),)  # the postings delete was rolled back too


def test_delete_on_a_legacy_file_without_postings(tmp_path: Path) -> None:
    db = str(tmp_path / "legacy.duckdb")
    conn = duckdb.connect(db)
    conn.execute('CREATE TABLE "_ragsql_collections" (name VARCHAR PRIMARY KEY)')
    conn.execute("INSERT INTO \"_ragsql_collections\" VALUES ('c')")
    conn.execute(
        'CREATE TABLE "col_c" (chunk_id VARCHAR PRIMARY KEY, doc_id VARCHAR NOT NULL, '
        "source VARCHAR NOT NULL, content VARCHAR NOT NULL, embedding DOUBLE[] NOT NULL, "
        "metadata JSON NOT NULL)"
    )
    for i, meta in enumerate(['{"k": "a"}', "{}", '{"k": null}']):
        conn.execute(
            'INSERT INTO "col_c" VALUES (?, ?, ?, ?, ?, ?)',
            [f"c{i}", "d", "d.md", f"text {i}", list(EMB.embed(["x"])[0]), meta],
        )
    conn.close()
    engine = Engine(backend=DuckDBBackend(db), embedder=EMB)
    plan = engine.execute("EXPLAIN DELETE FROM c WHERE k IS NULL")
    assert isinstance(plan, ExplainResult) and plan.backend_sql is not None
    assert plan.backend_sql.count("DELETE FROM") == 2  # what runs: the postings table is
    assert engine.execute("DELETE FROM c WHERE k IS NULL") == DeleteResult("c", 2)
    # ... created empty (as upsert would) before deleting from it
    assert engine.backend._conn.execute('SELECT COUNT(*) FROM "bm25_c"').fetchone() == (0,)  # type: ignore[attr-defined]
    assert _ids(engine) == {"c0"}


def test_delete_invalidates_only_its_collection_cache() -> None:
    engine = _engine()
    engine.backend.upsert_chunks("other", _records()[:5])
    q = "SELECT chunk_id FROM {} WHERE content KEYWORD MATCH '재택근무' LIMIT 20"
    for name in ("c", "other"):
        engine.execute(q.format(name))
        assert engine.execute(q.format(name)).cache_hit  # type: ignore[union-attr]
    engine.execute("DELETE FROM c WHERE k = 'no such value'")  # even a no-op delete
    again = engine.execute(q.format("c"))
    assert isinstance(again, QueryResult) and not again.cache_hit
    assert engine.execute(q.format("other")).cache_hit  # type: ignore[union-attr]
    engine.execute("DELETE FROM c WHERE tag = 'x'")
    after = engine.execute(q.format("c"))
    assert isinstance(after, QueryResult) and not after.cache_hit
    assert len(after.rows) < len(again.rows)


def test_explain_delete_does_not_delete_and_analyze_does() -> None:
    engine = _engine()
    plain = engine.execute("EXPLAIN DELETE FROM c WHERE k LIKE 'a%'")
    assert isinstance(plain, ExplainResult) and plain.result is None
    assert [s.name for s in plain.steps] == ["DeleteChunks"]
    assert plain.backend_sql is not None
    assert plain.backend_sql.count("DELETE FROM") == 2
    assert '"bm25_c"' in plain.backend_sql and '"col_c"' in plain.backend_sql
    assert len(_ids(engine)) == len(K_VALUES)

    analyzed = engine.execute("EXPLAIN ANALYZE DELETE FROM c WHERE k LIKE 'a%'")
    assert isinstance(analyzed, ExplainResult)
    assert analyzed.result == DeleteResult("c", 5)
    (step,) = analyzed.steps
    assert step.name == "DeleteChunks" and step.output_count == 5
    assert step.duration_ms is not None
    assert len(_ids(engine)) == len(K_VALUES) - 5
    text = format_result(analyzed)
    assert "DeleteChunks: collection=c, where=metadata filter" in text
    assert "Deleted 5 chunk(s) from 'c'." in text
    assert "where=all chunks" in format_result(engine.execute("EXPLAIN DELETE FROM c"))


def test_cli_delete(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("연차 규정", encoding="utf-8")
    (tmp_path / "docs" / "b.md").write_text("재택 규정", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    rc = main(
        [
            "-c",
            "INGEST FROM 'docs/*.md' INTO kb; DELETE FROM kb WHERE source LIKE '%a.md'; "
            "SELECT source FROM kb; DELETE FROM kb WHERE content SIMILAR TO 'x';",
        ],
        out=out,
        err=err,
    )
    assert rc != 0  # the script stops at the rejected DELETE
    assert "Deleted 1 chunk(s) from 'kb'." in out.getvalue()
    assert "DELETE supports metadata filters only" in err.getvalue()
    assert "docs/b.md" in out.getvalue() and "docs/a.md" not in out.getvalue()


def test_mcp_delete(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from mcp import Client

    from ragsql.mcp_server import EXECUTE_DESCRIPTION, build_server

    assert "DELETE FROM" in EXECUTE_DESCRIPTION and "IS [NOT] NULL" in EXECUTE_DESCRIPTION
    engine = _engine()
    server = build_server(engine)

    async def call(sql: str) -> Any:
        async with Client(server) as client:
            return await client.call_tool("execute", {"sql": sql})

    ok = asyncio.run(call("DELETE FROM c WHERE NOT (k IS NOT NULL)"))
    assert not ok.is_error
    assert "Deleted 2 chunk(s) from 'c'." in ok.content[0].text
    bad = asyncio.run(call("DELETE FROM c WHERE content KEYWORD MATCH 'x'"))
    assert bad.is_error and "DELETE supports metadata filters only" in bad.content[0].text
    missing = asyncio.run(call("DELETE FROM nope"))
    assert missing.is_error and "does not exist" in missing.content[0].text


# --- regressions found in review --------------------------------------------------------------


def _one_row_backend(meta_json: str) -> DuckDBBackend:
    """One chunk whose metadata JSON is stored verbatim (NaN, huge numbers ...)."""
    backend = DuckDBBackend()
    backend.upsert_chunks("c", [_records()[0]])
    backend._conn.execute('UPDATE "col_c" SET metadata = ?', [meta_json])
    return backend


@pytest.mark.parametrize(
    ("meta", "filt"),
    [
        ('{"k": 9007199254740993}', "NOT (k != 9007199254740992)"),
        ('{"k": 9007199254740993}', "k = 9007199254740992"),
        ('{"k": 9007199254740993}', "k > 9007199254740992"),
        ('{"k": 100000000000000000000000000000}', "k = 100000000000000000000000000000"),
        ('{"k": 1e400}', "k > 1000"),
        ('{"k": -1e400}', "k < -1000"),
        ('{"k": NaN}', "NOT k > 0"),
        ('{"k": NaN}', "k > 0"),
        ('{"k": NaN}', "k != 0"),
        ('{"k": NaN}', "k IN (1, 2)"),
        ('{"k": -0.0}', "k = 0"),
    ],
)
def test_numeric_edge_values_agree(meta: str, filt: str) -> None:
    backend = _one_row_backend(meta)
    sql, py = _sql_ids(backend, filt), _python_ids(backend, filt)
    assert sql == py, (meta, filt)
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute(f"DELETE FROM c WHERE {filt}") == DeleteResult("c", len(sql))


def test_nan_matches_no_comparison() -> None:
    backend = _one_row_backend('{"k": NaN}')
    for filt in ("k > 0", "k < 0", "k = 0", "k != 0", "k >= 0", "k <= 0"):
        assert _sql_ids(backend, filt) == set(), filt
    assert _sql_ids(backend, "NOT k > 0") == {"c00"}


def test_long_like_pattern_works_in_sql_python_and_delete() -> None:
    backend = _one_row_backend('{"k": "' + "a" * 100_000 + '"}')
    filt = "k LIKE '" + "_" * 100_000 + "'"
    assert _sql_ids(backend, filt) == _python_ids(backend, filt) == {"c00"}
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute(f"DELETE FROM c WHERE {filt}") == DeleteResult("c", 1)


def test_pathological_like_pattern_is_fast_in_python() -> None:
    value = "a" * 5_000
    t0 = time.perf_counter()
    assert not duckdb_backend._like_match("%a" * 40 + "b", value)
    assert duckdb_backend._like_match("%a" * 40 + "%", value)
    assert time.perf_counter() - t0 < 2.0  # backtracking regexes take forever here


@pytest.mark.parametrize("pattern", ["a\\", "\\", "%\\", "50\\%", "a\\_b", "\\\\"])
def test_trailing_and_escaped_backslashes(pattern: str) -> None:
    backend = _one_row_backend('{"k": "x"}')
    for value in ["a\\", "\\", "x\\", "50%", "a_b", "axb", "\\\\", ""]:
        backend._conn.execute('UPDATE "col_c" SET metadata = ?', [json.dumps({"k": value})])
        literal = pattern.replace("\\", "\\\\")  # in SQL text, \\ is one backslash
        filt = f"k LIKE '{literal}'"
        plan = build_plan(parse(f"SELECT * FROM c WHERE {filt}"))
        assert plan.metadata_filter == LikePredicate("k", pattern)  # type: ignore[union-attr]
        assert _sql_ids(backend, filt) == _python_ids(backend, filt), (pattern, value)


def test_like_fuzz_matches_duckdb() -> None:
    rng = random.Random(20261210)
    alphabet = ["a", "b", "%", "_", "\\", "가", "😀", "\n", "e\u0301", "."]
    conn = duckdb.connect()
    cases = []
    for _ in range(3000):
        pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 7)))
        value = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 7)))
        cases.append((pattern, value))
    rows = conn.execute(
        "SELECT v LIKE p ESCAPE '\\' FROM (SELECT unnest(?::VARCHAR[]) AS v, "
        "unnest(?::VARCHAR[]) AS p)",
        [[v for _, v in cases], [duckdb_backend._like_sql_pattern(p) for p, _ in cases]],
    ).fetchall()
    for (pattern, value), (expected,) in zip(cases, rows, strict=True):
        assert duckdb_backend._like_match(pattern, value) is expected, (pattern, value)
    assert 0 < sum(r[0] for r in rows) < len(rows)


def test_like_find_matches_brute_force() -> None:
    rng = random.Random(20261214)
    any_one = duckdb_backend._LIKE_ANY_ONE
    for _ in range(20_000):
        segment = tuple(
            any_one if rng.random() < 0.3 else rng.choice("ab") for _ in range(rng.randint(1, 6))
        )
        value = "".join(rng.choice("ab") for _ in range(rng.randint(0, 14)))
        start = rng.randint(0, 4)
        end = rng.randint(start, len(value) + 1) if start <= len(value) else start
        end = min(end, len(value))
        expected = next(
            (
                pos
                for pos in range(start, end - len(segment) + 1)
                if all(t is any_one or value[pos + k] == t for k, t in enumerate(segment))
            ),
            -1,
        )
        assert duckdb_backend._like_find(segment, value, start, end) == expected, (
            segment,
            value,
            start,
            end,
        )


def test_metadata_key_named_not_still_works() -> None:
    backend = DuckDBBackend()
    records = _records()[:4]
    backend.upsert_chunks("c", records)
    for i, meta in enumerate(['{"not": 1}', '{"not": "abc"}', "{}", '{"not": null}']):
        backend._conn.execute(
            'UPDATE "col_c" SET metadata = ? WHERE chunk_id = ?', [meta, records[i].chunk_id]
        )
    cases = {
        "not = 1": {"c00"},
        "NOT = 1": set(),  # keys are case-sensitive: `NOT` is another key
        "not IN (1, 'abc')": {"c00", "c01"},
        "not IS NULL": {"c02", "c03"},
        "not IS NOT NULL": {"c00", "c01"},
        "NOT not = 1": {"c01", "c02", "c03"},
    }
    for filt, expected in cases.items():
        assert _sql_ids(backend, filt) == _python_ids(backend, filt) == expected, filt


@pytest.mark.parametrize(
    "filt", ["not LIKE 'a%'", "not NOT LIKE 'a%'", "NOT LIKE 'a'", "NOT not LIKE 'a'"]
)
def test_like_on_a_key_named_not_is_a_parse_error(filt: str) -> None:
    with pytest.raises(ParseError):
        parse(f"SELECT * FROM c WHERE {filt}")


def test_like_null_is_a_parse_error() -> None:
    with pytest.raises(ParseError):
        parse("SELECT * FROM c WHERE k LIKE NULL")


def test_not_key_keeps_its_case_in_select_and_delete() -> None:
    backend = DuckDBBackend()
    records = _records()[:3]
    backend.upsert_chunks("c", records)
    for record, key in zip(records, ["not", "NOT", "Not"], strict=True):
        backend._conn.execute(
            'UPDATE "col_c" SET metadata = ? WHERE chunk_id = ?',
            [json.dumps({key: 1}), record.chunk_id],
        )
    for key, chunk in (("not", "c00"), ("NOT", "c01"), ("Not", "c02")):
        assert _sql_ids(backend, f"{key} = 1") == _python_ids(backend, f"{key} = 1") == {chunk}
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute("DELETE FROM c WHERE NOT = 1") == DeleteResult("c", 1)
    assert _ids(engine) == {"c00", "c02"}


@pytest.mark.parametrize(
    ("value", "filt", "expected"),
    [
        (10**309, "k > 0", {"c00"}),
        (-(10**309), "k < 0", {"c00"}),
        (1, f"NOT (k IN ({10**309}, 2))", {"c00"}),
        (1, f"k < {10**309}", {"c00"}),
        (10**309, f"k = {10**310}", {"c00"}),  # both +inf as DOUBLE
    ],
)
def test_integers_beyond_double_range(value: int, filt: str, expected: set[str]) -> None:
    backend = DuckDBBackend()
    record = _records()[0]
    backend.upsert_chunks("c", [ChunkRecord(**{**record.__dict__, "metadata": {"k": value}})])
    assert _sql_ids(backend, filt) == _python_ids(backend, filt) == expected
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute(f"DELETE FROM c WHERE {filt}") == DeleteResult("c", len(expected))


@pytest.mark.parametrize("setup", ["connection", "column"])
def test_string_filters_stay_case_sensitive_under_nocase_collation(
    tmp_path: Path, setup: str
) -> None:
    db = str(tmp_path / "nocase.duckdb")
    backend = DuckDBBackend(db)
    record = _records()[0]
    backend.upsert_chunks(
        "c", [ChunkRecord(**{**record.__dict__, "source": "A.md", "metadata": {"k": "A"}})]
    )
    if setup == "connection":
        backend._conn.execute("SET default_collation = 'nocase'")
    else:
        backend._conn.execute(
            'ALTER TABLE "col_c" ALTER source SET DATA TYPE VARCHAR COLLATE NOCASE'
        )
    for filt in (
        "source LIKE 'a.md'",
        "k LIKE 'a'",
        "source = 'a.md'",
        "k = 'a'",
        "k NOT LIKE 'A'",
        "k > 'Z'",
    ):
        assert _sql_ids(backend, filt) == _python_ids(backend, filt) == set(), filt
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute("DELETE FROM c WHERE source LIKE 'a%'") == DeleteResult("c", 0)
    assert engine.execute("DELETE FROM c WHERE k = 'a'") == DeleteResult("c", 0)


def test_long_literal_like_is_fast_in_python() -> None:
    n = 20_000
    t0 = time.perf_counter()
    assert not duckdb_backend._like_match("%" + "a" * n + "b%", "a" * (2 * n))
    assert duckdb_backend._like_match("%" + "a" * n + "%", "a" * (2 * n))
    assert duckdb_backend._like_match("_%a_" + "a" * n + "%", "x" + "a" * (2 * n))
    assert time.perf_counter() - t0 < 2.0


def test_postings_table_found_case_insensitively() -> None:
    backend = _backend()
    backend._conn.execute('ALTER TABLE "bm25_c" RENAME TO "BM25_C"')
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute("DELETE FROM c") == DeleteResult("c", len(K_VALUES))
    assert backend._conn.execute('SELECT COUNT(*) FROM "BM25_C"').fetchone() == (0,)


def test_postings_in_another_schema_are_not_ours(tmp_path: Path) -> None:
    backend = _backend()
    backend._conn.execute('DROP TABLE "bm25_c"')
    backend._conn.execute("CREATE SCHEMA auxiliary")
    backend._conn.execute(
        "CREATE TABLE auxiliary.bm25_c (chunk_id VARCHAR, doc_id VARCHAR, term VARCHAR, tf INT)"
    )
    backend._conn.execute("INSERT INTO auxiliary.bm25_c VALUES ('c00', 'd', 'x', 1)")
    engine = Engine(backend=backend, embedder=EMB)
    plan = engine.execute("EXPLAIN DELETE FROM c")
    assert isinstance(plan, ExplainResult)
    assert plan.backend_sql == (
        'DELETE FROM "bm25_c" WHERE (chunk_id COLLATE "binary") IN '
        '(SELECT (chunk_id COLLATE "binary") FROM "col_c");\nDELETE FROM "col_c"'
    )
    assert plan.steps[0].detail == "collection=c, where=all chunks"
    assert engine.execute("DELETE FROM c") == DeleteResult("c", len(K_VALUES))
    assert backend._conn.execute("SELECT COUNT(*) FROM auxiliary.bm25_c").fetchone() == (1,)


def test_delete_all_never_empties_an_unrelated_table_on_the_search_path() -> None:
    # Under search_path = 'other,main' the postings name resolves to other.bm25_c first. It
    # has no chunk_id column, so DELETE fails and rolls back, as upsert does there.
    backend = _backend()
    backend._conn.execute("CREATE SCHEMA other")
    backend._conn.execute("CREATE TABLE other.bm25_c (x INT)")
    backend._conn.execute("INSERT INTO other.bm25_c VALUES (1), (2)")
    backend._conn.execute("SET search_path = 'other,main'")
    engine = Engine(backend=backend, embedder=EMB)
    for sql in ("DELETE FROM c", "DELETE FROM c WHERE k IS NULL"):
        with pytest.raises(duckdb.Error):
            engine.execute(sql)
    assert backend._conn.execute("SELECT COUNT(*) FROM other.bm25_c").fetchone() == (2,)
    assert backend._conn.execute("SELECT COUNT(*) FROM main.col_c").fetchone() == (len(K_VALUES),)
    with pytest.raises(duckdb.Error):
        backend.upsert_chunks("c", _records()[:1])


def test_delete_all_keeps_orphan_free_postings() -> None:
    backend = _backend()
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute("DELETE FROM c") == DeleteResult("c", len(K_VALUES))
    assert backend._conn.execute('SELECT COUNT(*) FROM "bm25_c"').fetchone() == (0,)


def test_postings_of_case_variant_chunk_ids_survive_under_nocase() -> None:
    backend = DuckDBBackend()
    base = _records()[0]
    backend.upsert_chunks(
        "c",
        [
            ChunkRecord(**{**base.__dict__, "chunk_id": "ID", "content": "alpha token"}),
            ChunkRecord(**{**base.__dict__, "chunk_id": "id", "content": "beta token"}),
        ],
    )
    backend._conn.execute("SET default_collation = 'nocase'")
    engine = Engine(backend=backend, embedder=EMB)
    assert engine.execute("DELETE FROM c WHERE chunk_id = 'ID'") == DeleteResult("c", 1)
    left = backend._conn.execute('SELECT chunk_id, term FROM "bm25_c" ORDER BY term').fetchall()
    assert left == [("id", "beta"), ("id", "token")]


def test_deep_nesting_is_a_parse_error() -> None:
    for sql in (
        "SELECT * FROM c WHERE " + "NOT " * 2000 + "k = 1",
        "SELECT * FROM c WHERE " + "(" * 2000 + "k = 1" + ")" * 2000,
    ):
        with pytest.raises(ParseError, match="nested too deeply"):
            parse(sql)
    plan = build_plan(parse("DELETE FROM c WHERE " + "NOT " * 50 + "k = 1"))
    assert isinstance(plan, DeletePlan)


@pytest.mark.parametrize(
    ("pattern", "value", "expected"),
    [
        ("%_" + "a" * 20_000 + "b%", "a" * 40_000, False),
        ("%_" + "a" * 20_000 + "%", "a" * 40_000, True),
        ("_" * 100_000, "a" * 100_000, True),
        ("a" * 50_000 + "_" + "b" * 50_000, "a" * 50_000 + "x" + "b" * 50_000, True),
        ("%a_a%", "ab" * 50_000, True),
        ("%a_c%", "ab" * 50_000, False),
        # Overlapping candidates of the longest literal run (Codex round 4): quadratic with
        # per-candidate verification, linear-ish with Shift-And.
        ("%" + "a" * 16_000 + "_" + "a" * 15_999 + "b%", "a" * 48_000, False),
        ("%" + "a" * 16_000 + "_" + "a" * 15_999 + "%", "a" * 48_000, True),
        ("%" + "a_" * 4_000 + "b%", "a" * 16_000, False),
        ("%" + "a_" * 4_000 + "b%", "a" * 16_000 + "b", True),
    ],
)
def test_like_stays_fast_on_long_inputs(pattern: str, value: str, expected: bool) -> None:
    t0 = time.perf_counter()
    assert duckdb_backend._like_match(pattern, value) is expected
    assert time.perf_counter() - t0 < 1.0
