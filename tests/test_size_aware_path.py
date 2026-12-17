"""Size-aware physical path (#59): a small collection takes one full scan instead of the
pushed-down top-k / late materialization. The rows must be identical either way."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from ragsql import Engine, build_plan, parse
from ragsql.backends import ChunkRecord, CostConfig, DuckDBBackend, SearchHit
from ragsql.backends import duckdb as duckdb_backend
from ragsql.engine import ExplainResult
from ragsql.planner import SelectPlan
from ragsql.providers import MockEmbeddingProvider

EMB = MockEmbeddingProvider(dim=64)
CATS = ("hr", "eng", "fin")


def _corpus(n: int = 37) -> list[ChunkRecord]:
    rows: list[tuple[str, str, str]] = []
    for i in range(n - 1):
        cat = CATS[i % 3]
        # Exact duplicates give equal scores, so tie order is compared too.
        body = "연차 이월 안내 문서" if i % 4 == 0 else f"[{cat}] 정기 회의 일정 공유 #{i % 5}"
        rows.append((f"c{i:03d}", cat, body))
    rows.append(("z_empty", "hr", "!!!"))  # token-less: BM25 0 and the zero vector
    vecs = EMB.embed([r[2] for r in rows])
    return [
        ChunkRecord(cid, f"d_{cid}", f"{cid}.md", body, vec, {"category": cat})
        for (cid, cat, body), vec in zip(rows, vecs, strict=True)
    ]


def _backend(config: CostConfig | None = None, n: int = 37) -> DuckDBBackend:
    backend = DuckDBBackend(cost_config=config)
    chunks = _corpus(n)
    backend.upsert_chunks("c", chunks)
    backend.upsert_chunks("c", chunks[::3])  # re-ingest: rowid gaps change the scan order
    return backend


def _plan(sql: str, *, optimize: bool = True) -> SelectPlan:
    plan = build_plan(parse(sql), optimize=optimize)
    assert isinstance(plan, SelectPlan)
    return plan


def _query(backend: DuckDBBackend, plan: SelectPlan) -> list[SearchHit]:
    assert plan.search is not None
    emb = EMB.embed([plan.search.query])[0] if plan.search.kind != "keyword" else None
    return backend.query(plan, query_embedding=emb)


QUERIES = [
    f"SELECT * FROM c WHERE {where} LIMIT {limit}"
    for where in (
        "content SIMILAR TO '연차 이월'",
        "content SIMILAR TO '!!!'",
        "content KEYWORD MATCH '연차 이월'",
        "content KEYWORD MATCH '정기 회의'",
        "content HYBRID MATCH '정기 회의 일정'",
        "content HYBRID MATCH '연차 이월' (fusion = 'rrf')",
        "category = 'hr' AND content SIMILAR TO '정기 회의'",
        "category = 'eng' AND content KEYWORD MATCH '회의 일정'",
        "category != 'fin' AND content HYBRID MATCH '연차 안내'",
    )
    for limit in (1, 5, 50)
]


@pytest.fixture(params=[False, True], ids=["retokenize", "postings"])
def postings(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if request.param:  # the postings lookup even for a handful of candidates
        monkeypatch.setattr(duckdb_backend, "_BM25_POSTINGS_MIN_CANDIDATES", 0)
    yield


@pytest.mark.usefixtures("postings")
@pytest.mark.parametrize("sql", QUERIES)
def test_single_scan_returns_the_same_rows_as_the_two_stage_paths(sql: str) -> None:
    small = _backend()
    two_stage = _backend(CostConfig(single_scan_max_rows=0))
    plan = _plan(sql)
    assert str(small.explain_path(plan)).startswith("single scan (rows=37 <= 500)")
    assert str(two_stage.explain_path(plan)).endswith("(single scan disabled)")
    assert _query(small, plan) == _query(two_stage, plan)
    assert small.explain_sql(plan) != two_stage.explain_sql(plan)


def test_the_threshold_is_inclusive() -> None:
    plan = _plan("SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 3")
    assert _backend(CostConfig(single_scan_max_rows=37)).explain_path(plan) == (
        "single scan (rows=37 <= 37)"
    )
    assert _backend(CostConfig(single_scan_max_rows=36)).explain_path(plan) == (
        "top-k pushdown (rows=37 > 36)"
    )
    late = _plan("SELECT * FROM c WHERE content KEYWORD MATCH 'q' LIMIT 3")
    assert _backend(CostConfig(single_scan_max_rows=36)).explain_path(late) == (
        "late materialization (rows=37 > 36)"
    )
    assert _backend(CostConfig(single_scan_max_rows=0)).explain_path(late) == (
        "late materialization (single scan disabled)"
    )


def test_the_whole_collection_is_counted_even_with_a_filter() -> None:
    # 13 of the 37 rows are 'hr': the count is the collection's, so a filter never makes the
    # backend take the single scan on a large collection.
    plan = _plan("SELECT * FROM c WHERE category = 'hr' AND content SIMILAR TO 'q' LIMIT 3")
    assert _backend(CostConfig(single_scan_max_rows=20)).explain_path(plan) == (
        "top-k pushdown (rows=37 > 20)"
    )


def test_writes_refresh_the_row_count() -> None:
    backend = _backend(CostConfig(single_scan_max_rows=40))
    plan = _plan("SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 3")
    assert backend.explain_path(plan) == "single scan (rows=37 <= 40)"
    more = [
        ChunkRecord(f"n{i}", f"dn{i}", f"n{i}.md", "추가 문서", EMB.embed(["추가 문서"])[0])
        for i in range(5)
    ]
    backend.upsert_chunks("c", more)
    assert backend.explain_path(plan) == "top-k pushdown (rows=42 > 40)"
    deleted = backend.delete_chunks(build_plan(parse("DELETE FROM c WHERE category = 'hr'")))  # type: ignore[arg-type]
    assert deleted == 13
    assert backend.explain_path(plan) == "single scan (rows=29 <= 40)"
    assert backend.drop_collection("c")
    backend.upsert_chunks("c", _corpus(3))
    assert backend.explain_path(plan) == "single scan (rows=3 <= 40)"


def test_no_choice_without_a_limit_a_postfilter_or_a_search() -> None:
    backend = _backend()
    for sql, optimize in [
        ("SELECT * FROM c WHERE content SIMILAR TO 'q'", True),  # no LIMIT
        ("SELECT * FROM c WHERE category = 'hr' AND content SIMILAR TO 'q' LIMIT 3", False),
        ("SELECT * FROM c WHERE category = 'hr' LIMIT 3", True),  # no search
    ]:
        assert backend.explain_path(_plan(sql, optimize=optimize)) is None, sql


def test_explain_reports_the_path_and_backends_without_it_still_work() -> None:
    engine = Engine(backend=_backend(), embedder=EMB)
    res = engine.execute("EXPLAIN SELECT * FROM c WHERE content HYBRID MATCH '연차' LIMIT 3")
    assert isinstance(res, ExplainResult)
    assert res.backend_path == "single scan (rows=37 <= 500)"
    ask = engine.execute(
        "EXPLAIN ASK 'q' WITH CONTEXT (SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 3)"
    )
    assert isinstance(ask, ExplainResult) and ask.backend_path == "single scan (rows=37 <= 500)"

    class NoPath:  # a custom backend without explain_path
        def __init__(self, inner: DuckDBBackend) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            if name == "explain_path":
                raise AttributeError(name)
            return getattr(self._inner, name)

    other = Engine(backend=NoPath(_backend()), embedder=EMB)  # type: ignore[arg-type]
    res = other.execute("EXPLAIN SELECT * FROM c WHERE content SIMILAR TO 'q' LIMIT 3")
    assert isinstance(res, ExplainResult) and res.backend_path is None


@pytest.mark.parametrize("bad", [-1, 1.5, True, "500"])
def test_cost_config_rejects_bad_values(bad: object) -> None:
    with pytest.raises(ValueError, match="single_scan_max_rows"):
        CostConfig(single_scan_max_rows=bad)  # type: ignore[arg-type]
