"""CREATE / DROP VECTOR INDEX (#12): an opt-in, in-memory HNSW index for SIMILAR TO ... LIMIT.

HNSW is approximate, so these tests check what must hold regardless: the right number of
rows, exact scores and order for the rows it returns, high recall on easy data, writes kept
in sync, and the exact path everywhere the index does not apply.
"""

from __future__ import annotations

import os
import random
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from ragsql import Engine, PlanError, VectorIndexResult, build_plan, parse
from ragsql.ast import VectorIndexStatement
from ragsql.backends import ChunkRecord, CostConfig, DuckDBBackend, SearchHit
from ragsql.backends import duckdb as duckdb_backend
from ragsql.cli import format_result
from ragsql.engine import ExplainResult, QueryResult
from ragsql.planner import DeletePlan, SelectPlan, VectorIndexPlan
from ragsql.providers import MockEmbeddingProvider


def _vss_available() -> bool:
    con = duckdb.connect()
    try:
        try:
            con.execute("LOAD vss")
        except duckdb.Error:
            con.execute("INSTALL vss")
            con.execute("LOAD vss")
        return True
    except duckdb.Error:
        if os.environ.get("RAGSQL_REQUIRE_VSS") == "1":
            raise
        return False
    finally:
        con.close()


needs_vss = pytest.mark.skipif(not _vss_available(), reason="DuckDB vss extension unavailable")

DIM = 16
N_CLUSTERS = 8


def _vectors(n: int, seed: int = 7) -> list[tuple[float, ...]]:
    """Well-separated clusters: easy data on which HNSW should find nearly every neighbour."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(N_CLUSTERS)]
    return [tuple(c + 0.3 * rng.gauss(0, 1) for c in centers[i % N_CLUSTERS]) for i in range(n)]


def _chunks(n: int = 400) -> list[ChunkRecord]:
    return [
        ChunkRecord(
            f"c{i:04d}",
            f"d{i // 4:03d}",  # four chunks per document
            f"d{i // 4:03d}.md",
            f"chunk {i}",
            vec,
            {"category": ("hr", "eng")[i % 2]},
        )
        for i, vec in enumerate(_vectors(n))
    ]


def _plan(sql: str, *, optimize: bool = True) -> SelectPlan:
    plan = build_plan(parse(sql), optimize=optimize)
    assert isinstance(plan, SelectPlan)
    return plan


def _similar(k: int, where: str = "") -> SelectPlan:
    extra = f"{where} AND " if where else ""
    return _plan(f"SELECT * FROM kb WHERE {extra}content SIMILAR TO 'q' LIMIT {k}")


def _ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk_id for h in hits]


def _backend(
    path: str = ":memory:", n: int = 400, cost_config: CostConfig | None = None
) -> DuckDBBackend:
    backend = DuckDBBackend(path, cost_config=cost_config)
    backend.upsert_chunks("kb", _chunks(n))
    return backend


def _queries(count: int = 10) -> list[list[float]]:
    return [list(v) for v in _vectors(count, seed=99)]


# --- syntax -----------------------------------------------------------------------------


def test_parse_and_plan() -> None:
    assert parse("CREATE VECTOR INDEX ON KB;") == VectorIndexStatement("KB", create=True)
    assert parse("drop vector index on kb") == VectorIndexStatement("kb", create=False)
    assert build_plan(parse("Create Vector Index On Docs")) == VectorIndexPlan("docs", True)
    # The new keywords stay usable as names.
    plan = _plan("SELECT * FROM vector WHERE index = 1 AND on = 'x'")
    assert plan.collection == "vector"
    assert build_plan(parse("DROP COLLECTION vector")).collection == "vector"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "sql", ["CREATE VECTOR INDEX kb", "CREATE INDEX ON kb", "DROP VECTOR INDEX ON", "CREATE kb"]
)
def test_malformed_statements_are_syntax_errors(sql: str) -> None:
    with pytest.raises(ValueError, match="Syntax error"):
        parse(sql)


# --- backend ----------------------------------------------------------------------------


@needs_vss
def test_hnsw_returns_k_rows_with_exact_scores_and_high_recall() -> None:
    backend = _backend()
    exact = {k: [backend.query(_similar(k), q) for q in _queries()] for k in (1, 10, 50)}
    assert backend.set_vector_index("kb", True) is True
    found = total = 0
    for k, per_query in exact.items():
        for q, ex in zip(_queries(), per_query, strict=True):
            hits = backend.query(_similar(k), q)
            assert len(hits) == k
            scores = [h.score for h in hits]
            assert scores == sorted(scores, reverse=True)
            exact_score = {h.chunk_id: h.score for h in backend_exact_all(backend, q)}
            for h in hits:  # rescored with the exact (DOUBLE) cosine
                assert h.score == exact_score[h.chunk_id]
                assert h.content and h.metadata["category"] in ("hr", "eng")
            found += len(set(_ids(hits)) & set(_ids(ex)))
            total += k
    assert found / total >= 0.95


def backend_exact_all(backend: DuckDBBackend, q: list[float]) -> list[SearchHit]:
    """Every row scored exactly (no LIMIT, so never the HNSW path)."""
    return backend.query(_plan("SELECT * FROM kb WHERE content SIMILAR TO 'q'"), q)


@needs_vss
def test_a_stored_vector_finds_itself_first() -> None:
    backend = _backend()
    backend.set_vector_index("kb", True)
    for chunk in _chunks()[::37]:
        hits = backend.query(_similar(5), list(chunk.embedding))
        assert hits[0].chunk_id == chunk.chunk_id


@needs_vss
def test_which_searches_use_the_index() -> None:
    backend = _backend()
    backend.set_vector_index("kb", True)
    assert backend.explain_path(_similar(5)) == "hnsw (approximate, rows=400)"
    assert "array_cosine_distance" in backend.explain_sql(_similar(5))
    filtered = _similar(5, where="category = 'hr'")  # prefilter (#61), half the rows (#66)
    assert backend.explain_path(filtered) == (
        "hnsw over-fetch (approximate, selectivity~0.500, candidates=20, rows=400)"
    )
    assert "CASE WHEN" not in backend.explain_sql(filtered)  # the index search is unfiltered
    assert "chunk_id IN (SELECT chunk_id" in backend.explain_sql(filtered)
    forced = _backend(cost_config=FILTERED_ONLY)
    forced.set_vector_index("kb", True)
    assert forced.explain_path(filtered) == (
        "hnsw filtered (approximate, selectivity~0.500, rows=400)"
    )
    assert "CASE WHEN" in forced.explain_sql(filtered)
    q = _queries(1)[0]
    exact_backend = _backend()
    for plan in (
        _plan(
            "SELECT * FROM kb WHERE category = 'hr' AND content SIMILAR TO 'q' LIMIT 5",
            optimize=False,  # postfilter
        ),
        _similar(5, where="content LIKE 'chunk 1%'"),  # content is not in the shadow table
        _similar(5, where="NOT (category = 'hr' OR content = 'x')"),
        _plan("SELECT * FROM kb WHERE content SIMILAR TO 'q'"),  # no candidate limit
        _plan("SELECT * FROM kb WHERE content HYBRID MATCH 'chunk' LIMIT 5"),
    ):
        path = backend.explain_path(plan)
        assert path is None or not path.startswith("hnsw"), path
        assert "array_cosine_distance" not in backend.explain_sql(plan)
        assert backend.query(plan, q) == exact_backend.query(plan, q)
    # RERANK without LIMIT: the optimizer's 20 candidates are a limit too.
    rerank = _plan("SELECT * FROM kb WHERE content SIMILAR TO 'q' RERANK TOP 3")
    assert rerank.candidate_limit == 20
    assert backend.explain_path(rerank) == "hnsw (approximate, rows=400)"
    assert len(backend.query(rerank, q)) == 20
    keyword = _plan("SELECT * FROM kb WHERE content KEYWORD MATCH 'chunk' LIMIT 5")
    assert backend.query(keyword) == exact_backend.query(keyword)


# --- filtered search (#61) --------------------------------------------------------------


def _rich_chunks(n: int = 600) -> list[ChunkRecord]:
    """Metadata of every JSON type, with keys sometimes absent or null."""
    rng = random.Random(3)
    out = []
    for i, vec in enumerate(_vectors(n, seed=11)):
        meta: dict[str, object] = {}
        if rng.random() < 0.8:
            meta["category"] = rng.choice(["hr", "eng", "fin"])
        if rng.random() < 0.7:
            meta["year"] = rng.choice([2022, 2023, 2024, 2025])
        if rng.random() < 0.5:
            meta["flag"] = rng.random() < 0.5
        if rng.random() < 0.3:
            meta["x"] = None
        source = rng.choice(["a.md", "b.md", "x.md"])
        out.append(ChunkRecord(f"c{i:04d}", f"d{i:04d}", source, f"chunk {i}", vec, meta))
    return out


# Force one filtered path (#66): over-fetch off and no selectivity is too low, or over-fetch
# for every selectivity.
FILTERED_ONLY = CostConfig(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=0)
OVERFETCH_ONLY = CostConfig(hnsw_overfetch_min_selectivity=0)
PATHS = {"hnsw filtered": FILTERED_ONLY, "hnsw over-fetch": OVERFETCH_ONLY}

MULTI_KEY_FILTERS = [
    "(category = 'hr' OR year > 2023)",
    "(category = 'hr' OR year > 2023) AND NOT flag = FALSE",
    "category = 'hr' AND year = 2024 AND flag = FALSE",
]

FILTERS = [
    "category = 'hr'",
    "year >= 2024",
    "flag = TRUE",
    "category != 'hr'",
    "category IN ('hr', 'fin')",
    "category IS NULL",
    "category IS NOT NULL",
    "x IS NULL",
    "category LIKE 'h%'",
    "category NOT LIKE 'h%'",
    "NOT category = 'hr'",
    *MULTI_KEY_FILTERS,
    "source = 'x.md'",
    "doc_id LIKE 'd01%'",
    "chunk_id IN ('c0001', 'c0002', 'c0300')",
]


@needs_vss
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("where", FILTERS)
def test_filtered_search_uses_the_index_and_matches_exact_search(where: str, path: str) -> None:
    config = PATHS[path]
    if path == "hnsw filtered" and where in MULTI_KEY_FILTERS:
        # With no typed columns, several metadata keys still read one JSON column.
        config = replace(config, hnsw_typed_filter_keys=0)
    backend = DuckDBBackend(cost_config=config)
    backend.upsert_chunks("kb", _rich_chunks())
    exact_backend = DuckDBBackend()
    exact_backend.upsert_chunks("kb", _rich_chunks())
    backend.set_vector_index("kb", True)
    plan = _similar(10, where=where)
    explained_path = backend.explain_path(plan)
    assert explained_path is not None and explained_path.startswith(path + " (approximate, ")
    assert explained_path.endswith(", rows=600)")
    # DuckDB really answers it with the index: a shape it pushes into the table scan instead
    # would silently be a full scan under an "hnsw" label.
    q = _queries(1)[0]
    typed = backend._typed("kb")  # the typed filter columns (#70) the backend really uses
    if config.hnsw_typed_filter_keys:
        assert set(typed) >= {"category", "year", "flag"}
    if path == "hnsw filtered":
        sql, params = duckdb_backend._ann_sql(plan, DIM, typed=typed)
        params = [*params, q, 10]
    else:
        sql, params = duckdb_backend._overfetch_sql(plan, DIM, typed=typed)
        params = [q, 100, *params, q, 10]
    explained = backend._conn.execute("EXPLAIN " + sql, params).fetchall()
    assert "Hnsw Index Scan" in "".join(str(r[1]) for r in explained), where
    matching = {
        h.chunk_id for h in exact_backend.query(_plan(f"SELECT * FROM kb WHERE {where} LIMIT 1000"))
    }
    found = total = 0
    for q in _queries():
        hits = backend.query(plan, q)
        ex = exact_backend.query(plan, q)
        assert len(hits) == len(ex) == min(10, len(matching))  # never short
        assert {h.chunk_id for h in hits} <= matching  # every row passes the filter
        scores = {h.chunk_id: h.score for h in ex}
        exact_all = {
            h.chunk_id: h.score
            for h in exact_backend.query(
                _plan(f"SELECT * FROM kb WHERE {where} AND content SIMILAR TO 'q'"), q
            )
        }
        assert all(h.score == exact_all[h.chunk_id] for h in hits)  # exact scores
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
        found += len(set(_ids(hits)) & set(scores))
        total += len(ex)
    assert found / total >= 0.9


@needs_vss
def test_a_filter_matching_fewer_than_k_rows_returns_all_of_them() -> None:
    backend = _backend()
    exact_backend = _backend()
    backend.set_vector_index("kb", True)
    plan = _similar(10, where="doc_id = 'd001'")  # four chunks
    for q in _queries():
        hits = backend.query(plan, q)
        assert hits == exact_backend.query(plan, q) and len(hits) == 4
    none = _similar(10, where="category = 'nope'")
    assert backend.query(none, _queries(1)[0]) == []


@needs_vss
@pytest.mark.parametrize("path", PATHS)
def test_reingested_metadata_reaches_the_filtered_index(path: str) -> None:
    backend = _backend(cost_config=PATHS[path])
    backend.set_vector_index("kb", True)
    target = [5.0] * DIM
    plan = _similar(3, where="category = 'fin'")
    assert backend.query(plan, target) == []
    moved = ChunkRecord("c0001", "d000", "new.md", "moved", tuple(target), {"category": "fin"})
    backend.upsert_chunks("kb", [moved])
    assert _ids(backend.query(plan, target)) == ["c0001"]
    assert _ids(backend.query(_similar(3, where="source = 'new.md'"), target)) == ["c0001"]
    # The rest of the document is gone, so the old 'hr'/'eng' chunks no longer match either.
    old = _similar(400, where="doc_id = 'd000'")
    assert _ids(backend.query(old, target)) == ["c0001"]


def _bucket_backend(n: int = 600, cost_config: CostConfig | None = None) -> DuckDBBackend:
    backend = DuckDBBackend(cost_config=cost_config)
    backend.upsert_chunks(
        "kb",
        [
            ChunkRecord(f"c{i:04d}", f"d{i:04d}", "s.md", f"chunk {i}", vec, {"bucket": i % 100})
            for i, vec in enumerate(_vectors(n, seed=5))
        ],
    )
    return backend


@needs_vss
def test_the_filter_selectivity_picks_the_path() -> None:
    backend = _bucket_backend()
    exact_backend = _bucket_backend()
    backend.set_vector_index("kb", True)
    cases = {
        "bucket < 50": "hnsw over-fetch (approximate, selectivity~0.500, candidates=40, rows=600)",
        "bucket < 8": "hnsw over-fetch (approximate, selectivity~0.080, candidates=250, rows=600)",
        "bucket < 7": "exact float32 scan + double rescore (selectivity~0.070 < 0.075, rows=600)",
        "bucket < 3": "exact float32 scan + double rescore (selectivity~0.030 < 0.075, rows=600)",
        "bucket < 1": "exact float32 scan + double rescore (selectivity~0.010 < 0.075, rows=600)",
        "bucket < 0": "exact float32 scan + double rescore (selectivity~0.000 < 0.075, rows=600)",
    }
    for where, expected in cases.items():
        plan = _similar(10, where=where)
        assert backend.explain_path(plan) == expected
        is_exact = expected.startswith("exact")
        assert ("array_cosine_distance" in backend.explain_sql(plan)) is not is_exact
        for q in _queries():
            hits = backend.query(plan, q)
            ex = exact_backend.query(plan, q)
            assert len(hits) == len(ex)  # never short
            if is_exact:
                assert hits == ex
    # The candidate count is capped, and a threshold above 1 turns over-fetch off.
    capped = _bucket_backend(cost_config=CostConfig(hnsw_overfetch_max_candidates=100))
    capped.set_vector_index("kb", True)
    assert "candidates=100," in str(capped.explain_path(_similar(10, where="bucket < 8")))
    off = _bucket_backend(cost_config=CostConfig(hnsw_overfetch_min_selectivity=1.5))
    off.set_vector_index("kb", True)
    assert str(off.explain_path(_similar(10, where="bucket < 50"))).startswith("hnsw filtered")


@needs_vss
def test_writes_redraw_the_selectivity_sample() -> None:
    backend = _bucket_backend()
    backend.set_vector_index("kb", True)
    plan = _similar(10, where="bucket < 1")
    assert str(backend.explain_path(plan)).startswith(
        "exact float32 scan + double rescore (selectivity~0.010"
    )
    backend.upsert_chunks(
        "kb",
        [
            ChunkRecord(f"c{i:04d}", f"d{i:04d}", "s.md", f"chunk {i}", vec, {"bucket": 0})
            for i, vec in enumerate(_vectors(300, seed=5))
        ],
    )
    assert backend.explain_path(plan) == (
        "hnsw over-fetch (approximate, selectivity~0.505, candidates=40, rows=600)"
    )
    delete = build_plan(parse("DELETE FROM kb WHERE bucket = 0"))
    assert isinstance(delete, DeletePlan)
    backend.delete_chunks(delete)
    assert str(backend.explain_path(plan)).startswith(
        "exact float32 scan + double rescore (selectivity~0.000"
    )


def _far_filter_case(
    fallback: str | None = None,
    *,
    extra_filter: str = "",
) -> tuple[DuckDBBackend, DuckDBBackend, SelectPlan, list[float], set[str]]:
    """Every row passes, but the filter keeps only rows far from the query: an unfiltered
    search over-fetching a few candidates finds none of them."""
    config = CostConfig(hnsw_overfetch_max_candidates=10)
    if fallback is not None:
        config = replace(config, hnsw_overfetch_fallback=fallback)
    backend = _bucket_backend(cost_config=config)
    exact_backend = _bucket_backend()
    backend.set_vector_index("kb", True)
    q = list(_vectors(600, seed=5)[0])
    near = {h.chunk_id for h in exact_backend.query(_similar(300), q)}
    where = "NOT chunk_id IN (" + ", ".join(f"'{c}'" for c in sorted(near)) + ")"
    plan = _similar(10, where=where + extra_filter)
    assert str(backend.explain_path(plan)).startswith("hnsw over-fetch")
    return backend, exact_backend, plan, q, near


def _count_filtered_searches(
    monkeypatch: pytest.MonkeyPatch, limit: int | None = None
) -> list[int]:
    """Count filtered-HNSW searches; with `limit`, also cap how many rows they return."""
    calls: list[int] = []
    real = duckdb_backend._ann_sql

    def spy(
        plan: SelectPlan, dim: int, with_filter: bool = True, **kw: object
    ) -> tuple[str, list[object]]:
        sql, params = real(plan, dim, with_filter=with_filter, **kw)  # type: ignore[arg-type]
        if with_filter:
            calls.append(1)
            if limit is not None:
                sql = f"SELECT * FROM ({sql}) LIMIT {limit}"
        return sql, params

    monkeypatch.setattr(duckdb_backend, "_ann_sql", spy)
    return calls


@needs_vss
def test_over_fetch_that_comes_up_short_reruns_with_filtered_hnsw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, exact_backend, plan, q, near = _far_filter_case("filtered")
    calls = _count_filtered_searches(monkeypatch)
    hits = backend.query(plan, q)
    assert len(calls) == 1  # one filtered-HNSW rerun, no exact rerun needed
    ex = exact_backend.query(plan, q)
    assert len(hits) == 10 and not {h.chunk_id for h in hits} & near
    exact_score = {h.chunk_id: h.score for h in backend_exact_all(exact_backend, q)}
    assert all(h.score == exact_score[h.chunk_id] for h in hits)  # exact scores
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len({h.chunk_id for h in hits} & {h.chunk_id for h in ex}) >= 9


@needs_vss
def test_a_short_over_fetch_defaults_to_exact_search(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, exact_backend, plan, q, _ = _far_filter_case()
    calls = _count_filtered_searches(monkeypatch)
    hits = backend.query(plan, q)
    assert calls == []
    assert hits == exact_backend.query(plan, q) and len(hits) == 10


@needs_vss
def test_short_multi_column_over_fetch_goes_directly_to_exact_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, exact, plan, q, _ = _far_filter_case("filtered", extra_filter=" AND bucket < 100")
    calls = _count_filtered_searches(monkeypatch)

    hits = backend.query(plan, q)

    assert not calls
    assert len(hits) == 10 and hits == exact.query(plan, q)


@needs_vss
def test_a_short_filtered_rerun_falls_back_to_exact_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, exact_backend, plan, q, _ = _far_filter_case("filtered")
    calls = _count_filtered_searches(monkeypatch, limit=3)  # the rerun finds only 3 rows
    hits = backend.query(plan, q)
    assert len(calls) == 1
    assert hits == exact_backend.query(plan, q) and len(hits) == 10  # never short


@needs_vss
def test_a_zero_query_vector_falls_back_to_exact_scan_order() -> None:
    backend = _backend()
    exact = backend.query(_similar(5), [0.0] * DIM)
    backend.set_vector_index("kb", True)
    assert backend.query(_similar(5), [0.0] * DIM) == exact


@needs_vss
def test_dropping_the_index_restores_exact_results() -> None:
    backend = _backend()
    q = _queries(1)[0]
    exact = backend.query(_similar(20), q)
    backend.set_vector_index("kb", True)
    assert backend.set_vector_index("kb", True) is False  # already on
    assert backend.set_vector_index("kb", False) is True
    assert backend.set_vector_index("kb", False) is False  # already off
    assert backend.explain_path(_similar(20)) == "single scan (rows=400 <= 500)"
    assert backend.query(_similar(20), q) == exact
    assert not backend.has_vector_index("kb")


@needs_vss
def test_writes_keep_the_index_in_sync() -> None:
    backend = _backend()
    backend.set_vector_index("kb", True)
    target = [5.0] * DIM

    # INGEST: a re-ingested document replaces its chunks, embeddings included.
    moved = ChunkRecord("c0001", "d000", "d000.md", "moved", tuple(target), {"category": "hr"})
    backend.upsert_chunks("kb", [moved])
    hits = backend.query(_similar(3), target)
    assert hits[0].chunk_id == "c0001" and hits[0].content == "moved"
    assert not {"c0000", "c0002", "c0003"} & set(_ids(backend.query(_similar(400), target)))

    # DELETE with a metadata filter: none of the deleted chunks can come back.
    backend.delete_chunks(
        DeletePlan("kb", _plan("SELECT * FROM kb WHERE category = 'eng'").metadata_filter)
    )
    for q in _queries():
        assert all(h.metadata["category"] == "hr" for h in backend.query(_similar(10), q))
    assert backend.explain_path(_similar(3)) == "hnsw (approximate, rows=199)"

    # A re-read document that produced no chunks (an emptied file) leaves the index too,
    # without a rebuild.
    backend.upsert_chunks("kb", [], replace_doc_ids=["d000"])
    assert "kb" in backend._vec_built
    assert "c0001" not in _ids(backend.query(_similar(400), target))

    # DELETE everything, then ingest again.
    backend.delete_chunks(DeletePlan("kb"))
    assert backend.query(_similar(3), target) == []
    backend.upsert_chunks("kb", [moved])
    assert _ids(backend.query(_similar(3), target)) == ["c0001"]


@needs_vss
def test_drop_collection_forgets_the_index() -> None:
    backend = _backend()
    backend.set_vector_index("kb", True)
    assert backend.drop_collection("kb")
    backend.upsert_chunks("kb", _chunks(20))
    assert not backend.has_vector_index("kb")
    path = backend.explain_path(_similar(3))
    assert path is None or not path.startswith("hnsw")


@needs_vss
def test_the_setting_survives_a_reopen_and_the_index_is_rebuilt(tmp_path: Path) -> None:
    db = str(tmp_path / "kb.duckdb")
    backend = _backend(db)
    backend.set_vector_index("kb", True)
    q = _queries(1)[0]
    before = backend.query(_similar(10), q)
    backend.close()

    reopened = DuckDBBackend(db)
    assert reopened.has_vector_index("kb")
    assert reopened.explain_path(_similar(10)) == "hnsw (approximate, rows=400)"
    after = _ids(reopened.query(_similar(10), q))
    # A rebuilt graph may differ (HNSW builds are not guaranteed to be deterministic).
    assert after[0] == before[0].chunk_id and len(set(after) & set(_ids(before))) >= 8
    # The index is never written to the file: a plain connection opens it without vss.
    reopened.close()
    plain = duckdb.connect(db)
    assert plain.execute('SELECT COUNT(*) FROM "col_kb"').fetchone() == (400,)
    plain.close()


@needs_vss
def test_an_empty_collection_can_be_indexed() -> None:
    backend = DuckDBBackend()
    backend.upsert_chunks("kb", [])
    assert backend.set_vector_index("kb", True)
    backend.upsert_chunks("kb", _chunks(10))  # the dimension is known only now
    assert backend.explain_path(_similar(3)) == "hnsw (approximate, rows=10)"
    assert len(backend.query(_similar(3), _queries(1)[0])) == 3


def test_a_missing_collection_is_an_error() -> None:
    with pytest.raises(KeyError, match="does not exist"):
        DuckDBBackend().set_vector_index("nope", True)


def test_without_vss_create_fails_and_an_existing_index_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend()

    def broken(self: DuckDBBackend) -> bool:
        self._vss_ok, self._vss_error = False, "IOException: offline"
        return False

    monkeypatch.setattr(DuckDBBackend, "_load_vss", broken)
    with pytest.raises(ValueError, match="vss extension.*offline"):
        backend.set_vector_index("kb", True)
    assert not backend.has_vector_index("kb")

    # A file whose index was turned on elsewhere: exact search, never an error.
    backend._conn.execute("UPDATE _ragsql_collections SET vector_index = TRUE")
    backend._cached_flags.clear()
    q = _queries(1)[0]
    assert backend.explain_path(_similar(5)) == "single scan (rows=400 <= 500)"
    assert backend.query(_similar(5), q) == _backend().query(_similar(5), q)
    assert backend.set_vector_index("kb", False) is True  # turning it off needs no vss


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "64"])
def test_cost_config_rejects_bad_ef_search(bad: object) -> None:
    with pytest.raises(ValueError, match="hnsw_ef_search"):
        CostConfig(hnsw_ef_search=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field", ["hnsw_overfetch_min_selectivity", "hnsw_filtered_min_selectivity"]
)
@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True, "0.05", None])
def test_cost_config_rejects_bad_selectivity_thresholds(field: str, bad: object) -> None:
    with pytest.raises(ValueError, match=field):
        CostConfig(**{field: bad})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["Filtered", "hnsw", "", None])
def test_cost_config_rejects_a_bad_overfetch_fallback(bad: object) -> None:
    with pytest.raises(ValueError, match="hnsw_overfetch_fallback"):
        CostConfig(hnsw_overfetch_fallback=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2000"])
def test_cost_config_rejects_bad_overfetch_cap(bad: object) -> None:
    with pytest.raises(ValueError, match="hnsw_overfetch_max_candidates"):
        CostConfig(hnsw_overfetch_max_candidates=bad)  # type: ignore[arg-type]


# --- engine and CLI ---------------------------------------------------------------------

EMB = MockEmbeddingProvider(dim=32)


def _engine() -> Engine:
    backend = DuckDBBackend()
    texts = [f"정기 회의 {i} 연차 이월 안내" if i % 3 == 0 else f"보안 점검 {i}" for i in range(60)]
    vecs = EMB.embed(texts)
    backend.upsert_chunks(
        "kb",
        [
            ChunkRecord(f"c{i:02d}", f"d{i}", f"d{i}.md", t, v)
            for i, (t, v) in enumerate(zip(texts, vecs, strict=True))
        ],
    )
    return Engine(backend=backend, embedder=EMB)


@needs_vss
def test_engine_statements_results_and_messages() -> None:
    engine = _engine()
    first = engine.execute("CREATE VECTOR INDEX ON kb")
    assert first == VectorIndexResult("kb", create=True, changed=True)
    assert "Created vector index on 'kb'" in format_result(first)
    again = engine.execute("CREATE VECTOR INDEX ON kb")
    assert format_result(again) == "Vector index on 'kb' already exists."
    res = engine.execute("SELECT chunk_id FROM kb WHERE content SIMILAR TO '연차' LIMIT 3")
    assert isinstance(res, QueryResult) and len(res.rows) == 3
    dropped = engine.execute("DROP VECTOR INDEX ON kb")
    assert "vector search is exact again" in format_result(dropped)
    assert format_result(engine.execute("DROP VECTOR INDEX ON kb")) == (
        "Collection 'kb' has no vector index."
    )
    with pytest.raises(KeyError):
        engine.execute("CREATE VECTOR INDEX ON missing")


@needs_vss
def test_explain_shows_the_step_and_does_not_run_it() -> None:
    engine = _engine()
    res = engine.execute("EXPLAIN CREATE VECTOR INDEX ON kb")
    assert isinstance(res, ExplainResult)
    assert [(s.name, s.detail) for s in res.steps] == [("CreateVectorIndex", "collection=kb")]
    assert not engine.backend.has_vector_index("kb")  # type: ignore[attr-defined]
    res = engine.execute("EXPLAIN ANALYZE CREATE VECTOR INDEX ON kb")
    assert isinstance(res, ExplainResult) and res.steps[0].duration_ms is not None
    assert engine.backend.has_vector_index("kb")  # type: ignore[attr-defined]
    search = engine.execute("EXPLAIN SELECT * FROM kb WHERE content SIMILAR TO '연차' LIMIT 3")
    assert isinstance(search, ExplainResult)
    assert search.backend_path == "hnsw (approximate, rows=60)"
    assert "Backend path:  hnsw (approximate, rows=60)" in format_result(search)
    drop = engine.execute("EXPLAIN DROP VECTOR INDEX ON kb")
    assert isinstance(drop, ExplainResult) and drop.steps[0].name == "DropVectorIndex"


@needs_vss
def test_index_changes_drop_cached_results() -> None:
    engine = _engine()
    sql = "SELECT chunk_id FROM kb WHERE content SIMILAR TO '연차' LIMIT 3"
    engine.execute(sql)
    calls: list[str] = []
    original = engine._cache.invalidate_collection
    engine._cache.invalidate_collection = lambda c: (calls.append(c), original(c))[1]  # type: ignore[method-assign]
    engine.execute("CREATE VECTOR INDEX ON kb")
    engine.execute("DROP VECTOR INDEX ON kb")
    assert calls == ["kb", "kb"]


def test_a_backend_without_vector_indexes_is_a_plan_error() -> None:
    inner = DuckDBBackend()
    inner.upsert_chunks("kb", [])

    class NoIndex:
        def __getattr__(self, name: str) -> object:
            if name == "set_vector_index":
                raise AttributeError(name)
            return getattr(inner, name)

    engine = Engine(backend=NoIndex(), embedder=EMB)  # type: ignore[arg-type]
    with pytest.raises(PlanError, match="does not support vector indexes"):
        engine.execute("CREATE VECTOR INDEX ON kb")


# --- rescore lookup (#98) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_ids", "form"),
    [
        (1, "list_contains"),
        (50, "list_contains"),
        (51, "list_contains"),
        (duckdb_backend._RESCORE_LIST_LOOKUP_MAX, "list_contains"),
        (duckdb_backend._RESCORE_LIST_LOOKUP_MAX + 1, "unnest"),
    ],
)
def test_the_rescore_lookup_depends_on_the_id_count(n_ids: int, form: str) -> None:
    assert form in duckdb_backend._rescore_id_filter(n_ids)


@needs_vss
@pytest.mark.parametrize("storage", ["memory", "file"])
@pytest.mark.parametrize(
    "where",
    ["", "category = 'hr'"],  # plain HNSW and, with a 50% filter, over-fetch
)
def test_both_rescore_lookups_return_identical_results(
    storage: str, where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same rows, scores and tie order on either side of 50 ids and of the cutoff."""
    path = str(tmp_path / "kb.duckdb") if storage == "file" else ":memory:"
    backend = _backend(path, n=600)
    if storage == "file":  # an existing file, written before the change, reopened
        backend.close()
        backend = DuckDBBackend(path)
    backend.set_vector_index("kb", True)
    for k in (10, 50, 51, 120):
        plan = _similar(k, where=where)
        assert backend.explain_path(plan) is not None
        for q in _queries(3):
            monkeypatch.setattr(duckdb_backend, "_RESCORE_LIST_LOOKUP_MAX", 1000)
            by_list = backend.query(plan, q)
            monkeypatch.setattr(duckdb_backend, "_RESCORE_LIST_LOOKUP_MAX", 0)
            by_unnest = backend.query(plan, q)
            assert len(by_list) == k
            assert [(h.chunk_id, h.score, h.content) for h in by_list] == [
                (h.chunk_id, h.score, h.content) for h in by_unnest
            ]


@needs_vss
def test_tied_scores_keep_insertion_order_after_the_rescore() -> None:
    """Duplicate vectors tie exactly: whichever of them HNSW returns (that part is
    approximate), the rescore orders them by rowid, as exact search does."""
    vec = tuple(float(i % 3) for i in range(DIM))
    chunks = [ChunkRecord(f"t{i:03d}", f"t{i:03d}", "t.md", f"tie {i}", vec) for i in range(80)]
    backend = DuckDBBackend()
    backend.upsert_chunks("kb", _chunks(200) + chunks)
    assert [h.chunk_id for h in backend.query(_similar(60), list(vec))] == [
        f"t{i:03d}" for i in range(60)
    ]
    backend.set_vector_index("kb", True)
    hits = backend.query(_similar(60), list(vec))
    ids = [h.chunk_id for h in hits]
    assert len(ids) == 60 and all(i.startswith("t") for i in ids)
    assert ids == sorted(ids)  # insertion (rowid) order among equal scores
    assert len({h.score for h in hits}) == 1


# --- FLOAT exact scan (#72) ----------------------------------------------------------------


def _narrow_chunks(n: int = 2000, seed: int = 11) -> list[ChunkRecord]:
    """Random vectors; bucket 0 (1% of rows) gets a hard mix next to the query `_TIE_Q`:
    a 30-row tie group, near-ties FLOAT cannot tell apart, zero vectors, and rows that
    score below zero (so the zero vectors' score 0 can make the top k)."""
    rng = random.Random(seed)
    chunks = []
    for i in range(n):
        vec = tuple(rng.gauss(0, 1) for _ in range(DIM))
        chunks.append(
            ChunkRecord(f"r{i:05d}", f"r{i:05d}", "r.md", f"row {i}", vec, {"b": i % 100})
        )
    special = [_TIE_Q] * 30  # exact duplicates of the query: one tie group of 30
    for j in range(12):  # near-ties: 1e-12 apart, identical once cast to FLOAT
        special.append(tuple(x + (j + 1) * 1e-12 * (d == 0) for d, x in enumerate(_TIE_Q)))
    special += [tuple(0.0 for _ in range(DIM))] * 3  # zero vectors: score NaN -> 0
    special += [tuple(-x for x in _TIE_Q)] * 5  # opposite: score -1
    for j, vec in enumerate(special):
        chunks.append(ChunkRecord(f"s{j:03d}", f"s{j:03d}", "s.md", f"special {j}", vec, {"b": 0}))
    # Inversions: 1e-6 jitter around the query, where FLOAT ranks the rows differently from
    # DOUBLE and exact-top-k rows score up to ~2e-7 below the k-th FLOAT score.
    for j in range(150):
        vec = tuple(x + 1e-6 * rng.gauss(0, 1) for x in _TIE_Q)
        chunks.append(ChunkRecord(f"p{j:03d}", f"p{j:03d}", "p.md", f"jitter {j}", vec, {"b": 0}))
    rng.shuffle(chunks)  # ties must come back in insertion (rowid) order, not id order
    return chunks


_TIE_Q = tuple(float(d % 4) - 1.5 for d in range(DIM))


def _narrow_pair(path: str = ":memory:", **config: object) -> tuple[DuckDBBackend, DuckDBBackend]:
    """(indexed backend with the FLOAT scan, DOUBLE exact backend) over the same rows."""
    chunks = _narrow_chunks()
    # Route every filter here to the exact path, whatever its selectivity.
    config = {"hnsw_overfetch_min_selectivity": 2, "hnsw_filtered_min_selectivity": 2, **config}
    fast = DuckDBBackend(path, cost_config=CostConfig(**config))  # type: ignore[arg-type]
    fast.upsert_chunks("kb", chunks)
    fast.set_vector_index("kb", True)
    exact = DuckDBBackend()
    exact.upsert_chunks("kb", chunks)
    return fast, exact


@needs_vss
@pytest.mark.parametrize("k", [1, 10, 29, 30, 31, 45, 60])
@pytest.mark.parametrize(
    "where",
    [
        "b = 0",
        "b = 0 AND source = 's.md'",
        "b = 0 AND source = 'r.md'",
        "source = 'p.md'",
        "b IN (0, 1)",
    ],
)
def test_float_scan_matches_double_exact_search(k: int, where: str) -> None:
    fast, exact = _narrow_pair()
    plan = _similar(k, where=where)
    assert str(fast.explain_path(plan)).startswith("exact float32 scan + double rescore")
    for q in [list(_TIE_Q), [-x for x in _TIE_Q], *_queries(5)]:
        hits = fast.query(plan, q)
        assert len(hits) == min(k, len(exact.query(_similar(1000, where=where), q)))
        assert hits == exact.query(plan, q)  # same rows, scores, order and content


@needs_vss
def test_float_scan_returns_every_match_when_fewer_than_k() -> None:
    fast, exact = _narrow_pair()
    plan = _similar(80, where="b = 0 AND source = 's.md'")  # 50 rows match
    hits = fast.query(plan, list(_TIE_Q))
    assert len(hits) == 50 and hits == exact.query(plan, list(_TIE_Q))
    none = _similar(10, where="b = 0 AND source = 'nowhere'")
    assert fast.query(none, list(_TIE_Q)) == [] == exact.query(none, list(_TIE_Q))


@needs_vss
def test_float_scan_keeps_ties_in_rowid_order_and_zero_vectors_at_score_0() -> None:
    fast, _ = _narrow_pair()
    q = [-x for x in _TIE_Q]  # the 5 opposite rows score 1; everything else in s.md <= 0
    hits = fast.query(_similar(12, where="b = 0 AND source = 's.md'"), q)
    assert [h.score for h in hits[:5]] == [pytest.approx(1.0)] * 5
    zero = [h for h in hits if h.content.startswith("special") and h.score == 0.0]
    assert len(zero) == 3  # NaN scores count as 0, as on the exact path
    ties = fast.query(_similar(30, where="b = 0 AND source = 's.md'"), list(_TIE_Q))
    tied = [h for h in ties if h.score == ties[0].score]
    rowids = dict(
        fast._conn.execute(
            'SELECT chunk_id, rowid FROM "col_kb" WHERE source = ?', ["s.md"]
        ).fetchall()
    )
    assert [rowids[h.chunk_id] for h in tied] == sorted(rowids[h.chunk_id] for h in tied)


@needs_vss
def test_float_scan_on_a_reopened_file(tmp_path: Path) -> None:
    db = str(tmp_path / "kb.duckdb")
    fast, exact = _narrow_pair(db)
    fast.close()
    # Written before this run and opened without migration.
    reopened = DuckDBBackend(
        db,
        cost_config=CostConfig(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=2),
    )
    plan = _similar(30, where="b = 0")
    assert str(reopened.explain_path(plan)).startswith("exact float32 scan")
    assert reopened.query(plan, list(_TIE_Q)) == exact.query(plan, list(_TIE_Q))


@needs_vss
def test_the_float_scan_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    fast, exact = _narrow_pair(hnsw_float_exact_scan=False)
    calls: list[int] = []
    real = duckdb_backend._float_exact_sql
    monkeypatch.setattr(
        duckdb_backend, "_float_exact_sql", lambda *a, **kw: calls.append(1) or real(*a, **kw)
    )
    plan = _similar(10, where="b = 0")
    assert str(fast.explain_path(plan)).startswith("exact (selectivity~0.0")
    assert fast.query(plan, list(_TIE_Q)) == exact.query(plan, list(_TIE_Q))
    assert calls == []


@needs_vss
def test_a_short_index_search_reruns_with_the_float_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, exact_backend, plan, q, _ = _far_filter_case("filtered")
    filtered_calls = _count_filtered_searches(monkeypatch, limit=3)
    calls: list[int] = []
    real = duckdb_backend._float_exact_sql
    monkeypatch.setattr(
        duckdb_backend, "_float_exact_sql", lambda *a, **kw: calls.append(1) or real(*a, **kw)
    )
    assert backend.query(plan, q) == exact_backend.query(plan, q)
    assert filtered_calls == [1]
    assert calls == [1]


def test_float_scan_margin_scales_with_the_dimension() -> None:
    assert duckdb_backend._float_scan_margin(768) == pytest.approx(7.32e-4, rel=1e-2)
    assert duckdb_backend._float_scan_margin(1536) == 2 * duckdb_backend._float_scan_margin(768)


@pytest.mark.parametrize("bad", [1, 0, "yes", None])
def test_cost_config_rejects_a_non_bool_float_scan_flag(bad: object) -> None:
    with pytest.raises(ValueError, match="hnsw_float_exact_scan"):
        CostConfig(hnsw_float_exact_scan=bad)  # type: ignore[arg-type]


# --- typed filter columns (#70) ------------------------------------------------------------


def _mixed_chunks(n: int = 900) -> list[ChunkRecord]:
    """`v` is mostly a number but also a string, a bool, null, NaN or missing; `w` is mostly
    a string; `t` mostly a bool; `odd key` cannot be filtered on."""
    rng = random.Random(70)
    out = []
    for i, vec in enumerate(_vectors(n, seed=70)):
        r = rng.random()
        meta: dict[str, object] = {"odd key": i}
        if r < 0.6:
            meta["v"] = rng.choice([1, 2, 3, 2.5, -1, 10**18])
        elif r < 0.7:
            meta["v"] = rng.choice(["a", "b", "three", "A"])
        elif r < 0.75:
            meta["v"] = rng.random() < 0.5
        elif r < 0.8:
            meta["v"] = None
        elif r < 0.82:
            meta["v"] = float("nan")
        if rng.random() < 0.8:
            meta["w"] = rng.choice(["x", "y", "X", "xy"]) if rng.random() < 0.9 else 7
        if rng.random() < 0.6:
            meta["t"] = rng.random() < 0.5 if rng.random() < 0.9 else "true"
        out.append(ChunkRecord(f"m{i:04d}", f"m{i:04d}", "m.md", f"mixed {i}", vec, meta))
    return out


MIXED_FILTERS = [
    "v = 3",
    "v > 2",
    "v <= 2.5",
    "v != 1",
    "v = 'three'",
    "v > 'a'",
    "v = TRUE",
    "v IN (1, 'a', TRUE)",
    "v LIKE 'th%'",
    "v NOT LIKE 'a%'",
    "NOT v = 3",
    "NOT v > 2",
    "v IS NULL",
    "v IS NOT NULL",
    "(v > 2 OR w = 'x')",
    "w = 'x' AND NOT t = TRUE",
    "w != 'x'",
    "w = 7",
    "w LIKE 'x%'",
    "t = FALSE",
    "t = 'true'",
    "NOT (v = 3 OR t = TRUE)",
]


def _truth(backend: DuckDBBackend, where: str, typed: bool) -> set[str]:
    """The rows of the shadow table the compiled filter keeps."""
    plan = _similar(10, where=where)
    assert plan.metadata_filter is not None
    clause, params = duckdb_backend._compile_predicate(
        plan.metadata_filter, backend._typed("kb") if typed else None
    )
    rows = backend._conn.execute(
        f"SELECT chunk_id FROM {duckdb_backend._vec_table('kb')} WHERE {clause}", params
    ).fetchall()
    return {r[0] for r in rows}


def _mixed_backend(path: str = ":memory:", **config: object) -> DuckDBBackend:
    backend = DuckDBBackend(path, cost_config=CostConfig(**config))  # type: ignore[arg-type]
    backend.upsert_chunks("kb", _mixed_chunks())
    backend.set_vector_index("kb", True)
    assert backend._ensure_shadow("kb")
    return backend


@needs_vss
def test_typed_columns_are_chosen_from_the_metadata() -> None:
    backend = _mixed_backend()
    typed = backend._typed("kb")
    assert {k: kind for k, (_, kind) in typed.items()} == {"v": "num", "w": "str", "t": "bool"}
    assert "odd key" not in typed  # not a name a filter can use
    assert _mixed_backend(hnsw_typed_filter_keys=1)._typed("kb").keys() == {"v"}  # most present
    assert _mixed_backend(hnsw_typed_filter_keys=0)._typed("kb") == {}


@needs_vss
@pytest.mark.parametrize("where", MIXED_FILTERS + FILTERS)
def test_typed_filters_keep_the_json_semantics(where: str) -> None:
    """Missing, null, NaN and wrong-type rows fail exactly as with the JSON predicate."""
    backend = _mixed_backend()
    if "category" in where or "year" in where or "flag" in where or "x IS" in where:
        backend = DuckDBBackend()
        backend.upsert_chunks("kb", _rich_chunks())
        backend.set_vector_index("kb", True)
        backend._ensure_shadow("kb")
    assert _truth(backend, where, typed=True) == _truth(backend, where, typed=False)


def _uses_hnsw_scan(backend: DuckDBBackend, sql: str, params: list[object]) -> bool:
    explained = backend._conn.execute("EXPLAIN " + sql, params).fetchall()
    return "Hnsw Index Scan" in "".join(str(r[1]) for r in explained)


@needs_vss
def test_typed_filters_are_used_and_keep_the_index_scan() -> None:
    q = _queries(1)[0]
    filtered = _mixed_backend(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=0)
    typed = filtered._typed("kb")
    # Filtered HNSW: one typed column keeps DuckDB's filtered index scan...
    one = _similar(10, where="(v > 2 OR v = -1)")
    sql, params = duckdb_backend._ann_sql(one, DIM, typed=typed)
    assert "_m0" in sql and "json_type" not in sql
    assert _uses_hnsw_scan(filtered, sql, [*params, q, 10])
    # Over-fetch filters the index's candidates, so any number of typed columns is fine.
    overfetch = _mixed_backend(hnsw_overfetch_min_selectivity=0)
    two = _similar(10, where="v > 2 AND w = 'x'")
    sql, params = duckdb_backend._overfetch_sql(two, DIM, typed=overfetch._typed("kb"))
    assert "_m0" in sql and "_m1" in sql and "json_type" not in sql
    assert _uses_hnsw_scan(overfetch, sql, [q, 100, *params, q, 10])
    assert overfetch.explain_sql(two) == sql
    # A value of another type class than the column, or IS NULL, keeps the JSON predicate.
    assert "json_type" in overfetch.explain_sql(_similar(10, where="v = 'three'"))
    assert "json_type" in overfetch.explain_sql(_similar(10, where="v IS NULL"))


@needs_vss
@pytest.mark.parametrize(
    "where",
    [
        "v > 2 AND w = 'x'",
        "v > 2 AND w = 'x' AND t = TRUE",
        "source = 'm.md' AND v > 2",
        "(doc_id LIKE 'm00%' OR NOT v = 3)",
    ],
)
def test_multi_column_filters_skip_the_filtered_hnsw_path(where: str) -> None:
    backend = _mixed_backend(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=0)
    exact = DuckDBBackend()
    exact.upsert_chunks("kb", _mixed_chunks())
    plan = _similar(10, where=where)

    assert str(backend.explain_path(plan)).startswith(
        "exact float32 scan + double rescore (filter reads multiple columns, selectivity~"
    )
    assert "array_cosine_similarity" in backend.explain_sql(plan)
    for q in _queries(3):
        assert backend.query(plan, q) == exact.query(plan, q)


@needs_vss
def test_constant_builtin_predicate_keeps_a_single_column_filter_on_the_index() -> None:
    backend = _mixed_backend(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=0)
    plan = _similar(10, where="source IS NOT NULL AND v > 2")
    sql, params = duckdb_backend._ann_sql(plan, DIM, typed=backend._typed("kb"))

    assert str(backend.explain_path(plan)).startswith("hnsw filtered ")
    assert _uses_hnsw_scan(backend, sql, [*params, _queries(1)[0], 10])


@needs_vss
@pytest.mark.parametrize("where", ["v = 3", "v > 2 AND w = 'x'", "v = 'three'", "t = FALSE"])
def test_the_exact_path_with_typed_filters_matches_double_exact_search(where: str) -> None:
    fast = _mixed_backend(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=2)
    exact = DuckDBBackend()
    exact.upsert_chunks("kb", _mixed_chunks())
    plan = _similar(15, where=where)
    assert str(fast.explain_path(plan)).startswith("exact float32 scan")
    for q in _queries(5):
        assert fast.query(plan, q) == exact.query(plan, q)


@needs_vss
def test_writes_keep_the_typed_columns_in_sync() -> None:
    backend = _mixed_backend()
    assert backend._typed("kb")["v"][1] == "num"
    # New rows where `v` is a string, a number or missing; then a delete.
    backend.upsert_chunks(
        "kb",
        [
            ChunkRecord("n1", "n1", "n.md", "new 1", _vectors(1, seed=1)[0], {"v": "three"}),
            ChunkRecord("n2", "n2", "n.md", "new 2", _vectors(1, seed=2)[0], {"v": 3}),
            ChunkRecord("n3", "n3", "n.md", "new 3", _vectors(1, seed=3)[0], {}),
        ],
    )
    for where in ("v = 3", "v = 'three'", "v IS NULL", "NOT v > 2"):
        typed = _truth(backend, where, typed=True)
        assert typed == _truth(backend, where, typed=False)
    assert "n2" in _truth(backend, "v = 3", typed=True)
    assert "n1" in _truth(backend, "v = 'three'", typed=True)
    delete = build_plan(parse("DELETE FROM kb WHERE v = 3"))
    assert isinstance(delete, DeletePlan)
    backend.delete_chunks(delete)
    assert _truth(backend, "v = 3", typed=True) == set()
    assert _truth(backend, "v > 2", typed=True) == _truth(backend, "v > 2", typed=False)


@needs_vss
def test_typed_columns_are_rebuilt_for_a_reopened_file(tmp_path: Path) -> None:
    db = str(tmp_path / "kb.duckdb")
    _mixed_backend(db).close()
    reopened = DuckDBBackend(db)  # no migration: the typed columns live only in memory
    assert reopened._typed("kb") == {}
    reopened._ensure_shadow("kb")
    assert set(reopened._typed("kb")) == {"v", "w", "t"}
    assert _truth(reopened, "v > 2", typed=True) == _truth(reopened, "v > 2", typed=False)
    reopened.close()
    plain = duckdb.connect(db)  # the file has no new tables or columns
    columns = [r[0] for r in plain.execute("DESCRIBE col_kb").fetchall()]
    assert not any(c.startswith("_m") for c in columns)
    plain.close()


@pytest.mark.parametrize("bad", [-1, 1.5, True, "16", None])
def test_cost_config_rejects_a_bad_typed_key_count(bad: object) -> None:
    with pytest.raises(ValueError, match="hnsw_typed_filter_keys"):
        CostConfig(hnsw_typed_filter_keys=bad)  # type: ignore[arg-type]


@needs_vss
@pytest.mark.parametrize("rejected_count", [4, 180])
def test_indexed_semantic_exclusion_shortfall_runs_exact_scan(rejected_count):
    from contextlib import closing

    with closing(Engine()) as engine:
        # The positive query ranks the excluded vectors ahead of all eligible vectors.
        # With 180 copies, the first 100 ANN candidates cannot fill the requested three hits.
        records = [
            ChunkRecord(f"neg{i}", f"n{i}", "na.md", "negative", (0.995, 0.1))
            for i in range(rejected_count)
        ]
        # The DOUBLE margin is positive by less than one FLOAT32 ulp.
        boundary_y = 0.99 * ((0.995**2 + 0.1**2) ** 0.5 - 0.995) / 0.1 - 1e-9
        records += [
            ChunkRecord("boundary", "b", "b.md", "nearly tied", (0.99, boundary_y)),
            ChunkRecord("left", "l", "c.md", "allowed", (0.8, -0.6)),
            ChunkRecord("right", "r", "d.md", "allowed", (0.6, -0.8)),
        ]
        engine.backend.upsert_chunks("kb", records)
        sql = (
            "SELECT chunk_id, SCORE() FROM kb WHERE content SIMILAR TO 'q' "
            "AND content NOT SIMILAR TO 'neg' LIMIT 3"
        )
        vectors = {"q": (1.0, 0.0), "neg": (0.995, 0.1)}

        class FixedVectors:
            def embed(self, texts, *, model=None):
                return [vectors[t] for t in texts]

        engine.embedder = FixedVectors()
        exact = engine.execute(sql)
        assert [row["chunk_id"] for row in exact.rows] == ["boundary", "left", "right"]
        engine.execute("CREATE VECTOR INDEX ON kb")
        analyzed = engine.execute("EXPLAIN ANALYZE " + sql, debug=True)
        assert analyzed.result.rows == exact.rows
        step = next(step for step in analyzed.steps if step.name == "BackendRetrieval")
        assert ("FLOAT32 exact fallback" in step.detail) == (rejected_count > 100)
        assert all(d.semantic_margin > 0 for d in analyzed.result.score_details)
