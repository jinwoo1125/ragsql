"""Scale benchmark: upsert and retrieval latency at 1k / 10k / 50k chunks, plus a profile.

Runs fully offline and deterministically with the mock providers:

    uv run python benchmarks/run_scale.py
    uv run python benchmarks/run_scale.py --sizes 1000,5000 --repeats 2 --no-profile

The corpus comes from `run_eval._build_corpus` (10 target docs + distractors over 5
categories). Every query runs with `optimize=False`, so the semantic cache never hits and
a metadata filter is applied as a *postfilter* (all rows are fetched, then filtered in
Python), which is also how the probe in #24 was measured. A backend-only prefilter run
(optimizer plan, no cache layer) is reported separately for comparison.
"""

from __future__ import annotations

import argparse
import cProfile
import math
import os
import platform
import pstats
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import duckdb
from run_eval import CATEGORIES, EVAL_CASES, EvalCase, _build_corpus

from ragsql import Engine, QueryResult
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.parser import parse
from ragsql.planner import SelectPlan, build_plan
from ragsql.providers import MockEmbeddingProvider, MockRerankerProvider

SEARCH_KINDS: list[tuple[str, str]] = [
    ("SIMILAR TO", "content SIMILAR TO '{q}'"),
    ("KEYWORD MATCH", "content KEYWORD MATCH '{q}'"),
    ("HYBRID MATCH", "content HYBRID MATCH '{q}' (vector_weight = 0.6, bm25_weight = 0.4)"),
]

# Matches every distractor chunk, so BM25 has to score (almost) the whole collection.
COMMON_QUERY = "정기 회의 일정 공유"

# Profile buckets: cumulative time of these (non-nested) call subtrees.
_BUCKETS: list[tuple[str, Callable[[str, str], bool]]] = [
    ("parse+plan", lambda f, n: n in ("parse", "build_plan") and "ragsql" in f),
    ("query embed", lambda f, n: n == "embed" and "mock" in f),
    ("DuckDB fetch", lambda f, n: n.startswith("_duckdb_")),
    ("result build", lambda f, n: n == "_row_to_hit" or (n == "replace" and "dataclasses" in f)),
    ("postfilter", lambda f, n: n == "_matches_predicate_in_memory"),
    # Postings path: its lookup query is subtracted below and counted as DuckDB fetch.
    ("BM25 (Python)", lambda f, n: n in ("_bm25_scores", "_bm25_scores_from_postings")),
    ("normalize", lambda f, n: n == "_normalize_scores"),
    (
        "sort/top-k",
        lambda f, n: n == "nlargest" or (f == "~" and ("'sort' of 'list'" in n or "sorted" in n)),
    ),
    # Self time of DuckDBBackend.query(): CPython 3.12 inlines its list comprehensions
    # (cosine-score list, hybrid fusion), so they have no frame of their own.
    # (_query_late: the keyword/hybrid late-materialization path, same idea.)
    ("query() self", lambda f, n: n in ("query", "_query_late") and f.endswith("duckdb.py")),
]


class _ProfiledConn:
    """Thin Python proxy over the DuckDB connection, used only while profiling.

    DuckDB's pybind11 methods do not show up in cProfile, so their time would be folded
    into the caller's self time; named Python wrappers make the fetch cost visible.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self._conn = conn

    def _duckdb_execute(self, *args: Any) -> _ProfiledConn:
        self._conn.execute(*args)
        return self

    def _duckdb_fetchall(self) -> list[Any]:
        return self._conn.fetchall()

    def _duckdb_fetchone(self) -> Any:
        return self._conn.fetchone()

    execute = _duckdb_execute
    fetchall = _duckdb_fetchall
    fetchone = _duckdb_fetchone


def _machine_line() -> str:
    cpu = platform.processor() or platform.machine()
    ram_bytes = 0
    if sys.platform == "darwin":
        try:
            cpu = (
                subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                or cpu
            )
            ram_bytes = int(
                subprocess.run(
                    ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
                ).stdout
            )
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        ram_bytes = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError):
            pass
    ram = f"{ram_bytes / 2**30:.0f} GB" if ram_bytes else "unknown"
    return (
        f"Machine: CPU {cpu} ({os.cpu_count()} cores) | RAM {ram} | "
        f"Python {platform.python_version()} | DuckDB {duckdb.__version__} | "
        f"{platform.system()} {platform.release()}"
    )


def _distractors_for(size: int) -> int:
    # _build_corpus yields 10 targets + distractors_per_cat * 5 categories.
    return max(0, round((size - 10) / len(CATEGORIES)))


def _sql(kind_tmpl: str, case: EvalCase, *, filtered: bool, limit: int) -> str:
    where = kind_tmpl.format(q=case.query)
    if filtered:
        where = f"category = '{case.category}' AND {where}"
    return f"SELECT doc_id, SCORE() AS score FROM bench WHERE {where} LIMIT {limit}"


def _p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]  # nearest rank, as run_eval


def _measure(engine: Engine, sqls: list[str]) -> tuple[float, float]:
    latencies: list[float] = []
    for sql in sqls:
        t0 = time.perf_counter()
        res = engine.execute(sql, optimize=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        assert isinstance(res, QueryResult) and not res.cache_hit
    return statistics.mean(latencies), _p95(latencies)


def _measure_backend_prefilter(
    backend: DuckDBBackend, embedder: MockEmbeddingProvider, sqls: list[str]
) -> tuple[float, float]:
    """Backend-only latency with the optimizer's prefilter plan (no parse/embed/cache)."""
    latencies: list[float] = []
    for sql in sqls:
        plan = build_plan(parse(sql), optimize=True)
        assert isinstance(plan, SelectPlan) and plan.filter_mode == "prefilter"
        assert plan.search is not None
        emb = embedder.embed([plan.search.query])[0] if plan.search.kind != "keyword" else None
        t0 = time.perf_counter()
        backend.query(plan, query_embedding=emb)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(latencies), _p95(latencies)


def _measure_vector_index(
    backend: DuckDBBackend, embedder: MockEmbeddingProvider, limit: int, repeats: int
) -> str | None:
    """CREATE VECTOR INDEX (#12): build time, exact vs HNSW latency and recall@limit.

    The mock embedder's sparse hash vectors are a hard case for HNSW (most pairs have cosine
    0, so the graph has little to follow); real embeddings score much higher.

    Backend only, unfiltered `SIMILAR TO` (filtered searches with real embeddings are in
    `run_vector_index.py`). Returns a table row, or None when DuckDB's vss extension cannot
    be loaded. Leaves the index off.
    """
    plans = [
        build_plan(parse(f"SELECT * FROM bench WHERE content SIMILAR TO '{c.query}' LIMIT {limit}"))
        for c in EVAL_CASES
    ]
    embs = [embedder.embed([c.query])[0] for c in EVAL_CASES]

    def run() -> tuple[float, list[list[float]]]:
        latencies: list[float] = []
        found: list[list[float]] = []
        for _ in range(repeats):
            found = []
            for plan, emb in zip(plans, embs, strict=True):
                assert isinstance(plan, SelectPlan)
                t0 = time.perf_counter()
                hits = backend.query(plan, query_embedding=emb)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                found.append([h.score for h in hits])
        return statistics.mean(latencies), found

    exact_ms, exact = run()
    t0 = time.perf_counter()
    try:
        backend.set_vector_index("bench", True)
    except ValueError:
        return None
    build_s = time.perf_counter() - t0
    hnsw_ms, approx = run()
    backend.set_vector_index("bench", False)
    # Tie-aware: a hit counts if it scores at least the exact k-th score. The mock embedder
    # gives hundreds of rows the same score, so comparing chunk_ids would mostly measure
    # which tied rows each path happened to pick.
    recall = statistics.mean(
        sum(score >= e[-1] - 1e-12 for score in a) / len(e) if e else 1.0
        for a, e in zip(approx, exact, strict=True)
    )

    n = backend._row_count("bench") or 0
    return f"| {n:,} | {build_s:.2f} s | {exact_ms:.2f} ms | {hnsw_ms:.2f} ms | {recall:.3f} |"


def _profile(engine: Engine, backend: DuckDBBackend, sql: str) -> tuple[float, dict[str, float]]:
    real_conn = backend._conn
    backend._conn = _ProfiledConn(real_conn)  # type: ignore[assignment]
    prof = cProfile.Profile()
    try:
        prof.enable()
        res = engine.execute(sql, optimize=False)
        prof.disable()
    finally:
        backend._conn = real_conn
    assert isinstance(res, QueryResult) and not res.cache_hit
    stats = pstats.Stats(prof)
    # cProfile's tottimes do not always add up to a parent's cumulative time, so the
    # denominator is Engine.execute's cumulative time, not stats.total_tt.
    total = 0.0
    buckets = dict.fromkeys([name for name, _ in _BUCKETS], 0.0)
    raw: dict[Any, Any] = stats.stats  # type: ignore[attr-defined]
    for (filename, _line, func), (_cc, _nc, tt, ct, _callers) in raw.items():
        if func == "execute" and filename.endswith("engine.py"):
            total = max(total, ct)
        for name, match in _BUCKETS:
            if match(filename, func):
                # The bucketed subtrees are disjoint, so cumulative time does not double
                # count, except query(), which contains the others: use its self time.
                buckets[name] += tt if name == "query() self" else ct
                break
    postings_fetch = sum(
        v[3] for (f, _l, n), v in raw.items() if n == "fetch_postings" and f.endswith("duckdb.py")
    )
    buckets["BM25 (Python)"] -= postings_fetch  # its _duckdb_* calls are already counted
    buckets["other"] = max(0.0, total - sum(buckets.values()))
    return total * 1000.0, {k: v * 1000.0 for k, v in buckets.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAGSQL scale benchmark (offline, mock).")
    parser.add_argument("--sizes", default="1000,10000,50000", help="Comma-separated chunk counts.")
    parser.add_argument(
        "--repeats", type=int, default=3, help="Passes over the 10 queries per cell (default 3)."
    )
    parser.add_argument("--limit", type=int, default=20, help="LIMIT per query (default 20).")
    parser.add_argument(
        "--no-profile", action="store_true", help="Skip the cProfile breakdown at the largest size."
    )
    args = parser.parse_args(argv)
    try:
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    except ValueError:
        parser.error("--sizes must be comma-separated integers")
    if not sizes or min(sizes) < 10:
        parser.error("--sizes needs at least one size >= 10")
    if args.repeats < 1 or args.limit < 1:
        parser.error("--repeats and --limit must be >= 1")

    print(_machine_line())
    n_samples = len(EVAL_CASES) * args.repeats
    print(
        f"Mock embedder & reranker, offline | optimize=False (no cache hits; filter = "
        f"postfilter) | LIMIT {args.limit} | {n_samples} queries per cell "
        f"({len(EVAL_CASES)} queries x {args.repeats}) | filter: category = <query's category> "
        f"(~1/{len(CATEGORIES)} of rows)"
    )

    embedder = MockEmbeddingProvider()
    reranker = MockRerankerProvider()
    upsert_rows: list[str] = []
    query_rows: list[str] = []
    prefilter_rows: list[str] = []
    common_rows: list[str] = []
    index_rows: list[str] = []
    largest: tuple[int, Engine, DuckDBBackend] | None = None

    for size in sorted(sizes):
        t0 = time.perf_counter()
        chunks: list[ChunkRecord] = _build_corpus(embedder, _distractors_for(size))
        embed_s = time.perf_counter() - t0
        backend = DuckDBBackend()
        t0 = time.perf_counter()
        backend.upsert_chunks("bench", chunks)
        upsert_s = time.perf_counter() - t0
        n = len(chunks)
        upsert_rows.append(f"| {n:,} | {embed_s:.2f} s | {upsert_s:.2f} s |")

        engine = Engine(backend=backend, embedder=embedder, reranker=reranker)
        engine.execute(  # untimed warm-up
            "SELECT chunk_id FROM bench WHERE content HYBRID MATCH 'warm up' LIMIT 20",
            optimize=False,
        )
        for label, tmpl in SEARCH_KINDS:
            cells: list[str] = []
            for filtered in (False, True):
                sqls = [
                    _sql(tmpl, c, filtered=filtered, limit=args.limit)
                    for _ in range(args.repeats)
                    for c in EVAL_CASES
                ]
                avg, p95 = _measure(engine, sqls)
                cells.append(f"{avg:.1f} ms | {p95:.1f} ms")
            query_rows.append(f"| {n:,} | `{label}` | {' | '.join(cells)} |")
            pre_sqls = [
                _sql(tmpl, c, filtered=True, limit=args.limit)
                for _ in range(args.repeats)
                for c in EVAL_CASES
            ]
            avg, p95 = _measure_backend_prefilter(backend, embedder, pre_sqls)
            prefilter_rows.append(f"| {n:,} | `{label}` | {avg:.1f} ms | {p95:.1f} ms |")

        for label, tmpl in SEARCH_KINDS[1:]:  # keyword / hybrid with a common-term query
            cells = []
            for filtered in (False, True):
                case = EvalCase(COMMON_QUERY, "hr", "")
                avg, p95 = _measure(
                    engine, [_sql(tmpl, case, filtered=filtered, limit=args.limit)] * n_samples
                )
                cells.append(f"{avg:.1f} ms | {p95:.1f} ms")
            common_rows.append(f"| {n:,} | `{label}` | {' | '.join(cells)} |")

        index_row = _measure_vector_index(backend, embedder, args.limit, args.repeats)
        if index_row is not None:
            index_rows.append(index_row)

        if largest is not None:
            largest[1].close()
        largest = (n, engine, backend)
        print(f"  ... {n:,} chunks done", file=sys.stderr, flush=True)

    print("\n=== Upsert (embedding is the mock embedder, timed separately) ===")
    print("| Chunks | Mock embed | Upsert |")
    print("| ---: | ---: | ---: |")
    print("\n".join(upsert_rows))

    print("\n=== Query latency via Engine.execute (optimize=False) ===")
    print("| Chunks | Search | No filter avg | No filter p95 | Filter avg | Filter p95 |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: |")
    print("\n".join(query_rows))

    print("\n=== Backend-only prefilter (optimizer plan, filter pushed into DuckDB SQL) ===")
    print("| Chunks | Search | Avg | p95 |")
    print("| ---: | :--- | ---: | ---: |")
    print("\n".join(prefilter_rows))

    print(f"\n=== Common-term query '{COMMON_QUERY}' (matches every distractor) ===")
    print("| Chunks | Search | No filter avg | No filter p95 | Filter avg | Filter p95 |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: |")
    print("\n".join(common_rows))

    print(
        "\n=== CREATE VECTOR INDEX (#12): backend-only SIMILAR TO, no filter; "
        f"recall@{args.limit} against exact search ==="
    )
    if index_rows:
        print("| Chunks | Index build | Exact avg | HNSW avg | Recall |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        print("\n".join(index_rows))
    else:
        print("(skipped: DuckDB's vss extension could not be loaded)")

    assert largest is not None
    n, engine, backend = largest
    if not args.no_profile:
        print(
            f"\n=== cProfile breakdown at {n:,} chunks (one query each, '{EVAL_CASES[0].query}'; "
            "ms under the profiler, which inflates Python vs C, so read the shares) ==="
        )
        names = [name for name, _ in _BUCKETS] + ["other"]
        print(f"| Search | Filter | Total | {' | '.join(names)} |")
        print(f"| :--- | :--- | ---: | {' | '.join('---:' for _ in names)} |")
        case = EVAL_CASES[0]
        for label, tmpl in SEARCH_KINDS:
            for filtered in (False, True):
                total, buckets = _profile(
                    engine, backend, _sql(tmpl, case, filtered=filtered, limit=args.limit)
                )
                parts = " | ".join(
                    f"{buckets[k]:.0f} ({buckets[k] / total * 100:.0f}%)" for k in names
                )
                filt = "postfilter" if filtered else "none"
                print(f"| `{label}` | {filt} | {total:.0f} ms | {parts} |")
    engine.close()


if __name__ == "__main__":
    main()
