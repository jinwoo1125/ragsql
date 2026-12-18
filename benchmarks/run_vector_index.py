"""Vector index benchmark with real embeddings (#12, #61, #66): exact search vs HNSW, with and
without a metadata filter, and the three filtered paths.

The corpus is real prose: docstrings from a directory of Python files (a virtualenv's
site-packages or uv's cache both work), cut into 300-character chunks. Held-out chunks are
the queries. Embeddings come from an OpenAI-compatible endpoint (Ollama by default) and are
cached to a JSON file, so later runs need no server:

    uv run python benchmarks/run_vector_index.py --corpus-dir .venv/lib \\
        --rows 50000 --embed-model embeddinggemma --cache vecs.json

Backend only (`DuckDBBackend.query`), `SIMILAR TO ... LIMIT k`. Exact search runs first with
the index off, then the same queries with `CREATE VECTOR INDEX` on. Two kinds of filter:

- **Random:** `bucket = i % 100`, so `bucket < 20` keeps 20% of the rows, unrelated to
  meaning.
- **Correlated:** each chunk is labelled with its most similar of C anchor chunks (C = 5, 20,
  100; a one-pass clustering). For each query, "same" keeps the query's own cluster
  (positive correlation) and "far" keeps its least similar cluster (negative).

Each filter runs on the automatic path (#66) and on each path forced through `CostConfig`.
Recall@k compares chunk_ids with the exact top k. "Fallbacks" counts index searches that
came up short and were rerun exactly; results are never short.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from ragsql.backends import ChunkRecord, CostConfig, DuckDBBackend
from ragsql.backends import duckdb as duckdb_backend
from ragsql.parser import parse
from ragsql.planner import SelectPlan, build_plan
from ragsql.providers import OpenAICompatEmbeddingProvider

RANDOM_FILTERS = [50, 20, 10, 5, 3, 1]  # bucket < n keeps n% of the rows
CLUSTERS = [5, 20, 100]  # anchors per clustering: clusters of roughly 20%, 5% and 1%
PATHS = {
    "auto": CostConfig(),
    "filtered": CostConfig(hnsw_overfetch_min_selectivity=2, hnsw_filtered_min_selectivity=0),
    "over-fetch": CostConfig(hnsw_overfetch_min_selectivity=0),
}


def _texts(corpus_dir: Path, need: int) -> list[str]:
    seen: set[str] = set()
    texts: list[str] = []
    for path in sorted(corpus_dir.rglob("*.py")):
        try:
            src = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for block in re.findall(r'"""(.*?)"""', src, re.S):
            flat = " ".join(block.split())
            for j in range(0, len(flat), 300):
                text = flat[j : j + 300]
                if len(text) > 80 and text not in seen:
                    seen.add(text)
                    texts.append(text)
                    if len(texts) == need:
                        return texts
    sys.exit(f"only {len(texts)} chunks under {corpus_dir}, need {need}")


def _embeddings(args: argparse.Namespace, need: int) -> tuple[list[str], list[list[float]]]:
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        data = json.loads(cache.read_text())
        if len(data["vecs"]) >= need and data.get("model") == args.embed_model:
            return data["texts"][:need], data["vecs"][:need]
    texts = _texts(Path(args.corpus_dir), need)
    emb = OpenAICompatEmbeddingProvider(
        base_url=args.base_url, api_key="", default_model=args.embed_model
    )
    vecs: list[list[float]] = []
    t0 = time.perf_counter()
    for i in range(0, need, 256):
        vecs += [list(v) for v in emb.embed(texts[i : i + 256])]
        print(f"  embedded {len(vecs):,}/{need:,}", file=sys.stderr, flush=True)
    print(f"  embedding took {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    if cache:
        cache.write_text(json.dumps({"model": args.embed_model, "texts": texts, "vecs": vecs}))
    return texts, vecs


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


def _label_clusters(backend: DuckDBBackend, rows: int) -> dict[int, list[int]]:
    """Label each chunk with its most similar anchor, per clustering; return the anchors.

    One SQL pass on the collection table, before the index is built so the shadow copies
    the labels. Benchmark-only: it writes the backend's table directly.
    """
    anchors = {c: sorted(random.Random(c).sample(range(rows), c)) for c in CLUSTERS}
    for c, ids in anchors.items():
        backend._conn.execute(
            "UPDATE col_kb SET metadata = json_merge_patch(metadata, json_object(?, lab)) "
            "FROM (SELECT t.chunk_id AS cid, "
            "arg_max(CAST(substr(a.chunk_id, 2) AS INTEGER), "
            "list_cosine_similarity(t.embedding, a.embedding)) AS lab "
            "FROM col_kb t, (SELECT chunk_id, embedding FROM col_kb "
            "WHERE chunk_id IN (SELECT unnest(?::VARCHAR[]))) a GROUP BY t.chunk_id) "
            "WHERE chunk_id = cid",
            [f"c{c}", [f"c{i}" for i in ids]],
        )
    return anchors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus-dir", help="Directory searched for *.py docstrings.")
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--embed-model", default="embeddinggemma")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--cache", help="JSON file to read/write the embeddings.")
    args = parser.parse_args()

    texts, vecs = _embeddings(args, args.rows + args.queries)
    backend = DuckDBBackend()
    t0 = time.perf_counter()
    backend.upsert_chunks(
        "kb",
        [
            ChunkRecord(f"c{i}", f"d{i}", "s", texts[i], tuple(vecs[i]), {"bucket": i % 100})
            for i in range(args.rows)
        ],
    )
    anchors = _label_clusters(backend, args.rows)
    print(f"  upsert and clustering took {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    queries = vecs[args.rows :]
    sizes = {
        c: dict(
            backend._conn.execute(
                "SELECT CAST(json_extract(metadata, ?) AS INTEGER), COUNT(*) FROM col_kb "
                "GROUP BY 1",
                [f"$.c{c}"],
            ).fetchall()
        )
        for c in CLUSTERS
    }

    def plan_for(where: str) -> SelectPlan:
        extra = f"{where} AND " if where else ""
        plan = build_plan(
            parse(f"SELECT * FROM kb WHERE {extra}content SIMILAR TO 'q' LIMIT {args.k}")
        )
        assert isinstance(plan, SelectPlan)
        return plan

    # Each condition is one plan per query: (label, rows kept, plans).
    conditions: list[tuple[str, str, float, list[SelectPlan]]] = [
        ("random", "none", 1.0, [plan_for("")] * len(queries))
    ]
    for pct in RANDOM_FILTERS:
        conditions.append(
            ("random", f"bucket < {pct}", pct / 100, [plan_for(f"bucket < {pct}")] * len(queries))
        )
    for c in CLUSTERS:
        anchor_vecs = {a: vecs[a] for a in anchors[c]}
        near: list[int] = []
        far: list[int] = []
        for q in queries:
            ranked = sorted(anchor_vecs, key=lambda a, q=q: _cosine(q, anchor_vecs[a]))
            near.append(ranked[-1])
            far.append(ranked[0])
        for name, labels in (("same", near), ("far", far)):
            kept = statistics.mean(sizes[c].get(lab, 0) for lab in labels) / args.rows
            plans = [plan_for(f"c{c} = {lab}") for lab in labels]
            conditions.append((f"{c} clusters", name, kept, plans))

    fallbacks = 0
    chosen: Counter[str] = Counter()
    real_query_hnsw = backend._query_hnsw

    def counting(plan: SelectPlan, route: tuple, vector: list[float]) -> object:
        nonlocal fallbacks
        hits = real_query_hnsw(plan, route, vector)
        chosen[route[1]] += 1
        fallbacks += hits is None and route[1] != "exact"
        return hits

    backend._query_hnsw = counting  # type: ignore[assignment]

    def run(plans: list[SelectPlan]) -> tuple[float, list[list[str]]]:
        latencies: list[float] = []
        found: list[list[str]] = []
        for _ in range(args.repeats):
            found = []
            for plan, q in zip(plans, queries, strict=True):
                t = time.perf_counter()
                hits = backend.query(plan, q)
                latencies.append((time.perf_counter() - t) * 1000.0)
                found.append([h.chunk_id for h in hits])
        return statistics.mean(latencies), found

    exact = [run(plans) for *_, plans in conditions]
    t0 = time.perf_counter()
    backend.set_vector_index("kb", True)
    backend.query(conditions[0][3][0], queries[0])  # builds the shadow table and the graph
    build_s = time.perf_counter() - t0

    dim = len(vecs[0])
    runs = args.queries * args.repeats
    print(
        f"\n=== {args.rows:,} chunks x {dim} dims ({args.embed_model}), "
        f"{args.queries} queries x {args.repeats}, k={args.k}, index build {build_s:.1f} s, "
        f"hnsw_ef_search={backend.cost_config.hnsw_ef_search} ==="
    )
    print("Each cell: average latency / recall@k. Auto (#66) picks the path per query.")
    print(
        "| Filter | Condition | Rows kept | Exact | Auto path | Auto | Filtered HNSW "
        "| Over-fetch | Auto fallbacks |"
    )
    print("| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |")
    for (kind, name, kept, plans), (exact_ms, ex) in zip(conditions, exact, strict=True):
        cells: dict[str, str] = {}
        path = auto_fallbacks = ""
        for mode, config in PATHS.items():
            if name == "none" and mode != "auto":
                cells[mode] = "–"
                continue
            backend.cost_config = config
            fallbacks = 0
            chosen.clear()
            ms, ap = run(plans)
            recall = statistics.mean(
                len(set(a) & set(e)) / max(len(e), 1) for a, e in zip(ap, ex, strict=True)
            )
            cells[mode] = f"{ms:.1f} ms / {recall:.3f}"
            if mode == "auto":
                path = ", ".join(f"{p} {n * 100 // runs}%" for p, n in chosen.most_common())
                auto_fallbacks = f"{fallbacks}/{runs}"
        backend.cost_config = PATHS["auto"]
        print(
            f"| {kind} | {name} | {kept:.1%} | {exact_ms:.1f} ms | {path or 'exact'} | "
            f"{cells['auto']} | {cells['filtered']} | {cells['over-fetch']} | "
            f"{auto_fallbacks} |",
            flush=True,
        )
    print(f"\nduckdb {duckdb_backend.duckdb.__version__}")


if __name__ == "__main__":
    main()
