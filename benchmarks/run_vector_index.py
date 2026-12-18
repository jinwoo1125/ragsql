"""Vector index benchmark with real embeddings (#12, #61): exact vs HNSW, with and without
a metadata filter.

The corpus is real prose: docstrings from a directory of Python files (a virtualenv's
site-packages or uv's cache both work), cut into 300-character chunks. Each chunk gets a
`bucket` metadata value `i % 100`, so `bucket < 20` keeps 20% of the rows. Held-out chunks
are the queries. Embeddings come from an OpenAI-compatible endpoint (Ollama by default) and
are cached to a JSON file, so later runs need no server:

    uv run python benchmarks/run_vector_index.py --corpus-dir .venv/lib \\
        --rows 50000 --embed-model embeddinggemma --cache vecs.json

Backend only (`DuckDBBackend.query`), `SIMILAR TO ... LIMIT k`. Exact search runs first with
the index off, then the same queries with `CREATE VECTOR INDEX` on. Recall@k compares
chunk_ids with the exact top k; "fallbacks" counts HNSW searches that returned fewer than k
candidates and were rerun exactly (they are never short).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.backends import duckdb as duckdb_backend
from ragsql.parser import parse
from ragsql.planner import SelectPlan, build_plan
from ragsql.providers import OpenAICompatEmbeddingProvider

FILTERS = [
    ("none", 1.0, ""),
    ("bucket < 50", 0.5, "bucket < 50 AND "),
    ("bucket < 20", 0.2, "bucket < 20 AND "),
    ("bucket < 5", 0.05, "bucket < 5 AND "),
    ("bucket < 1", 0.01, "bucket < 1 AND "),
]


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
    print(f"  upsert took {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    queries = vecs[args.rows :]

    fallbacks = 0
    real_query_hnsw = backend._query_hnsw

    def counting(*a: object, **kw: object) -> object:
        nonlocal fallbacks
        hits = real_query_hnsw(*a, **kw)  # type: ignore[arg-type]
        fallbacks += hits is None
        return hits

    backend._query_hnsw = counting  # type: ignore[method-assign]

    def run(plan: SelectPlan) -> tuple[float, list[list[str]]]:
        latencies: list[float] = []
        found: list[list[str]] = []
        for _ in range(args.repeats):
            found = []
            for q in queries:
                t = time.perf_counter()
                hits = backend.query(plan, q)
                latencies.append((time.perf_counter() - t) * 1000.0)
                found.append([h.chunk_id for h in hits])
        return statistics.mean(latencies), found

    plans = []
    for _, _, where in FILTERS:
        plan = build_plan(
            parse(f"SELECT * FROM kb WHERE {where}content SIMILAR TO 'q' LIMIT {args.k}")
        )
        assert isinstance(plan, SelectPlan)
        plans.append(plan)
    exact = [run(plan) for plan in plans]
    t0 = time.perf_counter()
    backend.set_vector_index("kb", True)
    backend.query(plans[0], queries[0])  # builds the shadow table and the HNSW graph
    build_s = time.perf_counter() - t0

    dim = len(vecs[0])
    print(
        f"\n=== {args.rows:,} chunks x {dim} dims ({args.embed_model}), "
        f"{args.queries} queries, k={args.k}, index build {build_s:.1f} s, "
        f"hnsw_ef_search={backend.cost_config.hnsw_ef_search} ==="
    )
    print(
        "| Filter | Rows kept | Exact avg | HNSW avg | Speedup | Recall@k | Top-1 same "
        "| Fallbacks |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (label, share, _), plan, (exact_ms, ex) in zip(FILTERS, plans, exact, strict=True):
        assert backend.explain_path(plan).startswith("hnsw")  # type: ignore[union-attr]
        fallbacks = 0
        hnsw_ms, ap = run(plan)
        recall = statistics.mean(len(set(a) & set(e)) / len(e) for a, e in zip(ap, ex, strict=True))
        top1 = statistics.mean(a[0] == e[0] for a, e in zip(ap, ex, strict=True))
        print(
            f"| {label} | {share:.0%} | {exact_ms:.1f} ms | {hnsw_ms:.1f} ms | "
            f"{exact_ms / hnsw_ms:.1f}x | {recall:.3f} | {top1:.0%} | "
            f"{fallbacks}/{args.queries * args.repeats} |"
        )
    print(f"\nduckdb {duckdb_backend.duckdb.__version__}")


if __name__ == "__main__":
    main()
