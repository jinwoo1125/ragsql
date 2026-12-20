"""Real-embedding hybrid evaluation (#74): RRF vs weighted fusion, scale-invariant adaptive
rerank rules, and HYBRID MATCH candidates from the HNSW index.

Part A (fusion and rerank rules) runs three query sets with chunk-level relevance:

- `hard`: `run_hard_eval.py` (28 queries, chunk ids, Korean).
- `korean`: `korean_queries.py` (103 queries, evidence strings) over the #73 corpus.
- `docs`: the #80 README/spec queries (31, evidence strings) over size-500 chunks.

For every query it records the vector, BM25 and fused top-20, and reranks the fused top-20
with a real multilingual cross-encoder (fastembed `TextCrossEncoder`). An adaptive rule
decides from the fused scores whether to skip the reranker; a skipped query keeps the
fused order. Rules: (a) relative top-1 gap (current, 0.15), (b) z-score of top-1 over the
top-n, (c) normalized entropy of a softmax over the top-n z-scores, (d) the vector and BM25
lists agree on top-1. Thresholds for (b) and (c) are calibrated on `hard` and checked on the
other two sets.

Part B (`--hnsw`) uses a 50k-chunk cache ({"model", "texts", "vecs"} JSON) to compare exact
HYBRID MATCH with candidates taken from HNSW (`SIMILAR TO ... LIMIT c` with a vector index)
united with the BM25 top-c. It reports candidate coverage (share of the exact top-10 inside
the union: the ceiling for any fusion over it), the recall of fusing over the union alone
(a `chunk_id IN (...)` prefilter, so min-max and BM25 statistics are over the union), and
the time to fetch the candidates.

    uv run --extra local python benchmarks/run_hybrid_eval.py --provider ollama \
        --embed-model embeddinggemma
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from korean_queries import KO_QUERIES
from run_chunking_eval import DOCS_QUERIES, classify, docs_corpus
from run_hard_eval import ALL_CASES, build_corpus
from run_korean_bm25 import korean_corpus

from ragsql import Engine
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.chunker import chunk_text
from ragsql.providers import EmbeddingProvider, MockEmbeddingProvider, OpenAICompatEmbeddingProvider

TOP = 20  # first-stage candidates, as the optimizer uses for RERANK without LIMIT
K = 5
FUSIONS = {
    "weighted": "",
    "rrf10": "(fusion = 'rrf', rrf_k = 10)",
    "rrf30": "(fusion = 'rrf', rrf_k = 30)",
    "rrf60": "(fusion = 'rrf', rrf_k = 60)",
    "rrf100": "(fusion = 'rrf', rrf_k = 100)",
}


def _norm(text: str) -> str:
    return " ".join(text.split())


@dataclass
class QuerySet:
    name: str
    chunks: list[tuple[str, str, str, int, str]]  # chunk_id, doc_id, source, index, text
    queries: list[tuple[str, Callable[[str, str], bool], str]]  # text, relevant(id, text), kind


def hard_set(embedder: EmbeddingProvider) -> QuerySet:
    recs = build_corpus(MockEmbeddingProvider(), 30)
    chunks = [(r.chunk_id, r.doc_id, r.source, 0, r.content) for r in recs]
    queries = [
        (c.query, (lambda ids: lambda cid, _t: cid in ids)(set(c.relevant)), c.bucket)
        for c in ALL_CASES
    ]
    return QuerySet("hard", chunks, queries)


def _evidence(evs: Sequence[str]) -> Callable[[str, str], bool]:
    normed = [_norm(e) for e in evs]
    return lambda _cid, text: any(e in _norm(text) for e in normed)


def korean_set(ref: str) -> QuerySet:
    chunks = [(f"k{i:05d}", f"k{i:05d}", s, 0, t) for i, (s, t) in enumerate(korean_corpus(ref))]
    queries = [
        (q, _evidence((ev,) if isinstance(ev, str) else ev), kind) for q, ev, kind in KO_QUERIES
    ]
    return QuerySet("korean", chunks, queries)


def docs_set(ref: str) -> QuerySet:
    files = docs_corpus(ref)
    chunks = []
    for src, text in files.items():
        for i, c in enumerate(chunk_text(text)):
            chunks.append((f"{src}_{i:04d}", src, src, i, c))
    queries = [(q.text, _evidence((q.evidence,)), q.kind) for q in classify(DOCS_QUERIES, files)]
    return QuerySet("docs", chunks, queries)


class CachingEmbedder:
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner, self.cache = inner, {}

    def embed(self, texts: Sequence[str], *, model: str | None = None):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for i in range(0, len(missing), 64):
            batch = missing[i : i + 64]
            self.cache.update(zip(batch, self.inner.embed(batch, model=model), strict=True))
        return [self.cache[t] for t in texts]


class CrossEncoder:
    """fastembed TextCrossEncoder as a plain scorer (query, docs) -> scores."""

    def __init__(self, name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(name)
        self.name = name

    def scores(self, query: str, docs: Sequence[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, list(docs))]


class LexicalScorer:
    """Offline stand-in for --reranker mock: token overlap."""

    name = "lexical"

    def scores(self, query: str, docs: Sequence[str]) -> list[float]:
        q = set(query.lower().split())
        return [len(q & set(d.lower().split())) / (len(q) or 1) for d in docs]


def _engine(qs: QuerySet, embedder: CachingEmbedder) -> Engine:
    vecs = embedder.embed([c[4] for c in qs.chunks])
    records = [
        ChunkRecord(
            chunk_id=cid,
            doc_id=doc,
            source=src,
            content=text,
            embedding=v,
            metadata={},
            chunk_index=idx,
        )
        for (cid, doc, src, idx, text), v in zip(qs.chunks, vecs, strict=True)
    ]
    backend = DuckDBBackend()
    backend.upsert_chunks("bench", records)
    return Engine(backend=backend, embedder=embedder)


def _q(text: str) -> str:
    return text.replace("'", " ")


def _top(engine: Engine, pred: str, limit: int = TOP) -> list[tuple[str, str, float]]:
    rows = engine.execute(
        f"SELECT chunk_id, content, SCORE() AS score FROM bench WHERE {pred} LIMIT {limit}",
        optimize=False,
    ).rows
    return [(r["chunk_id"], r["content"], float(r["score"])) for r in rows]


@dataclass
class QueryRun:
    kind: str
    relevant: Callable[[str, str], bool]
    vector: list[tuple[str, str, float]]
    keyword: list[tuple[str, str, float]]
    fused: dict[str, list[tuple[str, str, float]]] = field(default_factory=dict)
    reranked: dict[str, list[tuple[str, str, float]]] = field(default_factory=dict)


def _rank(rows: Sequence[tuple[str, str, float]], rel: Callable[[str, str], bool]) -> int | None:
    return next((i for i, (cid, t, _) in enumerate(rows[:K], 1) if rel(cid, t)), None)


def _metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "r1": sum(1 for r in ranks if r == 1) / n,
        "r3": sum(1 for r in ranks if r and r <= 3) / n,
        "r5": sum(1 for r in ranks if r) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def collect(qs: QuerySet, embedder: CachingEmbedder, scorer) -> list[QueryRun]:
    engine = _engine(qs, embedder)
    runs = []
    for text, rel, kind in qs.queries:
        q = _q(text)
        run = QueryRun(
            kind,
            rel,
            _top(engine, f"content SIMILAR TO '{q}'"),
            _top(engine, f"content KEYWORD MATCH '{q}'"),
        )
        for name, opts in FUSIONS.items():
            fused = _top(engine, f"content HYBRID MATCH '{q}' {opts}")
            run.fused[name] = fused
            if name in ("weighted", "rrf60"):
                s = scorer.scores(text, [t for _, t, _ in fused])
                order = sorted(range(len(fused)), key=lambda i: -s[i])
                run.reranked[name] = [(fused[i][0], fused[i][1], s[i]) for i in order]
        runs.append(run)
    engine.close()
    return runs


# --- adaptive rerank rules: True = skip the reranker -----------------------------------------


def rule_gap(scores: Sequence[float], m: float) -> bool:
    if len(scores) < 2 or scores[0] == 0:
        return False
    return (scores[0] - scores[1]) / abs(scores[0]) >= m


def _z(scores: Sequence[float], n: int) -> list[float]:
    top = list(scores[:n])
    if len(top) < 2:
        return [0.0] * len(top)
    mu, sd = statistics.fmean(top), statistics.pstdev(top)
    return [(s - mu) / sd if sd > 0 else 0.0 for s in top]


def rule_z(scores: Sequence[float], t: float, n: int = 10) -> bool:
    z = _z(scores, n)
    return bool(z) and z[0] >= t


def rule_entropy(scores: Sequence[float], e: float, n: int = 10) -> bool:
    z = _z(scores, n)
    if len(z) < 2:
        return False
    w = [math.exp(x) for x in z]
    total = sum(w)
    p = [x / total for x in w]
    h = -sum(x * math.log(x) for x in p if x > 0) / math.log(len(p))
    return h <= e


def evaluate_rule(runs: Sequence[QueryRun], fusion: str, skip: Callable[[QueryRun], bool]):
    ranks, always, skips = [], [], 0
    for r in runs:
        rr = r.reranked[fusion]
        always.append(_rank(rr, r.relevant))
        if skip(r):
            skips += 1
            ranks.append(_rank(r.fused[fusion], r.relevant))
        else:
            ranks.append(always[-1])
    m, a = _metrics(ranks), _metrics(always)
    return {
        "skip_rate": skips / (len(runs) or 1),
        "d_r1": m["r1"] - a["r1"],
        "d_r3": m["r3"] - a["r3"],
        "r1": m["r1"],
        "always_r1": a["r1"],
    }


def rules_for(fusion: str, params: dict[str, float]):
    def scores(r: QueryRun) -> list[float]:
        return [s for *_, s in r.fused[fusion]]

    return {
        f"gap {params['gap']:.2f}": lambda r: rule_gap(scores(r), params["gap"]),
        f"z {params['z']:.2f}": lambda r: rule_z(scores(r), params["z"]),
        f"entropy {params['h']:.2f}": lambda r: rule_entropy(scores(r), params["h"]),
        "agree": lambda r: bool(r.vector and r.keyword) and r.vector[0][0] == r.keyword[0][0],
    }


def calibrate(runs: Sequence[QueryRun], fusion: str, bound: float = 0.02) -> dict[str, float]:
    """Per rule, the most permissive threshold whose ΔR@1 on `runs` stays >= -bound."""

    def best(grid, make):
        ok = [
            (evaluate_rule(runs, fusion, make(t))["skip_rate"], t)
            for t in grid
            if evaluate_rule(runs, fusion, make(t))["d_r1"] >= -bound
        ]
        return max(ok)[1] if ok else grid[-1]

    def sc(r: QueryRun) -> list[float]:
        return [s for *_, s in r.fused[fusion]]

    z = best([x / 4 for x in range(4, 17)], lambda t: lambda r: rule_z(sc(r), t))
    h = best([x / 20 for x in range(20, 0, -1)][::-1], lambda t: lambda r: rule_entropy(sc(r), t))
    return {"gap": 0.15, "z": z, "h": h}


def part_a(args, embedder: CachingEmbedder, scorer) -> dict[str, Any]:
    sets = [hard_set(embedder), korean_set(args.ref), docs_set(args.ref)]
    out: dict[str, Any] = {}
    collected = {}
    for qs in sets:
        t0 = time.perf_counter()
        runs = collect(qs, embedder, scorer)
        collected[qs.name] = runs
        res: dict[str, Any] = {"queries": len(runs), "seconds": time.perf_counter() - t0}
        res["vector"] = _metrics([_rank(r.vector, r.relevant) for r in runs])
        res["keyword"] = _metrics([_rank(r.keyword, r.relevant) for r in runs])
        for f in FUSIONS:
            res[f] = _metrics([_rank(r.fused[f], r.relevant) for r in runs])
        for f in ("weighted", "rrf60"):
            res[f"{f}+rerank"] = _metrics([_rank(r.reranked[f], r.relevant) for r in runs])
        out[qs.name] = res
        print(f"\n[{qs.name}] {len(runs)} queries ({res['seconds']:.0f}s)")
        for key in ["vector", "keyword", *FUSIONS, "weighted+rerank", "rrf60+rerank"]:
            m = res[key]
            print(
                f"  {key:16s} R1 {m['r1']:.2f} R3 {m['r3']:.2f} R5 {m['r5']:.2f} MRR {m['mrr']:.2f}"
            )
    rules: dict[str, Any] = {}
    for fusion in ("weighted", "rrf60"):
        params = calibrate(collected["hard"], fusion)
        rules[fusion] = {"params": params}
        for name, skip in rules_for(fusion, params).items():
            rules[fusion][name] = {s: evaluate_rule(collected[s], fusion, skip) for s in collected}
        print(f"\nadaptive rerank rules on {fusion} (calibrated on hard): {params}")
        for name, per_set in rules[fusion].items():
            if name == "params":
                continue
            cells = "  ".join(
                f"{s}: skip {v['skip_rate']:.0%} dR1 {v['d_r1']:+.2f} dR3 {v['d_r3']:+.2f}"
                for s, v in per_set.items()
            )
            print(f"  {name:14s} {cells}")
    out["rules"] = rules
    return out


# --- Part B: HYBRID candidates from HNSW at 50k -------------------------------------------


def part_b(args, embedder: CachingEmbedder) -> dict[str, Any]:
    data = json.loads(Path(args.hnsw).read_text())
    texts, vecs = data["texts"], data["vecs"]
    rng = random.Random(74)
    records = [
        ChunkRecord(
            chunk_id=f"c{i:06d}",
            doc_id=f"c{i:06d}",
            source="cache",
            content=t,
            embedding=tuple(v),
            metadata={"bucket": rng.randrange(100)},
            chunk_index=0,
        )
        for i, (t, v) in enumerate(zip(texts, vecs, strict=True))
    ]
    backend = DuckDBBackend()
    backend.upsert_chunks("bench", records)
    engine = Engine(backend=backend, embedder=embedder)
    picks = rng.sample(range(len(texts)), args.hnsw_queries)
    queries = [_q(" ".join(texts[i].split()[:12])) for i in picks]
    k = 10
    exact: dict[tuple[str, str], tuple[list[str], float]] = {}
    filters = {"none": "", "50%": "bucket < 50 AND ", "5%": "bucket < 5 AND "}
    for fname, f in filters.items():
        for q in queries:
            t0 = time.perf_counter()
            rows = _top(engine, f"{f}content HYBRID MATCH '{q}'", k)
            exact[(fname, q)] = ([r[0] for r in rows], (time.perf_counter() - t0) * 1000)
    engine.execute("CREATE VECTOR INDEX ON bench")
    out: dict[str, Any] = {}
    for fname, f in filters.items():
        ex_ms = statistics.median(v[1] for (fn, _), v in exact.items() if fn == fname)
        out[fname] = {"exact_p50_ms": ex_ms}
        print(f"\n[hnsw hybrid, filter {fname}] exact p50 {ex_ms:.1f} ms")
        for c in (k, 2 * k, 5 * k, 10 * k, 200):
            recalls, top1, coverage, lat = [], [], [], []
            for q in queries:
                t0 = time.perf_counter()
                vec_ids = [r[0] for r in _top(engine, f"{f}content SIMILAR TO '{q}'", c)]
                kw_ids = [r[0] for r in _top(engine, f"{f}content KEYWORD MATCH '{q}'", c)]
                lat.append((time.perf_counter() - t0) * 1000)
                union = list(dict.fromkeys(vec_ids + kw_ids))
                want = exact[(fname, q)][0]
                coverage.append(len(set(union) & set(want)) / (len(want) or 1))
                ids = ", ".join(f"'{i}'" for i in union)
                rows = _top(engine, f"chunk_id IN ({ids}) AND content HYBRID MATCH '{q}'", k)
                got = [r[0] for r in rows]
                recalls.append(len(set(got) & set(want)) / (len(want) or 1))
                top1.append(bool(got and want and got[0] == want[0]))
            res = {
                "candidate_coverage": statistics.fmean(coverage),
                "union_fused_recall_at_10": statistics.fmean(recalls),
                "union_fused_top1": statistics.fmean(top1),
                "candidate_p50_ms": statistics.median(lat),
            }
            out[fname][f"c={c}"] = res
            print(
                f"  c={c:3d}: coverage {res['candidate_coverage']:.3f} "
                f"union-fused recall@10 {res['union_fused_recall_at_10']:.3f} "
                f"top1 {res['union_fused_top1']:.2f} "
                f"candidates p50 {res['candidate_p50_ms']:.1f} ms"
            )
    engine.close()
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="RAGSQL real-embedding hybrid evaluation (#74).")
    p.add_argument("--provider", choices=["mock", "ollama"], default="mock")
    p.add_argument("--embed-model", default="embeddinggemma")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument(
        "--reranker",
        default="BAAI/bge-reranker-v2-m3-int8",
        help="fastembed cross-encoder, or 'lexical' (offline)",
    )
    p.add_argument("--ref", default="v0.10.0")
    p.add_argument("--skip-a", action="store_true")
    p.add_argument("--hnsw", help="50k cache JSON for part B")
    p.add_argument("--hnsw-queries", type=int, default=100)
    p.add_argument("--json-out", type=Path)
    args = p.parse_args(argv)
    if args.provider == "ollama":
        inner: EmbeddingProvider = OpenAICompatEmbeddingProvider(
            base_url=args.base_url, api_key="", default_model=args.embed_model
        )
    else:
        inner = MockEmbeddingProvider()
    embedder = CachingEmbedder(inner)
    scorer = LexicalScorer() if args.reranker == "lexical" else CrossEncoder(args.reranker)
    result: dict[str, Any] = {"embed_model": args.embed_model, "reranker": scorer.name}
    if not args.skip_a:
        result["a"] = part_a(args, embedder, scorer)
    if args.hnsw:
        result["b"] = part_b(args, embedder)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
