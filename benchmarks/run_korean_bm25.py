"""Korean BM25 tokenizer variants (#73): recall, postings size, ingest and query cost.

All variants are dependency-free and change only how Hangul words are split; Latin words
and numbers are tokenized as before, so English results cannot move (checked anyway).

- T0: current. Whole words, plus character bigrams for Hangul words of 3+ characters.
- T1: as the issue states (bigrams for 2-character words too). A 2-character word's only
  bigram is itself, so T1 is identical to T0; T1+ adds the first syllable of a
  2-character Hangul word as its own term instead (집에 -> 집).
- T2: Hangul as character bigrams only (no whole Hangul words).
- T3: whole words + bigrams + trigrams for Hangul.
- T4: T0 plus the stem left after stripping one common particle or verb ending.

Corpora are public files from this repository: the demo and sample documents, the
`run_hard_eval.py` corpus (with seeded distractors) and README.ko.md / docs/spec.md at a
git tag as realistic Korean distractors. 103 hand-written queries (written before the
variants) are labeled by evidence strings and typed inflect / particle / short / spacing.

    uv run python benchmarks/run_korean_bm25.py                    # mock embeddings
    uv run --extra local python benchmarks/run_korean_bm25.py --provider local
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from korean_queries import KO_QUERIES
from run_chunking_eval import CODE_QUERIES, DOCS_QUERIES, code_corpus
from run_hard_eval import build_corpus

import ragsql.backends.duckdb as duck
from ragsql import Engine
from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.chunker import chunk_text
from ragsql.providers import EmbeddingProvider, MockEmbeddingProvider

ROOT = Path(__file__).resolve().parent.parent

_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_HANGUL_RE = re.compile(r"[가-힣]")
_ALL_HANGUL = re.compile(r"^[가-힣]+$")

# Common particles and endings from Korean grammar references (not from the query set).
_SUFFIXES = sorted(
    """은 는 이 가 을 를 에 에서 에게 께 한테 으로 로 와 과 의 도 만 까지 부터 보다 처럼 이나 나
    이며 이고 이다 입니다 였다 이었다 하다 한다 했다 합니다 했습니다 하는 하고 하며 하면 해서 해야
    하여 한 할 함 해 됩니다 되는 되고 되며 되면 되어 돼 된 될 됨 되다 됐다
    습니다 ㅂ니다 니다""".split(),
    key=len,
    reverse=True,
)


def t0(text: str) -> list[str]:
    return duck._ORIGINAL_TOKENIZE(text)


def t1plus(text: str) -> list[str]:
    tokens = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        if _HANGUL_RE.search(word):
            if len(word) >= 3:
                tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
            elif len(word) == 2 and _ALL_HANGUL.match(word):
                tokens.append(word[0])
    return tokens


def t2(text: str) -> list[str]:
    tokens = []
    for word in _TOKEN_RE.findall(text.lower()):
        if _ALL_HANGUL.match(word) and len(word) >= 2:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            tokens.append(word)
            if len(word) >= 3 and _HANGUL_RE.search(word):
                tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def t3(text: str) -> list[str]:
    tokens = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 3 and _HANGUL_RE.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
            if len(word) >= 4:
                tokens.extend(word[i : i + 3] for i in range(len(word) - 2))
    return tokens


def _stem(word: str) -> str | None:
    if not _HANGUL_RE.search(word[-1:]):
        return None
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            return word[: -len(suffix)]
    return None


def t4(text: str) -> list[str]:
    tokens = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        if len(word) >= 3 and _HANGUL_RE.search(word):
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
        stem = _stem(word) if len(word) >= 2 else None
        if stem and stem != word:
            tokens.append(stem)
    return tokens


duck._ORIGINAL_TOKENIZE = duck._tokenize
TOKENIZERS: dict[str, Callable[[str], list[str]]] = {
    "T0": t0,
    "T1+": t1plus,
    "T2": t2,
    "T3": t3,
    "T4": t4,
}


def _git_show(ref: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def korean_corpus(ref: str) -> list[tuple[str, str]]:
    """(source, chunk text) for every chunk."""
    out: list[tuple[str, str]] = []
    for path in sorted((ROOT / "src/ragsql/demo/docs").rglob("*.md")) + sorted(
        (ROOT / "examples/sample_docs").glob("*.md")
    ):
        rel = path.relative_to(ROOT).as_posix()
        out += [(rel, c) for c in chunk_text(path.read_text(encoding="utf-8"))]
    for rec in build_corpus(MockEmbeddingProvider(), 40):
        out.append((rec.source, rec.content))
    for rel in ("README.ko.md", "docs/spec.md"):
        out += [(rel, c) for c in chunk_text(_git_show(ref, rel))]
    return out


def english_corpus(ref: str) -> list[tuple[str, str]]:
    out = [("README.md", c) for c in chunk_text(_git_show(ref, "README.md"))]
    for src, text in code_corpus(ref).items():
        out += [(src, c) for c in chunk_text(text)]
    return out


class CachingEmbedder:
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner, self.cache = inner, {}

    def embed(self, texts: Sequence[str], *, model: str | None = None):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.inner.embed(missing, model=model), strict=True))
        return [self.cache[t] for t in texts]


def build(chunks, embedder, db_path=":memory:"):
    vecs = embedder.embed([c for _, c in chunks])
    records = [
        ChunkRecord(
            chunk_id=f"c{i:06d}",
            doc_id=f"d{i:06d}",
            source=src,
            content=text,
            embedding=v,
            metadata={},
            chunk_index=0,
        )
        for i, ((src, text), v) in enumerate(zip(chunks, vecs, strict=True))
    ]
    backend = DuckDBBackend(db_path)
    t0_ = time.perf_counter()
    backend.upsert_chunks("kb", records)
    ingest_s = time.perf_counter() - t0_
    rows = backend._conn.execute(f'SELECT count(*) FROM "{duck._postings_table("kb")}"').fetchone()[
        0
    ]
    return backend, ingest_s, rows


def _norm(t: str) -> str:
    return " ".join(t.split())


def evaluate(engine: Engine, queries, mode: str) -> dict[str, dict[str, float]]:
    op = {"keyword": "KEYWORD MATCH", "hybrid": "HYBRID MATCH"}[mode]
    per: dict[str, list[int | None]] = {}
    for text, ev, kind in queries:
        evs = (ev,) if isinstance(ev, str) else ev
        sql = f"SELECT content FROM kb WHERE content {op} '{text.replace(chr(39), ' ')}' LIMIT 5"
        rows = engine.execute(sql, optimize=False).rows
        rank = next(
            (i for i, r in enumerate(rows, 1) if any(_norm(e) in _norm(r["content"]) for e in evs)),
            None,
        )
        per.setdefault(kind, []).append(rank)
        per.setdefault("all", []).append(rank)
    return {
        k: {
            "n": len(r),
            "r1": sum(1 for x in r if x and x <= 1) / len(r),
            "r3": sum(1 for x in r if x and x <= 3) / len(r),
            "r5": sum(1 for x in r if x) / len(r),
            "mrr": sum(1 / x for x in r if x) / len(r),
        }
        for k, r in per.items()
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["mock", "local"], default="mock")
    p.add_argument("--ref", default="v0.10.0")
    p.add_argument("--scale", default="10000,50000")
    p.add_argument("--json-out", type=Path)
    args = p.parse_args(argv)
    if args.provider == "local":
        from ragsql.providers.local import LocalEmbeddingProvider

        inner: EmbeddingProvider = LocalEmbeddingProvider()
    else:
        inner = MockEmbeddingProvider()
    embedder = CachingEmbedder(inner)
    ko = korean_corpus(args.ref)
    for _, ev, _ in KO_QUERIES:
        for e in (ev,) if isinstance(ev, str) else ev:
            assert any(_norm(e) in _norm(c) for _, c in ko), f"missing evidence {e!r}"
    en = english_corpus(args.ref)
    en_queries = [
        (q.text, q.evidence, "docs-en") for q in DOCS_QUERIES if not _HANGUL_RE.search(q.text)
    ] + [(q.text, q.evidence, "code") for q in CODE_QUERIES]
    print(
        f"korean chunks={len(ko)} queries={len(KO_QUERIES)}; "
        f"english chunks={len(en)} queries={len(en_queries)}"
    )
    results: dict[str, Any] = {}
    for name, fn in TOKENIZERS.items():
        duck._tokenize = fn
        backend, ingest_s, rows = build(ko, embedder)
        engine = Engine(backend=backend, embedder=embedder)
        res = {"postings": rows, "ingest_s": ingest_s}
        for mode in ("keyword", "hybrid"):
            res[mode] = evaluate(engine, KO_QUERIES, mode)
        engine.close()
        backend, _, en_rows = build(en, embedder)
        engine = Engine(backend=backend, embedder=embedder)
        res["english_keyword"] = evaluate(engine, en_queries, "keyword")
        res["english_postings"] = en_rows
        engine.close()
        results[name] = res
        kw, hy, ek = res["keyword"], res["hybrid"], res["english_keyword"]
        print(
            f"\n{name}: postings={rows} ingest={ingest_s * 1000:.0f}ms english_postings={en_rows}"
        )
        for label, m in (("keyword", kw), ("hybrid", hy), ("en-keyword", ek)):
            print(
                f"  {label:10s} "
                + "  ".join(
                    f"{k}: R1 {v['r1']:.2f} R3 {v['r3']:.2f} R5 {v['r5']:.2f} MRR {v['mrr']:.2f}"
                    for k, v in sorted(m.items())
                )
            )
    # scale: postings, file size, ingest and keyword latency on synthetic Korean chunks
    mock = MockEmbeddingProvider()
    for n in [int(x) for x in args.scale.split(",") if x]:
        per_cat = max(n // 5 - 50, 1)
        recs = build_corpus(mock, per_cat)
        chunks = [(r.source, r.content) for r in recs][:n]
        cache = CachingEmbedder(mock)
        for name, fn in TOKENIZERS.items():
            duck._tokenize = fn
            with tempfile.TemporaryDirectory() as tmp:
                db = os.path.join(tmp, "kb.duckdb")
                backend, ingest_s, rows = build(chunks, cache, db)
                engine = Engine(backend=backend, embedder=cache)
                lat = []
                for text, _, _ in KO_QUERIES[:40]:
                    t = time.perf_counter()
                    q = text.replace(chr(39), " ")
                    engine.execute(
                        f"SELECT chunk_id FROM kb WHERE content KEYWORD MATCH '{q}' LIMIT 5",
                        optimize=False,
                    )
                    lat.append((time.perf_counter() - t) * 1000)
                engine.close()
                size = os.path.getsize(db) + (
                    os.path.getsize(db + ".wal") if os.path.exists(db + ".wal") else 0
                )
            results.setdefault("scale", {}).setdefault(str(n), {})[name] = {
                "postings": rows,
                "ingest_s": ingest_s,
                "file_mb": size / 1e6,
                "p50_ms": statistics.median(lat),
                "p95_ms": sorted(lat)[int(len(lat) * 0.95) - 1],
            }
            r = results["scale"][str(n)][name]
            print(
                f"scale {n} {name}: postings={rows} file={r['file_mb']:.1f}MB "
                f"ingest={ingest_s:.1f}s p50={r['p50_ms']:.1f}ms p95={r['p95_ms']:.1f}ms"
            )
    duck._tokenize = duck._ORIGINAL_TOKENIZE
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
