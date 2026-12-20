"""`ragsql demo`: a short guided tour on a small handbook corpus shipped inside the package."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, TextIO

from ragsql.engine import Engine, QueryResult
from ragsql.parser import quote_sql_string
from ragsql.providers.mock import MockEmbeddingProvider, MockLLMProvider

DOCS_DIR = Path(__file__).parent / "docs"
COLLECTION = "demo_handbook"
CATEGORIES = ("hr", "engineering", "security", "finance")

# Queries that share (almost) no words with the document that answers them.
SEMANTIC_QUERIES = (
    ("아이가 태어나면 아빠는 며칠 쉴 수 있어?", "hr/parental_leave.md"),
    ("What should I do if my laptop is stolen?", "security/laptop_loss.md"),
)
HYBRID_SQL = (
    f"SELECT source, SCORE() AS score FROM {COLLECTION} "
    "WHERE category = 'engineering' "
    "AND content HYBRID MATCH '금요일에 배포해도 되나요' (vector_weight = 0.6, bm25_weight = 0.4) "
    "LIMIT 10 RERANK TOP 3"
)
ASK_SQL = (
    "ASK 'How much can I spend on meals during a business trip?' "
    f"WITH CONTEXT (SELECT chunk_id, content, source FROM {COLLECTION} "
    "WHERE content HYBRID MATCH 'business trip meal expenses' LIMIT 10 RERANK TOP 2) "
    "WITH CITATIONS"
)


def _top(engine: Engine, sql: str) -> list[tuple[str, float]]:
    result = engine.execute(sql)
    assert isinstance(result, QueryResult)
    return [(str(r["source"]), float(r["score"])) for r in result.rows]


def _ranked(rows: list[tuple[str, float]], expected: str) -> str:
    if not rows:
        return "    (no match)"
    return "\n".join(
        f"    {i}. {source:34s} {score:.3f}{'  <- answer' if source == expected else ''}"
        for i, (source, score) in enumerate(rows, 1)
    )


def run_demo(engine: Engine, embedder_label: str, *, local: bool, out: TextIO) -> int:
    """Ingest the shipped corpus and walk through search, EXPLAIN, RERANK and ASK."""
    from ragsql.cli import format_result  # the CLI imports this module lazily

    def say(text: str = "") -> None:
        out.write(text + "\n")

    started = time.perf_counter()
    say(f"RAGSQL demo  (embeddings: {embedder_label})")
    if isinstance(engine.embedder, MockEmbeddingProvider):
        say(
            "  Note: the mock embedder hashes words, so it cannot match meaning. For real\n"
            '  semantic search run: pip install "ragsql[local]"  and then  ragsql demo'
        )
    say()
    engine.execute(f"DROP COLLECTION {COLLECTION}")
    say(f"1) Ingest the sample handbook ({len(list(DOCS_DIR.glob('*/*.md')))} files, ko/en)")
    t0 = time.perf_counter()
    for category in CATEGORIES:
        sql = (
            f"INGEST FROM '{category}/*.md' INTO {COLLECTION} "
            f"WITH METADATA (category = '{category}')"
        )
        say(f"   {sql}")
        engine.execute(sql)
    say(f"   -> done in {time.perf_counter() - t0:.1f} s")
    say()

    say("2) Keyword search vs. semantic search, for questions worded unlike the answer")
    for query, expected in SEMANTIC_QUERIES:
        say(f"   Q: {query}")
        for label, predicate in (("KEYWORD MATCH", "KEYWORD MATCH"), ("SIMILAR TO", "SIMILAR TO")):
            sql = (
                f"SELECT source, SCORE() AS score FROM {COLLECTION} "
                f"WHERE content {predicate} {quote_sql_string(query)} LIMIT 3"
            )
            say(f"   {label}:")
            say(_ranked(_top(engine, sql), expected))
        say()

    say("3) Hybrid search + metadata filter + rerank, under EXPLAIN ANALYZE")
    say("   (the plan, the optimizer's rules and per-step timings, then the rows)")
    say(format_result(engine.execute(f"EXPLAIN ANALYZE {HYBRID_SQL}")))
    say()

    llm_label = " (offline mock LLM)" if isinstance(engine.llm, MockLLMProvider) else ""
    say(f"4) ASK answers from the retrieved chunks, with citations{llm_label}")
    say(format_result(engine.execute(ASK_SQL)))
    say()

    say(f"Done in {time.perf_counter() - started:.1f} s. Next:")
    provider = " --provider local" if local else ""
    say(f"  ragsql{provider} --db my.duckdb      # interactive shell on your own files")
    say("  INGEST FROM 'docs/**/*.md' INTO kb;  then  SELECT ... WHERE content SIMILAR TO '...'")
    return 0


def demo_providers(explicit: dict[str, Any] | None) -> tuple[dict[str, Any], str, bool]:
    """Engine provider kwargs for the demo: an explicit choice, else local if installed."""
    from ragsql.providers.local import LocalEmbeddingProvider, fastembed_available

    if explicit is not None:
        embedder = explicit.get("embedder")
        if embedder is None:
            return explicit, "mock (feature hashing)", False
        model = getattr(embedder, "default_model", type(embedder).__name__)
        return explicit, str(model), isinstance(embedder, LocalEmbeddingProvider)
    if fastembed_available():
        embedder = LocalEmbeddingProvider()
        return {"embedder": embedder}, f"local {embedder.default_model}", True
    return {}, "mock (feature hashing)", False
