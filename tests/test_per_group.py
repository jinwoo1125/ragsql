"""Tests for exact per-group top-N semantic search (`PER <col> TOP <n>`)."""

from __future__ import annotations

from collections import Counter

import pytest

from ragsql import Engine
from ragsql.backends import ChunkRecord
from ragsql.parser import ParseError, parse
from ragsql.planner import PlanError, build_plan
from ragsql.providers import EmbeddingProvider


class _FixedEmbedder(EmbeddingProvider):
    """Deterministic orthogonal-ish 4D embedder for exact score/tie control."""

    def __init__(self, vectors: dict[str, tuple[float, ...]]) -> None:
        self._vectors = vectors

    def embed(self, texts, model=None):
        return [self._vectors.get(t, (1.0, 0.0, 0.0, 0.0)) for t in texts]


def _seed_engine() -> Engine:
    vectors = {
        "q": (1.0, 0.0, 0.0, 0.0),
        "a1": (0.99, 0.14, 0.0, 0.0),  # alpha, highest
        "a2": (0.95, 0.31, 0.0, 0.0),  # alpha
        "a3": (0.90, 0.43, 0.0, 0.0),  # alpha
        "b1": (0.80, 0.60, 0.0, 0.0),  # beta
        "b2": (0.70, 0.71, 0.0, 0.0),  # beta
        "c1": (0.60, 0.80, 0.0, 0.0),  # gamma
    }
    engine = Engine(embedder=_FixedEmbedder(vectors))
    chunks = [
        ChunkRecord("a1", "doc_a", "a.md", "a1", vectors["a1"], {"group": "alpha", "num": 1}, 0),
        ChunkRecord("a2", "doc_a", "a.md", "a2", vectors["a2"], {"group": "alpha", "num": 1.0}, 1),
        ChunkRecord("a3", "doc_a", "a.md", "a3", vectors["a3"], {"group": "alpha", "num": True}, 2),
        ChunkRecord("b1", "doc_b", "b.md", "b1", vectors["b1"], {"group": "beta"}, 0),
        ChunkRecord("b2", "doc_b", "b.md", "b2", vectors["b2"], {"group": "beta", "num": None}, 1),
        ChunkRecord("c1", "doc_c", "c.md", "c1", vectors["c1"], {"group": "gamma"}, 0),
    ]
    engine.backend.upsert_chunks("kb", chunks, embed_model="fixed")
    return engine


def test_per_group_full_partition_and_cap_similar():
    engine = _seed_engine()

    # Full Partition mode: top 2 per source, no global LIMIT
    res = engine.execute(
        "SELECT chunk_id, source FROM kb WHERE content SIMILAR TO 'q' PER source TOP 2;"
    )
    assert [r["chunk_id"] for r in res.rows] == ["a1", "a2", "b1", "b2", "c1"]

    # Cap mode: top 2 per source, global LIMIT 3
    res_cap = engine.execute(
        "SELECT chunk_id, source FROM kb WHERE content SIMILAR TO 'q' PER source TOP 2 LIMIT 3;"
    )
    assert [r["chunk_id"] for r in res_cap.rows] == ["a1", "a2", "b1"]


def test_per_group_metadata_types_and_null_partition():
    engine = _seed_engine()

    # num=1 and num=1.0 share the numeric partition; True is distinct ("bool");
    # missing ("b1", "c1") and None ("b2") share the NULL partition.
    res_opt = engine.execute(
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER num TOP 1;",
        optimize=True,
    )
    res_no_opt = engine.execute(
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER num TOP 1;",
        optimize=False,
    )
    assert [r["chunk_id"] for r in res_opt.rows] == ["a1", "a3", "b1"]
    assert [r["chunk_id"] for r in res_no_opt.rows] == ["a1", "a3", "b1"]


def test_per_group_tie_breaking_matches_prefilter_and_postfilter():
    vectors = {
        "q": (1.0, 0.0, 0.0, 0.0),
        "t1": (0.8, 0.6, 0.0, 0.0),
        "t2": (0.8, 0.6, 0.0, 0.0),
        "t3": (0.8, 0.6, 0.0, 0.0),
        "u1": (0.6, 0.8, 0.0, 0.0),
    }
    engine = Engine(embedder=_FixedEmbedder(vectors))
    chunks = [
        ChunkRecord("t1", "d1", "d1.md", "t1", vectors["t1"], {"tag": "x"}, 0),
        ChunkRecord("t2", "d1", "d1.md", "t2", vectors["t2"], {"tag": "x"}, 1),
        ChunkRecord("t3", "d1", "d1.md", "t3", vectors["t3"], {"tag": "x"}, 2),
        ChunkRecord("u1", "d2", "d2.md", "u1", vectors["u1"], {"tag": "y"}, 0),
    ]
    engine.backend.upsert_chunks("kb", chunks, embed_model="fixed")

    q = "SELECT chunk_id FROM kb WHERE tag IN ('x', 'y') AND content SIMILAR TO 'q' PER tag TOP 2;"
    opt = engine.execute(q, optimize=True)
    no_opt = engine.execute(q, optimize=False)
    assert [r["chunk_id"] for r in opt.rows] == ["t1", "t2", "u1"]
    assert [r["chunk_id"] for r in no_opt.rows] == ["t1", "t2", "u1"]


def test_per_group_keyword_and_hybrid():
    vectors = {
        "python": (1.0, 0.0, 0.0, 0.0),
        "p1": (0.9, 0.1, 0.0, 0.0),
        "p2": (0.8, 0.2, 0.0, 0.0),
        "p3": (0.7, 0.3, 0.0, 0.0),
        "o1": (0.5, 0.5, 0.0, 0.0),
    }
    engine = Engine(embedder=_FixedEmbedder(vectors))
    chunks = [
        ChunkRecord("p1", "d1", "d1.md", "python python python", vectors["p1"], {"g": "A"}, 0),
        ChunkRecord("p2", "d1", "d1.md", "python python", vectors["p2"], {"g": "A"}, 1),
        ChunkRecord("p3", "d1", "d1.md", "python", vectors["p3"], {"g": "A"}, 2),
        ChunkRecord("o1", "d2", "d2.md", "python", vectors["o1"], {"g": "B"}, 0),
    ]
    engine.backend.upsert_chunks("kb", chunks, embed_model="fixed")

    kw = engine.execute(
        "SELECT chunk_id FROM kb WHERE content KEYWORD MATCH 'python' PER g TOP 1;"
    )
    assert [r["chunk_id"] for r in kw.rows] == ["p1", "o1"]

    hyb = engine.execute(
        "SELECT chunk_id FROM kb WHERE content HYBRID MATCH 'python' PER g TOP 2 LIMIT 3;"
    )
    counts = Counter(r["chunk_id"][0] for r in hyb.rows)
    assert len(hyb.rows) == 3
    assert counts["p"] == 2 and counts["o"] == 1


def test_per_group_bypasses_hnsw_for_exact_results():
    engine = _seed_engine()
    q = "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER source TOP 1 LIMIT 3;"
    exact_before = engine.execute(q)

    engine.execute("CREATE VECTOR INDEX ON kb;")
    explain = engine.execute(f"EXPLAIN {q}")
    assert explain.backend_path == "exact window (per-group top-N)"
    assert "ROW_NUMBER() OVER" in (explain.backend_sql or "")
    assert "per_group_window" in explain.applied_rules

    exact_after = engine.execute(q)
    assert [r["chunk_id"] for r in exact_after.rows] == [
        r["chunk_id"] for r in exact_before.rows
    ]


def test_per_group_with_rerank_expand_order_ask_and_cache():
    engine = _seed_engine()

    # RERANK + EXPAND WINDOW + ORDER BY
    res = engine.execute(
        "SELECT chunk_id, source FROM kb "
        "WHERE content SIMILAR TO 'q' "
        "ORDER BY chunk_id ASC "
        "PER source TOP 1 LIMIT 2 "
        "RERANK TOP 2 EXPAND WINDOW 1;"
    )
    assert len(res.rows) == 2

    # Cache key isolates different PER clauses
    r1 = engine.execute(
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER source TOP 1;"
    )
    r2 = engine.execute(
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER source TOP 2;"
    )
    assert r1.cache_hit is False
    assert r2.cache_hit is False
    assert len(r1.rows) == 3
    assert len(r2.rows) == 5

    r1_cached = engine.execute(
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'q' PER source TOP 1;"
    )
    assert r1_cached.cache_hit is True

    # ASK WITH CONTEXT
    ask = engine.execute(
        "ASK 'what is in kb?' WITH CONTEXT ("
        "SELECT chunk_id, content, source FROM kb WHERE content SIMILAR TO 'q' PER source TOP 1"
        ") WITH CITATIONS;"
    )
    assert len(ask.citations) == 3


def test_per_group_with_exclusion_join_and_multi_collection():
    vectors = {
        "q": (1.0, 0.0, 0.0, 0.0),
        "neg": (0.0, 1.0, 0.0, 0.0),
        "a1": (0.99, 0.0, 0.0, 0.0),
        "a2": (0.95, 0.0, 0.0, 0.0),
        "b1": (0.80, 0.0, 0.0, 0.0),
    }
    engine = Engine(embedder=_FixedEmbedder(vectors))
    engine.backend.upsert_chunks(
        "kb1",
        [
            ChunkRecord("a1", "da", "a.md", "a1", vectors["a1"], {"g": "1"}, 0),
            ChunkRecord("a2", "da", "a.md", "a2", vectors["a2"], {"g": "1"}, 1),
        ],
        embed_model="fixed",
    )
    engine.backend.upsert_chunks(
        "kb2",
        [ChunkRecord("b1", "db", "b.md", "b1", vectors["b1"], {"g": "1"}, 0)],
        embed_model="fixed",
    )

    # Multi-collection
    multi = engine.execute(
        "SELECT chunk_id FROM kb1, kb2 WHERE content SIMILAR TO 'q' PER g TOP 2;"
    )
    assert [r["chunk_id"] for r in multi.rows] == ["a1", "a2"]

    # Semantic exclusion
    excl = engine.execute(
        "SELECT chunk_id FROM kb1 WHERE content SIMILAR TO 'q' "
        "AND content NOT SIMILAR TO 'neg' PER g TOP 1;"
    )
    assert [r["chunk_id"] for r in excl.rows] == ["a1"]

    # JOIN
    engine.backend._conn.execute("CREATE TABLE acl (doc_id VARCHAR, allow BOOLEAN)")
    engine.backend._conn.execute("INSERT INTO acl VALUES ('da', TRUE)")
    joined = engine.execute(
        "SELECT kb1.chunk_id, acl.allow FROM kb1 JOIN acl ON kb1.doc_id = acl.doc_id "
        "WHERE acl.allow = TRUE AND content SIMILAR TO 'q' PER g TOP 1;"
    )
    assert [r["chunk_id"] for r in joined.rows] == ["a1"]


def test_per_group_validation_errors():
    with pytest.raises(PlanError, match="RAG search predicate"):
        build_plan(parse("SELECT * FROM kb PER source TOP 2;"))

    with pytest.raises(PlanError, match="metadata"):
        build_plan(parse("SELECT * FROM kb WHERE content SIMILAR TO 'q' PER metadata TOP 2;"))

    for bad in ("0", "-1", "1.5", "TRUE", "'2'"):
        with pytest.raises(PlanError, match="positive integer"):
            build_plan(
                parse(f"SELECT * FROM kb WHERE content SIMILAR TO 'q' PER source TOP {bad};")
            )

    with pytest.raises(ParseError):
        parse("SELECT * FROM kb WHERE content SIMILAR TO 'q' PER source;")
