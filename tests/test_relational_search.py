import os

import pytest

from ragsql.backends import ChunkRecord, DuckDBBackend
from ragsql.engine import Engine
from ragsql.planner import PlanError
from ragsql.providers import MockEmbeddingProvider


class CountingEmbedder(MockEmbeddingProvider):
    calls = 0

    def embed(self, texts, *, model=None):
        self.calls += 1
        return [(1.0, 0.0) for _ in texts]


def chunk(key, content, vector=(1.0, 0.0)):
    return ChunkRecord(key, key, f"{key}.txt", content, vector)


@pytest.fixture
def engine():
    backend = DuckDBBackend()
    engine = Engine(backend=backend, embedder=CountingEmbedder())
    try:
        yield engine
    finally:
        engine.close()


def seed_acl(engine):
    engine.backend.upsert_chunks(
        "kb",
        [
            chunk("secret", "private answer"),
            chunk("old", "public notes", (0.8, 0.6)),
            chunk("new", "public answer", (0.6, 0.8)),
        ],
        embed_model="mini",
    )
    conn = engine.backend._conn
    conn.execute("CREATE TABLE acl (doc VARCHAR COLLATE nocase, principal VARCHAR, label VARCHAR)")
    conn.execute(
        "INSERT INTO acl VALUES ('SECRET', 'alice', 'bad key case'),"
        "('secret', 'Alice', 'private'), ('old', 'alice', 'legacy'),"
        "('old', 'alice', 'legacy'), ('new', 'alice', 'current'), (NULL, 'alice', 'null')"
    )
    return conn


ACL = "FROM kb JOIN acl ON kb.doc_id = acl.doc WHERE acl.principal = 'alice'"


@pytest.mark.parametrize("optimize", [True, False])
def test_acl_membership_is_checked_before_topk(engine, optimize):
    conn = seed_acl(engine)
    # The ACL must come from the same persistent schema as the collection.
    conn.execute(
        """CREATE TEMP TABLE acl AS SELECT 'secret' AS doc, 'alice' AS principal,
        'wrong' AS "label" """
    )
    query = f"SELECT kb.doc_id, acl.label {ACL} AND content SIMILAR TO 'q' LIMIT 1"
    result = engine.execute(query, optimize=optimize)
    assert result.rows == ({"doc_id": "old", "label": "legacy"},)

    conn.execute("DELETE FROM memory.main.acl WHERE doc = 'old'")
    result = engine.execute(query, optimize=optimize)
    assert result.rows == ({"doc_id": "new", "label": "current"},)
    assert not result.cache_hit
    assert engine.execute(query.replace("'alice'", "'nobody'")).rows == ()


def test_acl_projection_reads_only_matching_winners(engine):
    conn = seed_acl(engine)
    query = f"SELECT kb.doc_id, acl.label AS classification {ACL}"
    conn.execute("INSERT INTO acl VALUES ('new', 'alice', 'second'), ('old', 'bob', 'private')")
    limited = query + " AND content SIMILAR TO 'q' LIMIT 1"
    assert engine.execute(limited).rows == ({"doc_id": "old", "classification": "legacy"},)
    assert engine.execute(f"SELECT doc_id {ACL} ORDER BY doc_id").rows == (
        {"doc_id": "new"},
        {"doc_id": "old"},
    )
    with pytest.raises(PlanError, match="ambiguous"):
        engine.execute(query)
    with pytest.raises(PlanError, match="Unknown JOIN column"):
        engine.execute(f"SELECT acl.missing {ACL} AND content SIMILAR TO 'q'")
    assert engine.execute(limited).rows[0]["classification"] == "legacy"


def test_acl_ask_rechecks_and_does_not_forward_denied_text(engine):
    conn = seed_acl(engine)
    query = f"ASK 'q' WITH CONTEXT (SELECT content {ACL} AND content SIMILAR TO 'q' LIMIT 1)"
    query += " WITH CITATIONS"
    assert [c.chunk_id for c in engine.execute(query).citations] == ["old"]
    conn.execute("DELETE FROM acl WHERE principal = 'alice'")
    assert engine.execute(query).citations == ()


def test_acl_explain_and_indexed_search(engine):
    seed_acl(engine)
    if not engine.backend._load_vss():
        if os.environ.get("RAGSQL_REQUIRE_VSS") == "1":
            pytest.fail(engine.backend._vss_error)
        pytest.skip("DuckDB VSS extension unavailable")
    engine.execute("CREATE VECTOR INDEX ON kb")
    query = f"SELECT doc_id, acl.label {ACL} AND content SIMILAR TO 'q' LIMIT 2"
    planned = engine.execute(f"EXPLAIN {query}")
    analyze = engine.execute(f"EXPLAIN ANALYZE {query}", debug=True)
    for result in (planned, analyze):
        steps = [step.name for step in result.steps]
        assert steps.index("PreSearchSemiJoin") < steps.index("BackendRetrieval")
        assert steps.index("BackendRetrieval") < steps.index("LateJoin")
        assert "pre-search semijoin" in result.backend_path
        assert "query_table(" in result.backend_sql
        assert "list_cosine_similarity(" in result.backend_sql
    assert [r["doc_id"] for r in analyze.result.rows] == ["old", "new"]
    assert len(analyze.result.score_details) == 2


@pytest.mark.parametrize(
    ("embed_model", "vector"), [("different", (1.0, 0.0)), ("mini", (1.0, 0.0, 0.0))]
)
def test_embedding_mismatch_fails_before_provider_calls(engine, embed_model, vector):
    engine.backend.upsert_chunks("a", [chunk("a", "apple")], embed_model="mini")
    engine.backend.upsert_chunks("b", [chunk("b", "apple", vector)], embed_model=embed_model)
    for prefix in ("", "EXPLAIN ", "EXPLAIN ANALYZE "):
        for search in ("SIMILAR TO", "HYBRID MATCH"):
            with pytest.raises(PlanError, match="same model and dimension"):
                engine.execute(f"{prefix}SELECT * FROM a, b WHERE content {search} 'apple'")
    assert engine.embedder.calls == 0
    keyword = engine.execute("SELECT doc_id FROM a, b WHERE content KEYWORD MATCH 'apple'")
    assert keyword.rows == ({"doc_id": "a"}, {"doc_id": "b"})


@pytest.mark.parametrize("search", ["KEYWORD MATCH", "HYBRID MATCH"])
def test_collection_rrf_merges_ranks_and_duplicate_chunks(engine, search):
    engine.backend.upsert_chunks(
        "a",
        [chunk("one", "apple apple apple"), chunk("shared", "apple manual")],
        embed_model="mini",
    )
    engine.backend.upsert_chunks(
        "b", [chunk("two", "apple apple"), chunk("shared", "apple manual")], embed_model="mini"
    )
    clause = f"WHERE content {search} 'apple'"
    ids_by_collection = [
        [r["doc_id"] for r in engine.execute(f"SELECT doc_id FROM {name} {clause}").rows]
        for name in ("a", "b")
    ]
    query = f"SELECT doc_id, SCORE() FROM a,b {clause} LIMIT 2"
    result = engine.execute(f"EXPLAIN ANALYZE {query}", debug=True)
    assert result.result.rows[0]["doc_id"] == "shared"
    assert result.result.rows[0]["score"] == pytest.approx(
        sum(1 / (61 + ids.index("shared")) for ids in ids_by_collection)
    )
    assert len(result.result.score_details) == 2
    assert "-- a\n" in result.backend_sql and "-- b\n" in result.backend_sql
    merge = next(step for step in result.steps if step.name == "CollectionMerge")
    assert "RRF (k=60)" in merge.detail and "depth=20" in merge.detail


def test_vector_collection_merge_is_raw_cosine_and_embeds_once(engine):
    engine.backend.upsert_chunks("a", [chunk("one", "first", (0.8, 0.6))], embed_model="mini")
    engine.backend.upsert_chunks(
        "b",
        [chunk("two", "second"), chunk("three", "third", (0.6, 0.8))],
        embed_model="mini",
    )
    query = "SELECT doc_id, SCORE() FROM a, b WHERE content SIMILAR TO 'q' LIMIT 2"
    assert engine.execute(query).rows == (
        {"doc_id": "two", "score": 1.0},
        {"doc_id": "one", "score": pytest.approx(0.8)},
    )
    assert engine.embedder.calls == 1
    planned = engine.execute(f"EXPLAIN {query}")
    assert any(
        step.name == "CollectionMerge" and "raw cosine" in step.detail for step in planned.steps
    )
