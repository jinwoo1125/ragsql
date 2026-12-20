from collections.abc import Sequence
from contextlib import closing

import pytest

from ragsql import Engine, PlanError
from ragsql.backends import ChunkRecord
from ragsql.engine import ExplainResult, QueryResult


class PairEmbedder:
    def __init__(self, vectors: dict[str, tuple[float, ...]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[tuple[float, ...]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]


@pytest.fixture
def engine():
    embedder = PairEmbedder(
        {
            "Python async": (1.0, 0.0),
            "Django Celery": (0.0, 1.0),
            "비동기 Python API": (1.0, 0.0),
            "장고 Celery 작업 큐": (0.0, 1.0),
        }
    )
    with closing(Engine(embedder=embedder)) as value:
        value.backend.upsert_chunks(
            "kb",
            [
                ChunkRecord("api", "d1", "a.md", "FastAPI asyncio", (0.96, 0.28), {"team": "eng"}),
                ChunkRecord("queue", "d2", "b.md", "Django Celery", (0.6, 0.8), {"team": "eng"}),
                ChunkRecord("tie", "d3", "c.md", "Django with async", (1.0, 1.0), {"team": "eng"}),
                ChunkRecord("near", "d4", "d.md", "비동기 API", (0.8, 0.6), {"team": "eng"}),
                ChunkRecord("other", "d5", "e.md", "External API", (1.0, 0.0), {"team": "sales"}),
            ],
            embed_model="example",
        )
        yield value


@pytest.mark.parametrize(
    ("positive", "negative"),
    [
        ("Python async", "Django Celery"),
        ("비동기 Python API", "장고 Celery 작업 큐"),
    ],
)
def test_exclusion_preserves_positive_scores_and_batches_queries(engine, positive, negative):
    where = (
        f"content NOT SIMILAR TO '{negative}' AND team = 'eng' AND content SIMILAR TO '{positive}'"
    )
    sql = f"SELECT chunk_id, SCORE() FROM kb WHERE {where} LIMIT 10"
    for optimized in (True, False):
        engine.embedder.calls.clear()
        result = engine.execute(sql, optimize=optimized, debug=True)
        assert isinstance(result, QueryResult)
        assert [row["chunk_id"] for row in result.rows] == ["api", "near"]
        assert [row["score"] for row in result.rows] == pytest.approx([0.96, 0.8])
        assert not result.cache_hit
        assert engine.embedder.calls == [[positive, negative]]
        assert result.score_details is not None
        assert [d.retrieval_rank for d in result.score_details] == [1, 2]
        assert [d.exclusion_score for d in result.score_details] == pytest.approx([0.28, 0.6])
        assert [d.semantic_margin for d in result.score_details] == pytest.approx([0.68, 0.2])

    sql_with_delta = sql.replace(f"'{negative}'", f"'{negative}' (delta = 0.3)")
    assert [row["chunk_id"] for row in engine.execute(sql_with_delta).rows] == ["api"]


def test_exclusion_explain_and_ask(engine):
    sql = (
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'Python async' "
        "AND content NOT SIMILAR TO 'Django Celery' AND team = 'eng' LIMIT 1"
    )
    plan = engine.execute("EXPLAIN " + sql)
    assert isinstance(plan, ExplainResult)
    assert "semantic_exclusion" in plan.applied_rules
    assert "pos - neg > ?" in plan.backend_sql
    assert "DOUBLE" in plan.backend_path
    assert engine.embedder.calls == []
    analyzed = engine.execute("EXPLAIN ANALYZE " + sql, debug=True)
    assert isinstance(analyzed, ExplainResult)
    embed = next(step for step in analyzed.steps if step.name == "EmbedQuery")
    assert (embed.input_count, embed.output_count) == (2, 2)
    assert "margin > 0.0" in next(
        step.detail for step in analyzed.steps if step.name == "BackendRetrieval"
    )
    assert analyzed.result.score_details[0].semantic_margin == pytest.approx(0.68)
    assert engine.embedder.calls == [["Python async", "Django Celery"]]
    engine.embedder.calls.clear()
    ask = engine.execute("ASK 'Python async' WITH CONTEXT (" + sql + ") WITH CITATIONS")
    assert [c.chunk_id for c in ask.citations] == ["api"]
    assert engine.embedder.calls == [["Python async", "Django Celery"]]


def test_exclusion_honors_the_acl_before_limiting(engine):
    engine.backend._conn.execute(
        "CREATE TABLE acl AS SELECT * FROM (VALUES "
        "('d2', 'alice', 'excluded'), ('d4', 'alice', 'allowed'), "
        "('d1', 'bob', 'denied')) AS rights(doc, principal, label)"
    )
    result = engine.execute(
        "SELECT kb.doc_id, acl.label FROM kb JOIN acl ON kb.doc_id = acl.doc "
        "WHERE acl.principal = 'alice' AND content SIMILAR TO 'Python async' "
        "AND content NOT SIMILAR TO 'Django Celery' LIMIT 1",
        optimize=False,
    )
    assert result.rows == ({"doc_id": "d4", "label": "allowed"},)


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("content NOT SIMILAR TO 'x'", "requires a positive SIMILAR TO"),
        ("content KEYWORD MATCH 'q' AND content NOT SIMILAR TO 'x'", "requires a positive"),
        ("content SIMILAR TO 'q' OR content NOT SIMILAR TO 'x'", "OR-combining"),
        (
            "content SIMILAR TO 'q' AND content NOT SIMILAR TO 'x' AND content NOT SIMILAR TO 'y'",
            "At most one NOT SIMILAR TO",
        ),
        ("content SIMILAR TO 'q' AND source NOT SIMILAR TO 'x'", "only supports"),
        ("content SIMILAR TO 'q' AND content NOT SIMILAR TO 'x' (delta = TRUE)", "finite number"),
        ("content SIMILAR TO 'q' AND content NOT SIMILAR TO 'x' (gamma = 1)", "only the delta"),
    ],
)
def test_invalid_exclusion_fails_during_planning(engine, where, message):
    with pytest.raises(PlanError, match=message):
        engine.execute("SELECT * FROM kb WHERE " + where)
    assert engine.embedder.calls == []
