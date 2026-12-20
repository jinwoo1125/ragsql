import pytest

from ragsql import PlanError, build_plan, parse
from ragsql.ast import BoolExpr, ComparisonPredicate, RagPredicate, RerankClause
from ragsql.planner import (
    AskPlan,
    DropCollectionPlan,
    ExplainPlan,
    IngestPlan,
    Plan,
    SelectPlan,
    ShowCollectionsPlan,
)

SCENARIO_1 = """
INGEST FROM './sample_docs/*.md'
INTO company_docs
CHUNK BY (size = 400, overlap = 50)
EMBED USING 'mock-embed-v1'
WITH METADATA (category = '사내규정', year = 2026);
"""

SCENARIO_2 = """
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND year >= 2025
  AND content SIMILAR TO '연차 이월 규정'
LIMIT 5;
"""

SCENARIO_3 = """
SELECT chunk_id, content, source, SCORE() AS score
FROM company_docs
WHERE category = '사내규정'
  AND content HYBRID MATCH '연차 이월 최대 일수' (vector_weight = 0.6, bm25_weight = 0.4)
LIMIT 20
RERANK BY 'mock-reranker-v1' TOP 5;
"""

SCENARIO_4 = """
ASK '우리 회사 연차 이월은 최대 며칠까지 가능해?'
WITH CONTEXT (
    SELECT chunk_id, content, source
    FROM company_docs
    WHERE category = '사내규정'
      AND content HYBRID MATCH '연차 이월 최대 일수'
    LIMIT 20
    RERANK TOP 5
)
USING MODEL 'gpt-4o-mini'
WITH CITATIONS;
"""

SCENARIO_5 = """
EXPLAIN ANALYZE
SELECT chunk_id, content, SCORE() AS score
FROM company_docs
WHERE content HYBRID MATCH '연차 이월'
LIMIT 10
RERANK TOP 3;
"""


def plan(sql: str, optimize: bool = True) -> Plan:
    return build_plan(parse(sql), optimize=optimize)


def select_plan(sql: str, optimize: bool = True) -> SelectPlan:
    p = plan(sql, optimize)
    assert isinstance(p, SelectPlan)
    return p


# --- Representative scenarios ---


@pytest.mark.parametrize("optimize", [True, False])
def test_scenario_1_ingest(optimize: bool) -> None:
    assert plan(SCENARIO_1, optimize) == IngestPlan(
        source="./sample_docs/*.md",
        collection="company_docs",
        chunk_size=400,
        chunk_overlap=50,
        embed_model="mock-embed-v1",
        metadata={"category": "사내규정", "year": 2026},
    )


def test_scenario_2_optimized() -> None:
    p = select_plan(SCENARIO_2)
    assert p.applied_rules == ("metadata_prefilter_pushdown", "semantic_cache_lookup")
    assert p.filter_mode == "prefilter"
    assert p.use_semantic_cache is True
    assert p.metadata_filter == BoolExpr(
        op="AND",
        operands=(
            ComparisonPredicate("category", "=", "사내규정"),
            ComparisonPredicate("year", ">=", 2025),
        ),
    )
    assert p.search == RagPredicate("content", "similar", "연차 이월 규정")
    assert (p.vector_weight, p.bm25_weight) == (None, None)
    assert p.candidate_limit == 5
    assert p.rerank is None
    assert p.adaptive_rerank is False
    assert p.adaptive_rerank_margin is None


def test_scenario_2_unoptimized() -> None:
    p = select_plan(SCENARIO_2, optimize=False)
    assert p.applied_rules == ()
    assert p.filter_mode == "postfilter"
    assert p.use_semantic_cache is False
    assert p.candidate_limit == 5


def test_scenario_3_optimized() -> None:
    p = select_plan(SCENARIO_3)
    assert p.applied_rules == (
        "metadata_prefilter_pushdown",
        "semantic_cache_lookup",
        "adaptive_rerank",
    )
    assert p.filter_mode == "prefilter"
    assert p.metadata_filter == ComparisonPredicate("category", "=", "사내규정")
    assert (p.vector_weight, p.bm25_weight) == (0.6, 0.4)
    assert p.candidate_limit == 20
    assert p.rerank == RerankClause(top_k=5, model="mock-reranker-v1")
    assert p.adaptive_rerank is True
    assert p.adaptive_rerank_margin == 0.15


def test_scenario_3_unoptimized() -> None:
    p = select_plan(SCENARIO_3, optimize=False)
    assert p.applied_rules == ()
    assert p.filter_mode == "postfilter"
    assert p.use_semantic_cache is False
    assert p.adaptive_rerank is False
    assert p.adaptive_rerank_margin is None
    assert p.candidate_limit == 20


def test_scenario_4_ask_optimized() -> None:
    p = plan(SCENARIO_4)
    assert isinstance(p, AskPlan)
    assert p.question == "우리 회사 연차 이월은 최대 며칠까지 가능해?"
    assert p.model == "gpt-4o-mini"
    assert p.with_citations is True
    assert p.use_semantic_cache is True
    assert p.applied_rules == (
        "metadata_prefilter_pushdown",
        "semantic_cache_lookup",
        "adaptive_rerank",
    )
    ctx = p.context
    assert ctx.applied_rules == p.applied_rules
    assert (ctx.vector_weight, ctx.bm25_weight) == (0.7, 0.3)
    assert ctx.candidate_limit == 20
    assert ctx.rerank == RerankClause(top_k=5)
    assert ctx.filter_mode == "prefilter"


def test_scenario_4_ask_unoptimized() -> None:
    p = plan(SCENARIO_4, optimize=False)
    assert isinstance(p, AskPlan)
    assert p.use_semantic_cache is False
    assert p.applied_rules == ()
    assert p.context.filter_mode == "postfilter"
    assert p.context.adaptive_rerank is False


def test_scenario_5_explain_analyze_optimized() -> None:
    p = plan(SCENARIO_5)
    assert isinstance(p, ExplainPlan)
    assert p.analyze is True
    inner = p.plan
    assert isinstance(inner, SelectPlan)
    assert inner.applied_rules == ("semantic_cache_lookup", "adaptive_rerank")
    assert inner.metadata_filter is None
    assert inner.filter_mode is None
    assert inner.candidate_limit == 10
    assert inner.rerank == RerankClause(top_k=3)


def test_scenario_5_explain_analyze_unoptimized() -> None:
    p = plan(SCENARIO_5, optimize=False)
    assert isinstance(p, ExplainPlan)
    assert isinstance(p.plan, SelectPlan)
    assert p.plan.applied_rules == ()
    assert p.plan.adaptive_rerank is False
    assert p.plan.candidate_limit == 10


# --- Optimizer rules ---


@pytest.mark.parametrize(
    ("top_k", "optimized", "unoptimized"),
    [(3, 20, 100), (15, 60, 150)],
)
def test_candidate_pruning_without_limit(top_k: int, optimized: int, unoptimized: int) -> None:
    sql = f"SELECT * FROM kb WHERE content SIMILAR TO 'q' RERANK TOP {top_k}"
    p = select_plan(sql)
    assert p.candidate_limit == optimized
    assert p.applied_rules == ("semantic_cache_lookup", "adaptive_rerank", "candidate_pruning")
    assert select_plan(sql, optimize=False).candidate_limit == unoptimized


def test_no_limit_no_rerank_is_unbounded() -> None:
    p = select_plan("SELECT * FROM kb WHERE content SIMILAR TO 'q'")
    assert p.candidate_limit is None
    assert p.applied_rules == ("semantic_cache_lookup",)


def test_filter_only_select_has_no_rag_rules() -> None:
    p = select_plan("SELECT * FROM kb WHERE category = 'a' LIMIT 3")
    assert p.metadata_filter == ComparisonPredicate("category", "=", "a")
    assert p.search is None
    assert p.filter_mode is None
    assert p.use_semantic_cache is False
    assert p.applied_rules == ()


def test_select_without_where() -> None:
    p = select_plan("SELECT * FROM kb")
    assert (p.metadata_filter, p.search, p.applied_rules) == (None, None, ())


def test_nested_and_is_flattened() -> None:
    p = select_plan("SELECT * FROM kb WHERE a = 1 AND (b = 2 AND content SIMILAR TO 'x')")
    assert p.search == RagPredicate("content", "similar", "x")
    assert p.metadata_filter == BoolExpr(
        op="AND",
        operands=(ComparisonPredicate("a", "=", 1), ComparisonPredicate("b", "=", 2)),
    )


def test_or_among_metadata_filters_is_allowed() -> None:
    p = select_plan("SELECT * FROM kb WHERE (a = 1 OR a = 2) AND content KEYWORD MATCH 'x'")
    assert p.search == RagPredicate("content", "keyword", "x")
    assert p.metadata_filter == BoolExpr(
        op="OR",
        operands=(ComparisonPredicate("a", "=", 1), ComparisonPredicate("a", "=", 2)),
    )
    assert p.applied_rules[0] == "metadata_prefilter_pushdown"


def test_limit_equal_to_top_is_allowed() -> None:
    sql = "SELECT * FROM kb WHERE content SIMILAR TO 'q' LIMIT 5 RERANK TOP 5"
    assert select_plan(sql).candidate_limit == 5


def test_rerank_without_search_predicate_rejected() -> None:
    with pytest.raises(PlanError, match="RERANK requires"):
        plan("SELECT * FROM kb LIMIT 5 RERANK TOP 3")


def test_hybrid_weights_accept_ints() -> None:
    sql = "SELECT * FROM kb WHERE content HYBRID MATCH 'q' (vector_weight = 1, bm25_weight = 0)"
    p = select_plan(sql)
    assert (p.vector_weight, p.bm25_weight) == (1.0, 0.0)


# --- Validation errors ---


@pytest.mark.parametrize(
    "where",
    [
        "content SIMILAR TO 'a' AND content KEYWORD MATCH 'b'",
        "content SIMILAR TO 'a' OR content KEYWORD MATCH 'b'",
        "a = 1 AND (content SIMILAR TO 'a' AND content HYBRID MATCH 'b')",
    ],
)
def test_multiple_rag_predicates_rejected(where: str) -> None:
    with pytest.raises(PlanError):
        plan(f"SELECT * FROM kb WHERE {where}")


@pytest.mark.parametrize(
    "where",
    [
        "a = 1 OR content SIMILAR TO 'x'",
        "b = 2 AND (a = 1 OR content SIMILAR TO 'x')",
    ],
)
def test_or_combined_rag_predicate_rejected(where: str) -> None:
    with pytest.raises(PlanError, match="OR"):
        plan(f"SELECT * FROM kb WHERE {where}")


@pytest.mark.parametrize(
    "options",
    [
        "alpha = 0.5",
        "vector_weight = 'high'",
        "vector_weight = TRUE",
        "vector_weight = -0.1",
        "bm25_weight = -1",
        "vector_weight = 0, bm25_weight = 0",
    ],
)
def test_invalid_hybrid_options_rejected(options: str) -> None:
    with pytest.raises(PlanError, match="HYBRID MATCH"):
        plan(f"SELECT * FROM kb WHERE content HYBRID MATCH 'q' ({options})")


@pytest.mark.parametrize(
    "options",
    [
        "size = 400, stride = 10",
        "size = 400.0",
        "size = TRUE",
        "overlap = 'x'",
        "size = 0",
        "size = -5",
        "size = 100, overlap = -1",
        "size = 100, overlap = 100",
        "size = 40",  # default overlap 50 >= size
    ],
)
def test_invalid_chunk_options_rejected(options: str) -> None:
    with pytest.raises(PlanError, match="CHUNK BY"):
        plan(f"INGEST FROM 'a.md' INTO kb CHUNK BY ({options})")


@pytest.mark.parametrize(
    ("tail", "match"),
    [
        ("LIMIT 0", "LIMIT"),
        ("LIMIT -1", "LIMIT"),
        ("RERANK TOP 0", "RERANK TOP"),
        ("LIMIT 3 RERANK TOP 5", "LIMIT"),
    ],
)
def test_invalid_limit_and_top_rejected(tail: str, match: str) -> None:
    with pytest.raises(PlanError, match=match):
        plan(f"SELECT * FROM kb WHERE content SIMILAR TO 'q' {tail}")


def test_validation_applies_inside_ask_and_explain() -> None:
    with pytest.raises(PlanError):
        plan("ASK 'q' WITH CONTEXT (SELECT * FROM kb LIMIT 0)")
    with pytest.raises(PlanError):
        plan("EXPLAIN SELECT * FROM kb WHERE a = 1 OR content SIMILAR TO 'x'")


# --- Other statements ---


def test_ingest_defaults() -> None:
    assert plan("INGEST FROM 'a.md' INTO kb") == IngestPlan(
        source="a.md", collection="kb", chunk_size=500, chunk_overlap=50
    )


def test_ask_minimal() -> None:
    p = plan("ASK 'q' WITH CONTEXT (SELECT * FROM kb WHERE category = 'x')")
    assert isinstance(p, AskPlan)
    assert (p.model, p.with_citations) == (None, False)
    assert p.use_semantic_cache is True
    assert p.applied_rules == ("semantic_cache_lookup",)
    assert p.context.use_semantic_cache is False


def test_explain_without_analyze() -> None:
    p = plan("EXPLAIN SHOW COLLECTIONS")
    assert p == ExplainPlan(plan=ShowCollectionsPlan(), analyze=False)


def test_show_and_drop_collections() -> None:
    assert plan("SHOW COLLECTIONS") == ShowCollectionsPlan()
    assert plan("DROP COLLECTION kb") == DropCollectionPlan(collection="kb")


@pytest.mark.parametrize("op", ["SIMILAR TO 'x'", "KEYWORD MATCH 'x'", "HYBRID MATCH 'x'"])
def test_rag_search_only_on_content_column(op: str) -> None:
    with pytest.raises(PlanError, match="only support the 'content' column"):
        build_plan(parse(f"SELECT * FROM d WHERE source {op}"))
    assert isinstance(build_plan(parse(f"SELECT * FROM d WHERE content {op}")), SelectPlan)


@pytest.mark.parametrize("columns", ["score, SCORE()", "source AS x, content AS x"])
def test_duplicate_output_columns(columns: str) -> None:
    with pytest.raises(PlanError, match="Duplicate output column"):
        plan(f"SELECT {columns} FROM docs")
