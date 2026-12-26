"""Semantic validation and rule-based RAG query optimizer for RAGSQL v0.1."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal, TypeAlias, cast

from ragsql.ast import (
    AskStatement,
    BoolExpr,
    ColumnExpr,
    ComparisonPredicate,
    DeleteStatement,
    DropCollectionStatement,
    ExplainStatement,
    IngestStatement,
    LikePredicate,
    NotExpr,
    OrderBy,
    Predicate,
    Projection,
    RagPredicate,
    RerankClause,
    ScalarValue,
    ScoreExpr,
    SelectStatement,
    SemiJoinPredicate,
    ShowCollectionsStatement,
    Statement,
    VectorIndexStatement,
)
from ragsql.chunker import CHUNK_PREFIXES, CHUNK_STRATEGIES

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_VECTOR_WEIGHT = 0.7
DEFAULT_BM25_WEIGHT = 0.3
DEFAULT_HYBRID_FUSION = "weighted"
DEFAULT_RRF_K = 60
HYBRID_FUSIONS = ("weighted", "rrf")
ADAPTIVE_RERANK_MARGIN = 0.15


class PlanError(ValueError):
    """Raised when a parsed RAGSQL statement is semantically invalid."""


# --- Plans ---


@dataclass(frozen=True)
class TabularOptions:
    text_col: str
    id_col: str | None = None
    metadata_cols: tuple[str, ...] | None = None
    format: str | None = None


@dataclass(frozen=True)
class IngestPlan:
    source: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    embed_model: str | None = None
    metadata: dict[str, ScalarValue] = field(default_factory=dict)
    sync: bool = False
    respect_gitignore: bool = True  # WITH (respect_gitignore = false) reads ignored files (#83)
    chunk_strategy: str = "size"  # CHUNK BY (strategy = 'markdown') splits at headings (#80)
    chunk_prefix: str = "none"  # CHUNK BY (prefix = 'title' | 'path') (#80)
    tabular: TabularOptions | None = None


@dataclass(frozen=True)
class SemanticExclusion:
    query: str
    delta: float = 0.0


@dataclass(frozen=True)
class PerGroupPlan:
    column: str
    top_n: int


@dataclass(frozen=True)
class SelectPlan:
    collection: str
    projections: tuple[Projection, ...]
    metadata_filter: Predicate | None = None
    search: RagPredicate | None = None
    vector_weight: float | None = None  # hybrid search only
    bm25_weight: float | None = None  # hybrid search only
    hybrid_fusion: Literal["weighted", "rrf"] | None = None  # hybrid search only
    rrf_k: int | None = None  # hybrid search with fusion = 'rrf' only
    filter_mode: Literal["prefilter", "postfilter"] | None = None  # filter + search only
    candidate_limit: int | None = None  # first-stage candidates; None = unbounded
    rerank: RerankClause | None = None
    adaptive_rerank: bool = False
    adaptive_rerank_margin: float | None = None
    order_by: OrderBy | None = None
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()
    # EXPAND WINDOW n: merge each final hit with its n neighbouring chunks in its document.
    expand_window: int | None = None
    other_collections: tuple[str, ...] = ()
    join: SemiJoinPredicate | None = None
    join_columns: tuple[str, ...] = ()
    exclusion: SemanticExclusion | None = None
    per_group: PerGroupPlan | None = None


@dataclass(frozen=True)
class AskPlan:
    question: str
    context: SelectPlan
    model: str | None = None
    with_citations: bool = False
    use_semantic_cache: bool = False
    applied_rules: tuple[str, ...] = ()  # ASK-level rules plus the context plan's rules
    abstain_below: float | None = None


@dataclass(frozen=True)
class ShowCollectionsPlan:
    pass


@dataclass(frozen=True)
class DropCollectionPlan:
    collection: str


@dataclass(frozen=True)
class DeletePlan:
    collection: str
    metadata_filter: Predicate | None = None  # None deletes every chunk


@dataclass(frozen=True)
class VectorIndexPlan:
    """Turn the approximate (HNSW) vector index of a collection on or off (#12)."""

    collection: str
    create: bool


ExecutablePlan: TypeAlias = (
    IngestPlan
    | SelectPlan
    | AskPlan
    | ShowCollectionsPlan
    | DropCollectionPlan
    | DeletePlan
    | VectorIndexPlan
)


@dataclass(frozen=True)
class ExplainPlan:
    plan: ExecutablePlan
    analyze: bool = False


Plan: TypeAlias = ExecutablePlan | ExplainPlan


# --- Planning ---


def build_plan(stmt: Statement, *, optimize: bool = True, adaptive_rerank: bool = True) -> Plan:
    """Validate a statement and build its (optionally optimized) execution plan."""
    match stmt:
        case ExplainStatement():
            inner = build_plan(stmt.statement, optimize=optimize, adaptive_rerank=adaptive_rerank)
            assert not isinstance(inner, ExplainPlan)  # grammar forbids nested EXPLAIN
            return ExplainPlan(plan=inner, analyze=stmt.analyze)
        case IngestStatement():
            return _plan_ingest(stmt)
        case SelectStatement():
            return _plan_select(stmt, optimize, adaptive_rerank)
        case AskStatement():
            return _plan_ask(stmt, optimize, adaptive_rerank)
        case ShowCollectionsStatement():
            return ShowCollectionsPlan()
        case DropCollectionStatement():
            return DropCollectionPlan(collection=stmt.collection.lower())
        case DeleteStatement():
            return _plan_delete(stmt)
        case VectorIndexStatement():
            return VectorIndexPlan(collection=stmt.collection.lower(), create=stmt.create)
    raise PlanError(f"Unsupported statement: {type(stmt).__name__}")


def _plan_ingest(stmt: IngestStatement) -> IngestPlan:
    opts = stmt.chunk_options
    unknown = set(opts) - {"size", "overlap", "strategy", "prefix"}
    if unknown:
        raise PlanError(f"Unknown CHUNK BY option(s): {', '.join(sorted(unknown))}")
    size = opts.get("size", DEFAULT_CHUNK_SIZE)
    overlap = opts.get("overlap", DEFAULT_CHUNK_OVERLAP)
    if type(size) is not int or type(overlap) is not int:  # excludes bool and float
        raise PlanError(f"CHUNK BY size/overlap must be integers, got {size!r}/{overlap!r}")
    if size <= 0:
        raise PlanError(f"CHUNK BY size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise PlanError(f"CHUNK BY overlap must satisfy 0 <= overlap < size, got {overlap}")
    strategy = opts.get("strategy", "size")
    if strategy not in CHUNK_STRATEGIES:
        raise PlanError(
            f"CHUNK BY strategy must be one of {', '.join(map(repr, CHUNK_STRATEGIES))}, "
            f"got {strategy!r}"
        )
    prefix = opts.get("prefix", "none")
    if prefix not in CHUNK_PREFIXES:
        raise PlanError(
            f"CHUNK BY prefix must be one of {', '.join(map(repr, CHUNK_PREFIXES))}, got {prefix!r}"
        )
    unknown = set(stmt.options) - {
        "respect_gitignore",
        "text_col",
        "id_col",
        "metadata_cols",
        "format",
    }
    if unknown:
        raise PlanError(f"Unknown INGEST WITH option(s): {', '.join(sorted(unknown))}")
    respect_gitignore = stmt.options.get("respect_gitignore", True)
    if type(respect_gitignore) is not bool:
        raise PlanError(f"respect_gitignore must be TRUE or FALSE, got {respect_gitignore!r}")
    return IngestPlan(
        source=stmt.source,
        collection=stmt.collection.lower(),
        chunk_size=size,
        chunk_overlap=overlap,
        embed_model=stmt.embed_model,
        metadata=dict(stmt.metadata),
        sync=stmt.sync,
        respect_gitignore=respect_gitignore,
        chunk_strategy=str(strategy),
        chunk_prefix=str(prefix),
        tabular=_plan_tabular(stmt.options),
    )


def _plan_tabular(options: dict[str, ScalarValue]) -> TabularOptions | None:
    tabular_keys = options.keys() & {"text_col", "id_col", "metadata_cols", "format"}
    if not tabular_keys:
        return None
    text_col = options.get("text_col")
    if not isinstance(text_col, str) or not text_col.strip():
        raise PlanError("Tabular INGEST requires a non-empty text_col string")
    id_col = options.get("id_col")
    if id_col is not None and (not isinstance(id_col, str) or not id_col.strip()):
        raise PlanError("id_col must be a non-empty string")
    if id_col == text_col:
        raise PlanError("text_col and id_col must name different columns")
    metadata = options.get("metadata_cols")
    if metadata is not None and not isinstance(metadata, str):
        raise PlanError("metadata_cols must be a comma-separated string")
    metadata_cols = None
    if metadata is not None:
        metadata_cols = (
            tuple(col.strip() for col in metadata.split(",")) if metadata.strip() else ()
        )
        if any(not col for col in metadata_cols) or len(set(metadata_cols)) != len(metadata_cols):
            raise PlanError("metadata_cols must name distinct columns")
    format_ = options.get("format")
    if format_ is not None and format_ not in ("csv", "parquet", "dataframe"):
        raise PlanError("format must be 'csv', 'parquet', or 'dataframe'")
    return TabularOptions(text_col, id_col, metadata_cols, format_)


def _plan_select(stmt: SelectStatement, optimize: bool, enable_adaptive_rerank: bool) -> SelectPlan:
    stmt, join, join_columns = _plan_join(stmt)
    metadata_filter, search, exclusion = _split_where(stmt.where)
    vector_weight, bm25_weight, hybrid_fusion, rrf_k = _hybrid_options(search)

    if stmt.limit is not None and stmt.limit <= 0:
        raise PlanError(f"LIMIT must be > 0, got {stmt.limit}")
    rerank = stmt.rerank
    if rerank is not None and search is None:
        raise PlanError(
            "RERANK requires a RAG search predicate "
            "(SIMILAR TO, KEYWORD MATCH, or HYBRID MATCH) in WHERE"
        )
    if rerank is not None and rerank.top_k <= 0:
        raise PlanError(f"RERANK TOP must be > 0, got {rerank.top_k}")
    if rerank is not None and stmt.limit is not None and stmt.limit < rerank.top_k:
        raise PlanError(
            f"LIMIT ({stmt.limit}) must be >= RERANK TOP ({rerank.top_k}): "
            "reranking cannot return more candidates than were retrieved"
        )
    expand_window = stmt.expand_window
    if expand_window is not None and (type(expand_window) is not int or expand_window < 1):
        raise PlanError(f"EXPAND WINDOW must be a positive integer, got {expand_window!r}")

    per_group: PerGroupPlan | None = None
    if stmt.per_group is not None:
        if search is None:
            raise PlanError(
                "PER ... TOP requires a RAG search predicate "
                "(SIMILAR TO, KEYWORD MATCH, or HYBRID MATCH) in WHERE"
            )
        if stmt.per_group.column == "metadata":
            raise PlanError("PER ... TOP cannot partition by 'metadata'")
        if type(stmt.per_group.top_n) is not int or stmt.per_group.top_n < 1:
            raise PlanError(
                f"PER ... TOP must be a positive integer, got {stmt.per_group.top_n!r}"
            )
        per_group = PerGroupPlan(column=stmt.per_group.column, top_n=stmt.per_group.top_n)

    if exclusion is not None and expand_window is not None:
        raise PlanError("NOT SIMILAR TO cannot be combined with EXPAND WINDOW")

    other_collections = tuple(c.lower() for c in stmt.other_collections)
    if other_collections:
        if search is None or join is not None or expand_window is not None:
            raise PlanError("Multiple collections require a search without JOIN or EXPAND WINDOW")
        if len(set(other_collections + (stmt.collection.lower(),))) != len(other_collections) + 1:
            raise PlanError("A collection may occur only once in FROM")
    if join is not None and expand_window is not None:
        raise PlanError("JOIN does not support EXPAND WINDOW")

    seen_cols: set[str] = set()
    for proj in stmt.projections:
        if proj.expr == "*":
            continue
        out_name = proj.alias or (
            "score" if isinstance(proj.expr, ScoreExpr) else proj.expr.name.split(".")[-1]
        )
        if out_name in seen_cols:
            raise PlanError(
                f"Duplicate output column {out_name!r} in SELECT; use AS <alias> to disambiguate"
            )
        seen_cols.add(out_name)

    rules: list[str] = []

    filter_mode: Literal["prefilter", "postfilter"] | None = None
    if metadata_filter is not None and search is not None:
        filter_mode = "prefilter" if optimize or exclusion is not None else "postfilter"
        if optimize:
            rules.append("metadata_prefilter_pushdown")

    if join is not None:
        metadata_filter = (
            join if metadata_filter is None else BoolExpr("AND", (metadata_filter, join))
        )
        filter_mode = "prefilter"
        rules.append("pre_search_semijoin")
        if join_columns:
            rules.append("late_join")
    if other_collections:
        rules.append("multi_collection_merge")

    if exclusion is not None:
        rules.append("semantic_exclusion")

    if per_group is not None:
        rules.append("per_group_window")

    # JOIN tables can change outside the engine, and cache entries are owned by one collection.
    # A cached positive neighborhood need not preserve an exclusion's strict margin.
    use_semantic_cache = (
        optimize
        and search is not None
        and join is None
        and not other_collections
        and exclusion is None
    )
    if use_semantic_cache:
        rules.append("semantic_cache_lookup")

    adaptive_rerank = optimize and enable_adaptive_rerank and rerank is not None
    if adaptive_rerank:
        rules.append("adaptive_rerank")

    candidate_limit = stmt.limit
    if candidate_limit is None and rerank is not None:
        if optimize:
            candidate_limit = max(rerank.top_k * 4, 20)
            rules.append("candidate_pruning")
        else:
            candidate_limit = max(rerank.top_k * 10, 100)

    return SelectPlan(
        # DuckDB table names are case-insensitive, so `Docs` and `docs` are one collection.
        collection=stmt.collection.lower(),
        projections=stmt.projections,
        metadata_filter=metadata_filter,
        search=search,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        hybrid_fusion=hybrid_fusion,
        rrf_k=rrf_k,
        filter_mode=filter_mode,
        candidate_limit=candidate_limit,
        rerank=rerank,
        adaptive_rerank=adaptive_rerank,
        adaptive_rerank_margin=ADAPTIVE_RERANK_MARGIN if adaptive_rerank else None,
        order_by=stmt.order_by,
        use_semantic_cache=use_semantic_cache,
        applied_rules=tuple(rules),
        expand_window=expand_window,
        other_collections=other_collections,
        join=join,
        join_columns=join_columns,
        exclusion=exclusion,
        per_group=per_group,
    )


def _plan_join(
    stmt: SelectStatement,
) -> tuple[SelectStatement, SemiJoinPredicate | None, tuple[str, ...]]:
    clause = stmt.join
    collection = stmt.collection.lower()
    table = clause.table.lower() if clause else None
    join_columns: list[str] = []
    projections = []
    for proj in stmt.projections:
        expr = proj.expr
        if isinstance(expr, ColumnExpr) and "." in expr.name:
            prefix, col = expr.name.split(".")
            if clause and prefix.lower() == table:
                expr = ColumnExpr(f"{table}.{col.lower()}")
                join_columns.append(col.lower())
            elif clause and prefix.lower() == collection:
                expr = ColumnExpr(col)
            else:
                raise PlanError(f"Unknown JOIN qualifier {prefix!r}")
        projections.append(replace(proj, expr=expr) if expr is not proj.expr else proj)

    conditions = []
    filters = []
    for pred in _flatten_and(stmt.where) if stmt.where is not None else []:
        if isinstance(pred, ComparisonPredicate) and "." in pred.column and clause:
            prefix, col = pred.column.split(".")
            if prefix.lower() == table:
                conditions.append(replace(pred, column=col.lower()))
                continue
            if prefix.lower() == collection:
                pred = replace(pred, column=col)
        filters.append(pred)
    where = BoolExpr("AND", tuple(filters)) if filters else None
    stmt = replace(stmt, projections=tuple(projections), where=where)
    if clause is None:
        if stmt.order_by and isinstance(stmt.order_by.expr, ColumnExpr):
            if "." in stmt.order_by.expr.name:
                raise PlanError("ORDER BY requires an unqualified column")
        return stmt, None, ()

    left_table, left_key = clause.left.lower().split(".")
    right_table, right_key = clause.right.lower().split(".")
    if left_table == table and right_table == collection:
        left_table, right_table = right_table, left_table
        left_key, right_key = right_key, left_key
    if (
        table == collection
        or (left_table, right_table) != (collection, table)
        or left_key not in {"doc_id", "source", "chunk_id"}
    ):
        raise PlanError("JOIN ON requires equality between a collection key and a table column")
    if stmt.order_by and isinstance(stmt.order_by.expr, ColumnExpr):
        name = stmt.order_by.expr.name
        if "." in name or any(
            isinstance(p.expr, ColumnExpr)
            and "." in p.expr.name
            and (p.alias or p.expr.name.split(".")[-1]) == name
            for p in projections
        ):
            raise PlanError("JOIN columns are available only in the projection")
    assert table is not None
    join = SemiJoinPredicate(table, left_key, right_key, tuple(conditions))
    return stmt, join, tuple(dict.fromkeys(join_columns))


def _plan_delete(stmt: DeleteStatement) -> DeletePlan:
    if stmt.where is not None:
        if _count_rag(stmt.where) > 0:
            raise PlanError(
                "DELETE supports metadata filters only; SIMILAR TO, KEYWORD MATCH and "
                "HYBRID MATCH and NOT SIMILAR TO are not allowed in its WHERE"
            )
        _validate_filter(stmt.where)
    return DeletePlan(collection=stmt.collection.lower(), metadata_filter=stmt.where)


def _plan_ask(stmt: AskStatement, optimize: bool, adaptive_rerank: bool) -> AskPlan:
    context = _plan_select(stmt.context, optimize, adaptive_rerank)
    threshold = stmt.abstain_below
    if threshold is not None:
        if (
            not isinstance(threshold, int | float)
            or isinstance(threshold, bool)
            or not (-1 <= threshold <= 1)
        ):
            raise PlanError("ABSTAIN BELOW requires a cosine threshold between -1 and 1")
        if context.search is None or context.search.kind != "similar":
            raise PlanError("ABSTAIN BELOW requires SIMILAR TO context retrieval")
        context = replace(
            context,
            use_semantic_cache=False,
            applied_rules=tuple(r for r in context.applied_rules if r != "semantic_cache_lookup"),
        )
    rules = context.applied_rules
    use_cache = (
        optimize
        and context.join is None
        and not context.other_collections
        and context.exclusion is None
        and threshold is None
    )
    if use_cache and "semantic_cache_lookup" not in rules:
        rules += ("semantic_cache_lookup",)
    if threshold is not None:
        rules += ("ask_abstention",)
    return AskPlan(
        question=stmt.question,
        context=context,
        model=stmt.model,
        with_citations=stmt.with_citations,
        use_semantic_cache=use_cache,
        applied_rules=rules,
        abstain_below=float(threshold) if threshold is not None else None,
    )


def _split_where(
    where: Predicate | None,
) -> tuple[Predicate | None, RagPredicate | None, SemanticExclusion | None]:
    """Separate the top-level search and its optional exclusion from metadata."""
    if where is None:
        return None, None, None
    exclusions = _count_rag(where, kind="exclude")
    if _count_rag(where) - exclusions > 1:
        raise PlanError("At most one RAG search predicate is allowed per SELECT")
    if exclusions > 1:
        raise PlanError("At most one NOT SIMILAR TO predicate is allowed per SELECT")

    search: RagPredicate | None = None
    negative: RagPredicate | None = None
    filters: list[Predicate] = []
    for pred in _flatten_and(where):
        if isinstance(pred, RagPredicate):
            if pred.kind == "exclude":
                negative = pred
            else:
                search = pred
        elif isinstance(pred, NotExpr) and _count_rag(pred) > 0:
            raise PlanError("A RAG search predicate cannot be negated with NOT")
        elif _count_rag(pred) > 0:
            raise PlanError(
                "A RAG search predicate must be AND-combined with metadata filters; "
                "OR-combining it is not supported"
            )
        else:
            _validate_filter(pred)
            filters.append(pred)

    if search is not None and search.column != "content":
        raise PlanError(
            f"RAG search predicates only support the 'content' column, got {search.column!r}"
        )

    exclusion = None
    if negative is not None:
        if search is None or search.kind != "similar":
            raise PlanError("NOT SIMILAR TO requires a positive SIMILAR TO predicate joined by AND")
        if negative.column != "content":
            raise PlanError("NOT SIMILAR TO only supports the 'content' column")
        if negative.options.keys() - {"delta"}:
            raise PlanError("NOT SIMILAR TO supports only the delta option")
        raw_delta = negative.options.get("delta", 0.0)
        try:
            delta = float(raw_delta) if type(raw_delta) in (int, float) else math.nan
        except OverflowError:
            delta = math.inf
        if not math.isfinite(delta):
            raise PlanError("NOT SIMILAR TO delta must be a finite number")
        exclusion = SemanticExclusion(negative.query, delta)

    if not filters:
        return None, search, exclusion
    if len(filters) == 1:
        return filters[0], search, exclusion
    return BoolExpr(op="AND", operands=tuple(filters)), search, exclusion


def _flatten_and(pred: Predicate) -> list[Predicate]:
    if isinstance(pred, BoolExpr) and pred.op == "AND":
        return [p for operand in pred.operands for p in _flatten_and(operand)]
    return [pred]


def _count_rag(pred: Predicate, *, kind: str | None = None) -> int:
    if isinstance(pred, RagPredicate):
        return int(kind is None or pred.kind == kind)
    if isinstance(pred, BoolExpr):
        return sum(_count_rag(p, kind=kind) for p in pred.operands)
    if isinstance(pred, NotExpr):
        return _count_rag(pred.operand, kind=kind)
    return 0


def _validate_filter(pred: Predicate) -> None:
    """Reject metadata filters the backends cannot evaluate (a non-string LIKE pattern)."""
    if isinstance(pred, LikePredicate) and not isinstance(pred.pattern, str):
        op = "NOT LIKE" if pred.negated else "LIKE"
        raise PlanError(f"{op} pattern must be a string, got {pred.pattern!r}")
    if isinstance(pred, BoolExpr):
        for operand in pred.operands:
            _validate_filter(operand)
    if isinstance(pred, NotExpr):
        _validate_filter(pred.operand)
    if "." in getattr(pred, "column", ""):
        raise PlanError("Qualified WHERE columns require a top-level JOIN comparison")


def _hybrid_options(
    search: RagPredicate | None,
) -> tuple[float | None, float | None, Literal["weighted", "rrf"] | None, int | None]:
    """(vector_weight, bm25_weight, fusion, rrf_k) for HYBRID MATCH; all None otherwise."""
    if search is None or search.kind != "hybrid":
        return None, None, None, None
    opts = search.options
    unknown = set(opts) - {"vector_weight", "bm25_weight", "fusion", "rrf_k"}
    if unknown:
        raise PlanError(f"Unknown HYBRID MATCH option(s): {', '.join(sorted(unknown))}")
    defaults = {"vector_weight": DEFAULT_VECTOR_WEIGHT, "bm25_weight": DEFAULT_BM25_WEIGHT}
    weights = []
    for name, default in defaults.items():
        value = opts.get(name, default)
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise PlanError(f"HYBRID MATCH {name} must be numeric, got {value!r}")
        if value < 0:
            raise PlanError(f"HYBRID MATCH {name} must be >= 0, got {value}")
        weights.append(float(value))
    if sum(weights) <= 0:
        raise PlanError("HYBRID MATCH weights must sum to > 0")

    raw_fusion = opts.get("fusion", DEFAULT_HYBRID_FUSION)
    fusion = raw_fusion.lower() if isinstance(raw_fusion, str) else None
    if fusion not in HYBRID_FUSIONS:
        raise PlanError(f"HYBRID MATCH fusion must be 'weighted' or 'rrf', got {raw_fusion!r}")
    rrf_k: int | None = None
    if fusion == "rrf":
        raw_k = opts.get("rrf_k", DEFAULT_RRF_K)
        if not isinstance(raw_k, int) or isinstance(raw_k, bool) or raw_k <= 0:
            raise PlanError(f"HYBRID MATCH rrf_k must be a positive integer, got {raw_k!r}")
        rrf_k = raw_k
    elif "rrf_k" in opts:
        raise PlanError("HYBRID MATCH rrf_k requires fusion = 'rrf'")
    return weights[0], weights[1], cast(Literal["weighted", "rrf"], fusion), rrf_k
