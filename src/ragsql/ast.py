"""AST data models for RAGSQL v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

ScalarValue: TypeAlias = str | int | float | bool


# --- Expressions & Predicates ---


@dataclass(frozen=True)
class ColumnExpr:
    name: str


@dataclass(frozen=True)
class ScoreExpr:
    pass


ProjExpr: TypeAlias = ColumnExpr | ScoreExpr


@dataclass(frozen=True)
class Projection:
    expr: ProjExpr | Literal["*"]
    alias: str | None = None


@dataclass(frozen=True)
class ComparisonPredicate:
    column: str
    op: Literal["=", "!=", "<", "<=", ">", ">="]
    value: ScalarValue


@dataclass(frozen=True)
class InPredicate:
    column: str
    values: tuple[ScalarValue, ...]


@dataclass(frozen=True)
class NullPredicate:
    """`col IS NULL` (negated: `IS NOT NULL`): the key is absent or holds JSON null."""

    column: str
    negated: bool = False


@dataclass(frozen=True)
class LikePredicate:
    """`col LIKE pattern` (negated: `NOT LIKE`); only string values ever match either form."""

    column: str
    pattern: ScalarValue  # validated as a string by the planner
    negated: bool = False


@dataclass(frozen=True)
class JoinClause:
    table: str
    left: str
    right: str


@dataclass(frozen=True)
class SemiJoinPredicate:
    """Planner-generated positive membership check against a DuckDB table."""

    table: str
    column: str
    key: str
    conditions: tuple[ComparisonPredicate, ...]


@dataclass(frozen=True)
class RagPredicate:
    column: str
    kind: Literal["similar", "keyword", "hybrid", "exclude"]
    query: str
    options: dict[str, ScalarValue] = field(default_factory=dict)


@dataclass(frozen=True)
class BoolExpr:
    op: Literal["AND", "OR"]
    operands: tuple[Predicate, ...]


@dataclass(frozen=True)
class NotExpr:
    """Unary NOT: two-valued logical negation (a row missing the key matches `NOT (k = v)`)."""

    operand: Predicate


Predicate: TypeAlias = (
    ComparisonPredicate
    | InPredicate
    | NullPredicate
    | LikePredicate
    | SemiJoinPredicate
    | RagPredicate
    | BoolExpr
    | NotExpr
)


# --- Clauses ---


@dataclass(frozen=True)
class OrderBy:
    expr: ProjExpr
    direction: Literal["ASC", "DESC"] = "ASC"


@dataclass(frozen=True)
class RerankClause:
    top_k: int
    model: str | None = None


@dataclass(frozen=True)
class PerGroupClause:
    column: str
    top_n: ScalarValue


# --- Statements ---


@dataclass(frozen=True)
class IngestStatement:
    source: str
    collection: str
    chunk_options: dict[str, ScalarValue] = field(default_factory=dict)
    embed_model: str | None = None
    metadata: dict[str, ScalarValue] = field(default_factory=dict)
    sync: bool = False  # SYNC: prune documents under the pattern whose files are gone
    options: dict[str, ScalarValue] = field(default_factory=dict)  # WITH (...) (#83)


@dataclass(frozen=True)
class SelectStatement:
    projections: tuple[Projection, ...]
    collection: str
    where: Predicate | None = None
    order_by: OrderBy | None = None
    per_group: PerGroupClause | None = None
    limit: int | None = None
    rerank: RerankClause | None = None
    expand_window: ScalarValue | None = None  # validated by the planner
    other_collections: tuple[str, ...] = ()
    join: JoinClause | None = None


@dataclass(frozen=True)
class AskStatement:
    question: str
    context: SelectStatement
    model: str | None = None
    with_citations: bool = False
    abstain_below: ScalarValue | None = None


@dataclass(frozen=True)
class ShowCollectionsStatement:
    pass


@dataclass(frozen=True)
class DropCollectionStatement:
    collection: str


@dataclass(frozen=True)
class DeleteStatement:
    collection: str
    where: Predicate | None = None


@dataclass(frozen=True)
class VectorIndexStatement:
    """`CREATE VECTOR INDEX ON c` (create=True) or `DROP VECTOR INDEX ON c` (create=False)."""

    collection: str
    create: bool


ExecutableStatement: TypeAlias = (
    IngestStatement
    | SelectStatement
    | AskStatement
    | ShowCollectionsStatement
    | DropCollectionStatement
    | DeleteStatement
    | VectorIndexStatement
)


@dataclass(frozen=True)
class ExplainStatement:
    statement: ExecutableStatement
    analyze: bool = False


Statement: TypeAlias = ExecutableStatement | ExplainStatement
